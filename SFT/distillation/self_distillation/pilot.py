"""Build and audit a small, fixed dataset from the frozen 50M SFT model."""

import json
from pathlib import Path
import time

import modal

from SFT.distillation.off_policy_kd import train as recipe
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image
from .artifacts import ASSISTANT, EXPORT, MAX_NEW, ROOT, SEED, TOKENIZER, USER, read, save, selection_key
from .generate import app as rollout_app, generate
from .prompt import CAPS, classify_attempt

app = modal.App("sqlgen-50m-hint-regeneration-pilot")
app.include(rollout_app)
volume = recipe.volume
VOLUMES = {"/vol": volume}
ANALYSIS = Path("/vol/sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-full-c200/analysis")
INIT = Path(recipe.D2Config().initializer)
LIMIT_PER_BUDGET = 24


@app.function(name="prepare_self_distillation_panel", image=recipe.image, volumes=VOLUMES, cpu=4, memory=8192, timeout=1800)
def prepare(label, per_budget=LIMIT_PER_BUDGET, unique_families=None, all_sources=False):
    """Join frozen training prompts to original benchmark references and fixtures."""
    if unique_families is None:
        unique_families = per_budget == LIMIT_PER_BUDGET
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from training.sft_dataset import iter_examples

    volume.reload()
    out = ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists():
        prior = read(manifest)
        if prior.get("all_sources", False) != all_sources or (not all_sources and prior["prompts"] != per_budget * len(CAPS)):
            raise ValueError("Existing panel belongs to a different requested size")
        if unique_families and prior["unique_source_families"] != prior["prompts"]:
            raise ValueError("Existing panel repeats source families")
        return prior
    export = read(EXPORT / "export.json")
    if Path(export["checkpoint_path"]) != INIT:
        raise ValueError("Cached native model was exported from a different checkpoint")
    tok = Tokenizer.from_file(str(TOKENIZER))
    candidates = {}
    for budget in CAPS:
        rows = sorted(iter_examples(recipe.shared.SQL, f"sql/train/{budget}"),
                      key=lambda row: selection_key(row["example_id"]))
        # A bounded reservoir leaves room to skip absent fixtures and families
        # already sampled in another budget without changing the seed.
        candidates[budget] = rows[:max(512, 16 * per_budget)] if unique_families else rows
    if all_sources:
        # A source often has both direct and reasoning versions. Reserve
        # roughly one in four for zero so the first budget cannot take all IDs.
        reasoning = {str(r["source_id"]) for b in CAPS if b != "zero" for r in candidates[b]}
        candidates["zero"] = [r for r in candidates["zero"] if str(r["source_id"]) not in reasoning
                              or selection_key(str(r["source_id"]))[0] < 64]
    wanted = {str(row["source_id"]) for rows in candidates.values() for row in rows}
    fixtures = {}
    source = read(ANALYSIS / "manifest.json")
    columns = ["source_id", "split", "sql_context", "sql"]
    for filename, meta in sorted(source["files"].items()):
        path = ANALYSIS / filename
        if path.stat().st_size != meta["bytes"] or recipe.digest(path) != meta["sha256"]:
            raise ValueError(f"Analysis shard changed: {filename}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
            for row in batch.to_pylist():
                key = str(row["source_id"])
                if key not in wanted:
                    continue
                if row["split"] != "train" or key in fixtures:
                    raise ValueError("Reference join must be unique and training-only")
                fixtures[key] = row

    panel, used_families, used_ids = [], set(), set()
    for budget, rows in candidates.items():
        count = 0
        for row in rows:
            key = str(row["source_id"])
            family = row["source_group"]
            if key not in fixtures or key in used_ids:
                continue
            if unique_families and family in used_families:
                continue
            prompt_ids = row["input_ids"][:row["assistant_spans"][0]["start"]]
            text = tok.decode(prompt_ids, skip_special_tokens=False)
            if not text.startswith(USER) or not text.endswith(ASSISTANT):
                raise ValueError("Unexpected native training prompt boundaries")
            if len(prompt_ids) > 2048:
                continue
            ref = fixtures[key]
            panel.append(dict(id=row["example_id"], kind="sql", source_id=key, group=family,
                              budget=budget, prompt_ids=prompt_ids,
                              user=text[len(USER):-len(ASSISTANT)],
                              context=ref["sql_context"], reference=ref["sql"]))
            used_ids.add(key)
            used_families.add(family)
            count += 1
            if not all_sources and count == per_budget:
                break
        if not all_sources and count != per_budget:
            raise ValueError(f"Could not select {per_budget} unique fixtures for {budget}")
    save(out / "panel.json", panel)
    metadata = dict(all_sources=all_sources, candidate_sources=len(wanted), prompts=len(panel), split="train", checkpoint=str(INIT),
                    exported_checkpoint=export, sql_manifest_sha256=recipe.digest(recipe.shared.SQL / "manifest.json"),
                    reference_manifest_sha256=recipe.digest(ANALYSIS / "manifest.json"),
                    panel_sha256=recipe.digest(out / "panel.json"), attempts=1,
                    max_retries=1 if per_budget == LIMIT_PER_BUDGET else 2,
                    selection_seed=SEED, temperature=.8, top_p=.95, max_new_tokens=MAX_NEW,
                    budget_caps=CAPS, unique_source_families=len(used_families))
    save(manifest, metadata)
    volume.commit()
    print(json.dumps(metadata), flush=True)
    return metadata


judge_image = mysql_image.add_local_python_source("SFT.distillation.self_distillation",
                                                   "SFT.sql_finetuning.qwen_sft")


@app.function(image=judge_image, volumes=VOLUMES, cpu=2, memory=4096, timeout=1800)
def score(label, stage, precheck_reference=True):
    """Verify recovered SQL and response constraints separately before routing hints."""
    from tokenizers import Tokenizer
    from data.ingest_mysql_benchmarks import Rejected, validate_sql
    from pretraining_experiments.qwen_sql_teacher.execution import execute_pair, mysql_server
    from SFT.sql_finetuning.qwen_sft.completion import score_completion

    volume.reload()
    out = ROOT / label
    path = out / f"{stage}-scored.json"
    if path.exists():
        return read(path)
    panel = {r["id"]: r for r in read(out / "panel.json")}
    tok = Tokenizer.from_file(str(TOKENIZER))

    class Encoder:
        def encode(self, text, add_special_tokens=False):
            return tok.encode(text, add_special_tokens=add_special_tokens).ids

    start = time.perf_counter()
    scored = []
    with mysql_server() as (admin, reader):
        for g in read(out / f"{stage}-generation.json")["rows"]:
            row = panel[g["id"]]
            ids = [i for i in g["ids"] if i != 0]
            text = tok.decode(ids, skip_special_tokens=False)
            quality = score_completion(text, row["budget"], "sql",
                                       "eos" if g["stop"] == "stop" else "length",
                                       Encoder(), budget_caps=CAPS)
            sql = quality["generated_sql"]
            # Validate the reference even if the candidate has no usable SQL
            # or is rejected before the fixture is created.
            if precheck_reference:
                reference = execute_pair(admin, reader, row["context"], row["reference"], row["reference"])
                if reference["status"] != "compared" or not reference["equal"]:
                    raise RuntimeError(f"Unscorable benchmark reference for {row['id']}: {reference.get('reason')}")
            verdict = {"status": "missing_sql"}
            if sql:
                # Malformed generated SQL can hit parser recursion or an internal
                # attribute error. Scope this guard to the untrusted candidate;
                # reference and database failures must still interrupt the run.
                try:
                    validate_sql(row["context"], sql)
                except Rejected as error:
                    verdict = {"status": "teacher_guard_error", "reason": str(error)}
                except (AttributeError, RecursionError) as error:
                    verdict = {"status": "teacher_guard_error", "reason": type(error).__name__}
                else:
                    verdict = execute_pair(admin, reader, row["context"], row["reference"], sql)
            if verdict["status"] in ("fixture_setup_error", "reference_execution_error", "infrastructure_error"):
                raise RuntimeError(f"Invalid verification for {row['id']}: {verdict.get('reason')}")
            outcome = classify_attempt(quality, verdict)
            scored.append(dict(g, ids=ids, text=text, quality=quality, verdict=verdict,
                               budget=row["budget"], outcome=outcome, error=verdict.get("reason", "")[:240]))
    save(path, scored)
    save(out / f"{stage}-score-time.json", {"seconds": time.perf_counter()-start})
    volume.commit()
    return scored


@app.function(image=recipe.image, volumes=VOLUMES, cpu=.125, timeout=10800)
def pilot(label):
    """Run the two-pass dataset check and preserve accepted and rejected outputs."""
    from collections import Counter

    start = time.perf_counter()
    identity = prepare.remote(label)
    first_generation = generate.remote(label, "first")
    first = score.remote(label, "first")
    retry_generation = generate.remote(label, "retry")
    retry = score.remote(label, "retry")
    retry_by_id = {r["id"]: r for r in retry}
    failed_ids = {r["id"] for r in first if r["outcome"] != "accepted"}
    if set(retry_by_id) != failed_ids or len(retry) != len(failed_ids) or len(first) != identity["prompts"]:
        raise ValueError("Expected one retry per failed first attempt")
    volume.reload()
    out = ROOT / label
    panel = {r["id"]: r for r in read(out / "panel.json")}
    by_budget = {b: Counter(prompts=0, first_pass=0, retried=0, rescued=0) for b in CAPS}
    by_hint = {}
    accepted = []
    for initial in first:
        b = initial["budget"]
        counts = by_budget[b]
        counts["prompts"] += 1
        candidate = initial
        assisted = initial["id"] in retry_by_id
        if assisted:
            counts["retried"] += 1
            hint = by_hint.setdefault(initial["outcome"], Counter(attempted=0, rescued=0))
            hint["attempted"] += 1
            candidate = retry_by_id[initial["id"]]
            if candidate["outcome"] == "accepted":
                hint["rescued"] += 1
                counts["rescued"] += 1
        else:
            counts["first_pass"] += 1
        if candidate["outcome"] == "accepted":
            row = panel[candidate["id"]]
            accepted.append(dict(id=row["id"], source_id=row["source_id"], budget=b,
                                 prompt_ids=row["prompt_ids"], response_ids=candidate["ids"] + [0],
                                 used_hint=assisted,
                                 weak_result=bool(candidate["verdict"].get("both_empty") or
                                                  candidate["verdict"].get("both_all_null"))))
    result = dict(manifest=identity, by_budget=by_budget, by_hint=by_hint,
                  accepted=len(accepted), total_generations=len(first)+len(retry),
                  weak_matches=sum(r["weak_result"] for r in accepted),
                  first_gpu_seconds=first_generation["seconds"], retry_gpu_seconds=retry_generation["seconds"],
                  first_score_seconds=read(out / "first-score-time.json")["seconds"],
                  retry_score_seconds=read(out / "retry-score-time.json")["seconds"],
                  wall_seconds=time.perf_counter()-start)
    save(out / "accepted.json", accepted)
    save(out / "summary.json", result)
    volume.commit()
    print(json.dumps(result), flush=True)
    return result


@app.local_entrypoint()
def main(label: str = "fixed-dataset-hint-pilot-v1"):
    if not label or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in label):
        raise ValueError("Use a lowercase label consisting of letters, digits and hyphens")
    call = pilot.spawn(label)
    print(call.object_id, flush=True)
