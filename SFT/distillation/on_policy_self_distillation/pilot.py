"""Run the paired 50M hint experiment without updating model weights."""

from collections import Counter, defaultdict
import json
import time

import modal

from SFT.distillation.self_distillation.artifacts import (
    ASSISTANT, EXPORT, MAX_NEW, ROOT, TOKENIZER, USER, read, save,
)
from SFT.distillation.self_distillation.generate import generate_first_samples
from SFT.distillation.self_distillation.pilot import (
    INIT, VOLUMES, app as dataset_app, prepare, recipe, score, volume,
)
from .hints import CONDITIONS, build_teacher_messages
from .metrics import EOS, execution_metrics, nll_metrics, predictor_slice, response_regions

app = modal.App("sqlgen-50m-on-policy-self-distillation-pilot")
app.include(dataset_app)


def condition_label(label, condition):
    return label if condition == "ordinary" else f"{label}-{condition}"


@app.function(image=recipe.image, volumes=VOLUMES, cpu=2, memory=4096, timeout=600)
def prepare_hints(label):
    """Freeze each context's prompt IDs and record coverage without changing membership."""
    from tokenizers import Tokenizer

    volume.reload()
    out = ROOT / label
    manifest = read(out / "manifest.json")
    if recipe.digest(out / "panel.json") != manifest["panel_sha256"]:
        raise ValueError("Ordinary panel changed after selection")
    panel = read(out / "panel.json")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    limit = read(EXPORT / "model/config.json")["max_position_embeddings"]
    coverage = Counter()
    schema_changed = []
    contexts = {name: [] for name in CONDITIONS[1:]}
    for row in panel:
        messages, schema_status = build_teacher_messages(row["user"], row["reference"])
        coverage[schema_status] += 1
        for name, message in messages.items():
            ids = (row["prompt_ids"] if message == row["user"] else
                   tokenizer.encode(USER + message + ASSISTANT, add_special_tokens=False).ids)
            if len(ids) + MAX_NEW > limit:
                raise ValueError(f"Can't fit the full generation for {row['id']} / {name}")
            if name == "schema" and ids != row["prompt_ids"]:
                schema_changed.append(row["id"])
            contexts[name].append(dict(row, user=message, prompt_ids=ids))
    hashes = {"ordinary": manifest["panel_sha256"]}
    for name, rows in contexts.items():
        folder = ROOT / condition_label(label, name)
        folder.mkdir(exist_ok=True)
        path = folder / "panel.json"
        if path.exists():
            if read(path) != rows:
                raise ValueError(f"Hint inputs changed for {name}. Use a fresh run label.")
        else:
            save(path, rows)
        hashes[name] = recipe.digest(path)
    result = dict(schema_status=coverage, schema_changed=schema_changed, prompt_hashes=hashes)
    save(out / "hint-inputs.json", result)
    volume.commit()
    return result


@app.function(image=recipe.image, volumes=VOLUMES, gpu="A10", cpu=4, memory=16384,
              timeout=1800, scaledown_window=2)
def score_prefixes(label):
    """Score ordinary rollout IDs with four different contexts in one frozen model.

    Each input is [context IDs + ordinary response IDs], shaped [1, time].
    Causal attention and per-context indexing keep each scored position
    restricted to the exact student-generated history up to that point.
    """
    import torch
    from tokenizers import Tokenizer
    from model.transformer_35m import Transformer, TransformerConfig

    started = time.perf_counter()
    volume.reload()
    out = ROOT / label
    path = out / "prefix-nll.json"
    if path.exists():
        return read(out / "prefix-summary.json")
    expected = read(out / "hint-inputs.json")["prompt_hashes"]
    contexts = {}
    for name in CONDITIONS:
        panel = ROOT / condition_label(label, name) / "panel.json"
        if recipe.digest(panel) != expected[name]:
            raise ValueError(f"Scoring context changed: {name}")
        contexts[name] = {row["id"]: row["prompt_ids"] for row in read(panel)}
    generated = read(out / "first-generation.json")["rows"]
    ordinary_scored = {row["id"]: row for row in read(out / "first-scored.json")}
    if ({row["id"] for row in generated} != ordinary_scored.keys()
            or len(generated) != len(ordinary_scored)):
        raise ValueError("Ordinary generation and MySQL results disagree on membership")

    print(f"Scoring {len(generated)} shared ordinary rollouts", flush=True)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    checkpoint = torch.load(INIT, map_location="cpu", weights_only=True)
    model = Transformer(TransformerConfig(**checkpoint["model_config"])).eval()
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.cuda()
    results = []
    with torch.inference_mode():
        for row in generated:
            key = row["id"]
            answer = list(row["ids"])
            # The generation protocol stops only at EOS or the token cap.
            # Record EOS even if the inference engine omitted it from output.
            if row["stop"] == "stop" and (not answer or answer[-1] != EOS):
                answer.append(EOS)
            if not answer:
                raise ValueError(f"No response positions for {key}")
            target = torch.tensor(answer, device="cuda")
            regions = response_regions(tokenizer, answer)
            nll = defaultdict(lambda: defaultdict(list))
            for name, prompts in contexts.items():
                prompt = prompts[key]
                ids = torch.tensor([prompt + answer], device="cuda")
                hidden = model.forward_hidden(ids)[0, predictor_slice(len(prompt), len(answer))]
                values = []
                # Keep the vocabulary projection bounded independently of
                # rollout length. Each row predicts a distribution over all IDs.
                for states, tokens in zip(hidden.split(64), target.split(64), strict=True):
                    logits = model._vocabulary_logits(states).float()
                    values.extend((-logits.log_softmax(-1).gather(1, tokens[:, None])).flatten().tolist())
                for region, value in zip(regions, values, strict=True):
                    nll[region][name].append(value)
                    nll["completion"][name].append(value)
            scored = ordinary_scored[key]
            execution = "sql_match" if scored["verdict"].get("equal") else "sql_failure"
            results.append(dict(id=key, budget=scored["budget"], execution=execution, ids=answer,
                                regions=regions, nll=nll))
    summary = dict(seconds=time.perf_counter() - started, groups=nll_metrics(results))
    save(out / "prefix-summary.json", summary)
    save(path, results)
    volume.commit()
    return summary


@app.function(image=recipe.image, volumes=VOLUMES, cpu=.125, timeout=7200, max_containers=1)
def run(label, per_budget):
    """Run paired inference, reused MySQL verification, and the prefix diagnostic."""
    started = time.perf_counter()
    panel = prepare.remote(label, per_budget, unique_families=True)
    hints = prepare_hints.remote(label)
    print(f"Prepared teacher contexts. Schema coverage {dict(hints['schema_status'])}", flush=True)
    labels = {name: condition_label(label, name) for name in CONDITIONS}
    elapsed = generate_first_samples.remote(list(labels.values()))
    scored = {}
    generation_seconds = {name: elapsed[target] for name, target in labels.items()}
    for name, target in labels.items():
        # The ordinary pass already checked that the same reference and
        # fixture run successfully. The hinted variants share that fixture.
        scored[name] = score.remote(target, "first", precheck_reference=name == "ordinary")
        matches = sum(bool(row["verdict"].get("equal")) for row in scored[name])
        print(f"{name}: MySQL matched {matches}/{len(scored[name])}", flush=True)
    prefix = score_prefixes.remote(label)
    changed = set(hints["schema_changed"])
    changed_rows = {name: [row for row in rows if row["id"] in changed]
                    for name, rows in scored.items()}
    result = dict(panel=panel, hints=hints, execution=execution_metrics(scored), prefix=prefix,
                  execution_on_pruned_schemas=execution_metrics(changed_rows),
                  generation_seconds=generation_seconds, wall_seconds=time.perf_counter() - started)
    volume.reload()
    save(ROOT / label / "hint-pilot-summary.json", result)
    volume.commit()
    return result


@app.local_entrypoint()
def main(label: str = "on-policy-hints-128-v1", per_budget: int = 32, output: str = ""):
    """Run a balanced inference pilot and optionally save the aggregate report locally."""
    from pathlib import Path

    if not label or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in label):
        raise ValueError("Use a lowercase run label containing letters, digits, and hyphens")
    if not 1 <= per_budget <= 64:
        raise ValueError("Choose between 1 and 64 examples per budget")
    call = run.spawn(label, per_budget)
    print(f"Pilot call {call.object_id}", flush=True)
    result = call.get()
    if output:
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({name: metrics["all"] for name, metrics in result["execution"].items()}))
