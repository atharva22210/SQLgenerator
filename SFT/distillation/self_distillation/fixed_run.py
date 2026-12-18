"""Build fixed verified SQL data, then distill the native 50M model."""

import math
import random
import time
from pathlib import Path

import modal

from .artifacts import ROOT, SEED, TOKENIZER, read, save
from .pilot import INIT, app as data_app, prepare, recipe, score, volume
from .generate import generate
from .prompt import CAPS
from SFT.sql_finetuning.qwen_sft import export
from SFT.sequential_behavioral_forgetting import inference, judgment

app = modal.App("sqlgen-50m-fixed-self-distillation")
for child_app in (data_app, export.app, inference.app, judgment.app):
    app.include(child_app)
VOLUMES = {"/vol": volume}
BUDGET = 2_000_000
BATCH_TOKENS = 16_384
PEAK_LR = .0003
PER_POOL = 8192
SHARD_PER_POOL = 256
EVALUATION_BASELINE = "50m-self-distill-original-sft-baseline-v1"


def token_count(rows):
    return sum(len(r["prompt_ids"]) + len(r["response_ids"]) for r in rows)


@app.function(image=recipe.image, volumes=VOLUMES, cpu=2, memory=4096, timeout=18000,
              max_containers=2)
def build_shard(label, offset):
    """Verify one balanced shard with at most three ordinary draws per question."""
    volume.reload()
    root = ROOT / label
    shard_label = f"{label}-shard-{offset:02d}"
    shard = ROOT / shard_label
    shard.mkdir(parents=True, exist_ok=True)
    path = shard / "accepted.json"
    if path.exists():
        return read(shard / "summary.json")
    panel = read(root / "panel.json")
    subset = []
    for budget in CAPS:
        group = [r for r in panel if r["budget"] == budget]
        start = offset * SHARD_PER_POOL
        subset.extend(group[start:start + SHARD_PER_POOL])
    if len(subset) != len(CAPS) * SHARD_PER_POOL:
        raise ValueError("Incomplete shard of fixed training prompts")
    save(shard / "panel.json", subset)
    volume.commit()
    for stage in ("first", "unhinted", "third"):
        generate.remote(shard_label, stage)
        score.remote(shard_label, stage, precheck_reference=False)
    volume.reload()
    source = {row["id"]: row for row in subset}
    accepted = []
    by_attempt = {}
    for number, stage in enumerate(("first", "unhinted", "third"), 1):
        scored = read(shard / f"{stage}-scored.json")
        by_attempt[stage] = {"attempted": len(scored), "accepted": 0}
        for result in scored:
            if result["outcome"] != "accepted":
                continue
            row = source[result["id"]]
            accepted.append(dict(
                id=row["id"], budget=row["budget"], prompt_ids=row["prompt_ids"],
                user=row["user"], reference_sql=row["reference"],
                response_ids=result["ids"] + [0], attempt=number,
                weak_match=bool(result["verdict"].get("both_empty") or result["verdict"].get("both_all_null")),
            ))
            by_attempt[stage]["accepted"] += 1
    if len({r["id"] for r in accepted}) != len(accepted):
        raise ValueError("A question was accepted more than once")
    result = dict(label=shard_label, accepted=len(accepted), input_tokens=token_count(accepted),
                  by_attempt=by_attempt,
                  by_budget={b: sum(r["budget"] == b for r in accepted) for b in CAPS})
    save(shard / "summary.json", result)
    save(path, accepted)
    volume.commit()
    print(result, flush=True)
    return result


def stack_inputs(rows, token_key, torch):
    """Right-pad model inputs. Only each row's real answer positions get scored."""
    width = max(len(r[token_key]) + len(r["response_ids"]) for r in rows)
    ids = torch.zeros((len(rows), width), dtype=torch.long, device="cuda")
    for i, row in enumerate(rows):
        sequence = row[token_key] + row["response_ids"]
        ids[i, :len(sequence)] = torch.tensor(sequence, device="cuda")
    return ids


def predictors(hidden, rows, prefix_key, torch):
    """Take the hidden state before each response token in row order."""
    return torch.cat([
        hidden[i, len(row[prefix_key]) - 1:len(row[prefix_key]) - 1 + len(row["response_ids"])]
        for i, row in enumerate(rows)
    ]).unsqueeze(0)


def forward_kl_sum(student, teacher, batch):
    """Sum forward KL over actual shared response positions in one microbatch.

    batch rows carry prompt_ids, teacher_ids, and the same response_ids.
    The two predictor slices account for different prompt lengths. Projecting
    chunks and recomputing them in backward bounds vocabulary-logit memory.
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    from SFT.distillation.shared_token_kl import shared_token_kl

    sids = stack_inputs(batch, "prompt_ids", torch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h_student = predictors(student.forward_hidden(sids), batch, "prompt_ids", torch)
    tids = stack_inputs(batch, "teacher_ids", torch)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        h_teacher = predictors(teacher.forward_hidden(tids), batch, "teacher_ids", torch)
    def project(sh, th):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sl = student._vocabulary_logits(sh)
            with torch.no_grad():
                tl = teacher._vocabulary_logits(th)
        mask = torch.ones(sl.shape[:-1], device=sl.device, dtype=torch.bool)
        return shared_token_kl(sl, tl, mask, "forward") * sh.shape[1]
    return sum(checkpoint(project, a, b, use_reentrant=False)
               for a, b in zip(h_student.split(128, dim=1), h_teacher.split(128, dim=1), strict=True))


@app.function(image=recipe.image, volumes=VOLUMES, gpu="A10", cpu=4,
              memory=16384, timeout=14400, max_containers=1, scaledown_window=2)
def train(label, loss_type="forward-kl"):
    """Train on fixed accepted responses with the selected assistant-token loss."""
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer
    from torch.utils.checkpoint import checkpoint
    from types import SimpleNamespace
    from model.transformer_35m import Transformer, TransformerConfig
    from training.optimizers import build_optimizer
    started = time.perf_counter()
    volume.reload()
    root = ROOT / label
    if loss_type not in ("forward-kl", "cross-entropy"):
        raise ValueError("Unknown loss for the fixed dataset")
    run_name = label + "-" + loss_type
    out = Path("/vol/sft/runs") / run_name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        return read(out / "summary.json")
    identity = read(root / "dataset-summary.json")
    if recipe.digest(root / "dataset.json") != identity["dataset_sha256"]:
        raise ValueError("Fixed dataset differs from the frozen manifest")
    rows = read(root / "dataset.json")
    tok = Tokenizer.from_file(str(TOKENIZER))
    state = torch.load(INIT, map_location="cpu", weights_only=True)
    config = TransformerConfig(**state["model_config"])
    student = Transformer(config)
    teacher = Transformer(config) if loss_type == "forward-kl" else None
    models = (student, teacher) if teacher is not None else (student,)
    for model in models:
        model.load_state_dict(state["model"])
        model.cuda()
    del state
    if teacher is not None:
        teacher.eval().requires_grad_(False)
    student.train()
    for model in models:
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.
    for row in rows:
        teacher_prompt = ("User:\n" + row["user"] + "\n\nTraining reference SQL:\n<sql>\n" +
                          row["reference_sql"] + "\n</sql>\n\nAnswer the original question in the "
                          "requested thinking budget.\n\nAssistant:\n")
        row["teacher_ids"] = tok.encode(teacher_prompt, add_special_tokens=False).ids
    # Keep the original KL context filter in both runs so the loss comparison
    # uses exactly the same examples. CE never feeds these extra IDs to a model.
    order = [r for r in rows if len(r["teacher_ids"]) + len(r["response_ids"]) <= config.max_seq_len]
    shuffle = random.Random(SEED)
    shuffle.shuffle(order)
    if token_count(order) < BUDGET:
        raise ValueError("Verified data does not cover 2M student tokens after context filtering")
    torch.manual_seed(SEED)
    optimizer = build_optimizer(student, SimpleNamespace(
        optimizer="muon", peak_lr=PEAK_LR, companion_peak_lr=PEAK_LR*.1, weight_decay=0.,
    ))
    cursor = seen = step = 0
    history = []
    saved = out / "resume.pt"
    if saved.exists():
        restored = torch.load(saved, map_location="cpu", weights_only=True)
        if restored["dataset_sha256"] != identity["dataset_sha256"]:
            raise ValueError("Restart checkpoint belongs to a different dataset")
        student.load_state_dict(restored["model"])
        optimizer.load_state_dict(restored["optimizer"])
        cursor, seen, step, history = (restored[k] for k in ("cursor", "tokens", "update", "history"))
        del restored

    def objective(batch):
        if teacher is None:
            sids = stack_inputs(batch, "prompt_ids", torch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h_student = predictors(student.forward_hidden(sids), batch, "prompt_ids", torch)
            # Answer IDs are in the same row order as predictors, including
            # each real EOS. Prompt positions and padding never contribute.
            targets = torch.tensor(
                [token for row in batch for token in row["response_ids"]],
                dtype=torch.long, device=sids.device,
            )
            def project_ce(hidden, labels):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = student._vocabulary_logits(hidden)[0]
                return F.cross_entropy(logits.float(), labels, reduction="sum")
            return sum(checkpoint(project_ce, hidden, labels, use_reentrant=False)
                       for hidden, labels in zip(h_student.split(128, dim=1),
                                                 targets.split(128), strict=True))

        return forward_kl_sum(student, teacher, batch)

    while seen < BUDGET:
        update_rows, amount = [], 0
        while amount < min(BATCH_TOKENS, BUDGET - seen):
            row = order[cursor]
            cursor += 1
            update_rows.append(row)
            amount += len(row["prompt_ids"]) + len(row["response_ids"])
        used = seen + amount
        warmup = BUDGET * .03
        ratio = min(used / warmup, 1.) if used <= warmup else (
            .1 + .45 * (1 + math.cos(math.pi * min((used-warmup)/(BUDGET-warmup), 1.))))
        for group in optimizer.param_groups:
            group["lr"] = PEAK_LR * ratio * group.get("lr_scale", 1.)
        optimizer.zero_grad(set_to_none=True)
        count = sum(len(row["response_ids"]) for row in update_rows)
        loss_total = torch.zeros((), device="cuda")
        for start in range(0, len(update_rows), 8):
            loss = objective(update_rows[start:start + 8]) / count
            loss.backward()
            loss_total += loss.detach()
        grad = torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        seen, step = used, step+1
        log = dict(update=step, input_tokens=seen, examples=cursor,
                   grad_norm=grad.item(), **{loss_type.replace("-", "_"): loss_total.item()})
        history.append(log)
        print(log, flush=True)
        if step % 25 == 0:
            temp = saved.with_suffix(".writing")
            torch.save(dict(model=student.state_dict(), optimizer=optimizer.state_dict(),
                            dataset_sha256=identity["dataset_sha256"], cursor=cursor, tokens=seen,
                            update=step, history=history), temp)
            temp.replace(saved)
            volume.commit()
    checkpoint_path = out / "latest.pt"
    temporary = checkpoint_path.with_suffix(".writing")
    from dataclasses import asdict
    torch.save(dict(run_id=run_name, model=student.state_dict(), model_config=asdict(config),
                    tokens=seen, update=step), temporary)
    temporary.replace(checkpoint_path)
    summary = dict(tokens=seen, updates=step, examples=cursor, seconds=time.perf_counter()-started,
                   peak_gib=torch.cuda.max_memory_allocated()/2**30, loss_type=loss_type,
                   dataset_sha256=identity["dataset_sha256"], history=history)
    save(out / "summary.json", summary)
    volume.commit()
    return summary


@app.function(image=recipe.image, volumes=VOLUMES, cpu=1, memory=2048, timeout=600)
def adapt_evaluation(name):
    """Attach SQL scoring metadata without changing archived prompts or fixtures."""
    from SFT.distillation.qwen_off_policy_forward_kl.evaluate import archived_sql_fixtures

    volume.reload()
    path = Path("/vol/sft/evaluations") / name / "fixtures.json"
    rows = read(path)
    save(path, archived_sql_fixtures(rows))
    volume.commit()


def evaluate_checkpoint(attempt, checkpoint_path, minimum, name, baseline=""):
    """Evaluate native weights on all original SQL queries and paired zero."""
    from SFT.distillation.qwen_off_policy_forward_kl.run import full_metrics

    export.prepare.remote(attempt, "", minimum, name, str(checkpoint_path))
    adapt_evaluation.remote(name)
    inference.generate.remote(name, False)
    judged = judgment.judge.remote(name, baseline, minimum, wandb_mode="disabled")
    return full_metrics(judged)


@app.function(image=recipe.image, volumes=VOLUMES, cpu=.125, timeout=86400, max_containers=1)
def build_and_train(label):
    """Accumulate balanced prompt shards until there is enough fixed data, then train."""
    prepare.remote(label, PER_POOL)
    volume.reload()
    root = ROOT / label
    if not (root / "dataset-summary.json").exists():
        collection, rows = [], []
        for start in range(0, PER_POOL//SHARD_PER_POOL, 2):
            summaries = list(build_shard.starmap((label, i) for i in range(start, start+2)))
            volume.reload()
            for item in summaries:
                rows.extend(read(ROOT / item["label"] / "accepted.json"))
            collection.extend(summaries)
            save(root / "collection-progress.json", dict(shards=collection, accepted=len(rows),
                                                         input_tokens=token_count(rows)))
            volume.commit()
            # Leave slack for samples whose longer teacher prompt exceeds
            # context. Training verifies actual eligible tokens before fitting.
            if token_count(rows) >= 2_100_000:
                break
        if token_count(rows) < 2_100_000:
            raise ValueError("Selected prompts did not yield enough data for the 2M run")
        save(root / "dataset.json", rows)
        save(root / "dataset-summary.json", dict(
            input_tokens=token_count(rows), accepted=len(rows), shards=collection,
            dataset_sha256=recipe.digest(root / "dataset.json"),
            weak_matches=sum(row["weak_match"] for row in rows),
        ))
        volume.commit()
    trained = train.remote(label)
    run_name = label + "-forward-kl"
    baseline = evaluate_checkpoint(INIT.parent.name, INIT, 8_000_000, EVALUATION_BASELINE)
    after = evaluate_checkpoint(run_name, Path("/vol/sft/runs") / run_name / "latest.pt",
                                BUDGET, run_name, EVALUATION_BASELINE)
    volume.reload()
    result = dict(training={k: v for k, v in trained.items() if k != "history"},
                  dataset=read(root / "dataset-summary.json"), before=baseline, after=after)
    save(root / "comparison.json", result)
    volume.commit()
    return result


@app.function(image=recipe.image, volumes=VOLUMES, cpu=.125, timeout=14400, max_containers=1)
def cross_entropy_comparison(label):
    """Reuse the frozen data, matched baseline, and full original evaluation."""
    from SFT.distillation.qwen_off_policy_forward_kl.run import full_metrics

    started = time.perf_counter()
    volume.reload()
    root = ROOT / label
    previous = read(root / "comparison.json")
    before = full_metrics(read(Path("/vol/sft/evaluations") / EVALUATION_BASELINE / "results.json"))
    if before != previous["before"]:
        raise ValueError("Cached baseline differs from the matched KL comparison")
    trained = train.remote(label, "cross-entropy")
    for key in ("tokens", "examples", "updates"):
        if trained[key] != previous["training"][key]:
            raise ValueError(f"Cross-entropy and KL training disagree on {key}")
    if trained["dataset_sha256"] != previous["dataset"]["dataset_sha256"]:
        raise ValueError("Cross-entropy and KL used different datasets")
    run_name = label + "-cross-entropy"
    evaluation_started = time.perf_counter()
    after = evaluate_checkpoint(run_name, Path("/vol/sft/runs") / run_name / "latest.pt",
                                BUDGET, run_name, EVALUATION_BASELINE)
    volume.reload()
    result = dict(training={k: v for k, v in trained.items() if k != "history"},
                  dataset=previous["dataset"], before=before, after=after,
                  prior_forward_kl=previous["after"],
                  evaluation_wall_seconds=time.perf_counter()-evaluation_started,
                  wall_seconds=time.perf_counter()-started)
    save(root / "cross-entropy-comparison.json", result)
    volume.commit()
    print(result["after"]["original_3061"], flush=True)
    return result


@app.local_entrypoint()
def main(label: str = "fixed-plain-three-draw-2m-v1", mode: str = "forward-kl"):
    if not label or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in label):
        raise ValueError("Use a lowercase label consisting of letters, digits and hyphens")
    if mode not in ("forward-kl", "cross-entropy"):
        raise ValueError("Unknown experiment mode")
    function = cross_entropy_comparison if mode == "cross-entropy" else build_and_train
    print(function.spawn(label).object_id, flush=True)
