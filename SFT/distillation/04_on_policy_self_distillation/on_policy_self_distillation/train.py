"""On-policy forward KL from a frozen schema-pruned copy of the native student."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

import modal

from SFT.distillation.self_distillation.artifacts import ASSISTANT, MAX_NEW, ROOT, SEED, TOKENIZER, USER, read, save, selection_key
from SFT.distillation.self_distillation.fixed_run import (
    EVALUATION_BASELINE, PEAK_LR, app as fixed_app, evaluate_checkpoint, forward_kl_sum,
)
from SFT.distillation.self_distillation.pilot import INIT, VOLUMES, prepare, recipe, volume
from SFT.sql_finetuning.qwen_sft.export import native_hf_weights
from training.config import wandb_secret
from .hints import build_teacher_messages
from .metrics import BUDGETS, EOS

app = modal.App("sqlgen-50m-on-policy-pruned-forward-kl")
app.include(fixed_app)
TRACKING_ENTITY = "dkbsingh7-iit-delhi"
TRACKING_PROJECT = "sqlgen-sequential-behavioral-forgetting"
PANEL = "on-policy-hints-128-v1"
TRAINING_PANEL = "fixed-plain-three-draw-2m-v1"
SCREEN_TOKENS = 250_000
ROWS_PER_BUDGET = 16


def cosine_ratio(tokens, budget):
    """Warm from 0 to 1 over 3% of input tokens, then decay to 0.1."""
    warmup = .03 * budget
    if tokens <= warmup:
        return tokens / warmup
    progress = min((tokens - warmup) / (budget - warmup), 1.)
    return .1 + .45 * (1 + math.cos(math.pi * progress))


def response_ids(ids):
    """Keep the first real EOS and discard generation padding after it."""
    return ids[:ids.index(EOS) + 1] if EOS in ids else ids


def batch_for_update(pools, update, rows_per_budget):
    """Deterministically cycle shuffled budgets without hidden resume state.

    update is the number of completed updates. A deterministic shuffle for
    each budget and epoch gives a resumed run the identical next prompt batch.
    """
    batch = []
    for budget in BUDGETS:
        pool = pools[budget]
        indices = range(update * rows_per_budget, (update + 1) * rows_per_budget)
        epoch = -1
        for index in indices:
            new_epoch, offset = divmod(index, len(pool))
            if new_epoch != epoch:
                epoch = new_epoch
                order = list(pool)
                random.Random(f"{SEED}:{budget}:{epoch}").shuffle(order)
            batch.append(order[offset])
    return batch


@app.function(image=recipe.image, volumes=VOLUMES, cpu=2, memory=4096, timeout=900)
def prepare_training(label, smoke, wide=False):
    """Select reference-linked training prompts where the teacher input changes."""
    from tokenizers import Tokenizer

    volume.reload()
    root = ROOT / label
    root.mkdir(exist_ok=True)
    path = root / "train-prompts.json"
    source = ROOT / (label if wide else PANEL if smoke else TRAINING_PANEL) / "panel.json"
    if path.exists():
        metadata = read(root / "train-manifest.json")
        if metadata["source"] != str(source) or recipe.digest(path) != metadata["sha256"]:
            raise ValueError("Cached training prompts do not match their manifest")
        return metadata
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    candidates = read(source)
    rows = []
    for budget in BUDGETS:
        per_budget = []
        for item in sorted((r for r in candidates if r["budget"] == budget),
                           key=lambda r: selection_key(f"pruned-train:{r['id']}")):
            messages, status = build_teacher_messages(item["user"], item["reference"])
            if messages["schema"] == item["user"]:
                continue
            teacher = tokenizer.encode(USER + messages["schema"] + ASSISTANT, add_special_tokens=False).ids
            per_budget.append(dict(id=item["id"], budget=budget, prompt_ids=item["prompt_ids"],
                                   teacher_ids=teacher, pruning=status))
            if not wide and len(per_budget) == 256:
                break
        if len(per_budget) < (4 if smoke else ROWS_PER_BUDGET):
            raise ValueError(f"Too few changed schema prompts for {budget}")
        rows.extend(per_budget)
    save(path, rows)
    info = dict(source=str(source), source_sha256=recipe.digest(source), sha256=recipe.digest(path),
                budgets=Counter(row["budget"] for row in rows))
    save(root / "train-manifest.json", info)
    volume.commit()
    print(f"Prepared training pools {dict(info['budgets'])}", flush=True)
    return info


def refresh_decoder(decoder, student):
    """Copy the current native student into the equivalent cached HF decoder."""
    _, weights = native_hf_weights(student.config, student.state_dict())
    decoder.load_state_dict(weights, strict=True)


def sample_native_student(decoder, batch, seed):
    """Sample exact rollout IDs from the ordinary prompts with cached decoding."""
    import torch

    # Generating by budget avoids forcing short zero-budget responses to wait
    # for long high-budget responses in the same rectangular decode batch.
    results, truncated = [], 0
    with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        for budget in BUDGETS:
            group = [row for row in batch if row["budget"] == budget]
            width = max(len(row["prompt_ids"]) for row in group)
            pads = [width - len(row["prompt_ids"]) for row in group]
            inputs = torch.tensor([[EOS] * pad + row["prompt_ids"] for pad, row in zip(pads, group)],
                                  device="cuda")
            mask = torch.tensor([[0] * pad + [1] * len(row["prompt_ids"]) for pad, row in zip(pads, group)],
                                device="cuda")
            sampled = decoder.generate(input_ids=inputs, attention_mask=mask, use_cache=True, do_sample=True,
                                       temperature=.8, top_p=.95, top_k=0, max_new_tokens=MAX_NEW,
                                       pad_token_id=EOS, eos_token_id=EOS)
            for row, output in zip(group, sampled[:, width:].tolist(), strict=True):
                answer = response_ids(output)
                truncated += int(answer[-1] != EOS)
                results.append(dict(row, response_ids=answer))
    return results, truncated


@app.function(image=recipe.image, volumes=VOLUMES, secrets=[wandb_secret], gpu="A10",
              cpu=4, memory=16384, timeout=10800, max_containers=1, scaledown_window=2)
def fit_pruned_forward_kl(label, smoke, input_budget, wandb_mode="online", benchmark=False):
    """Fit the native student using fresh rollout positions and a frozen teacher."""
    from dataclasses import asdict
    from types import SimpleNamespace
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    import wandb
    from model.transformer_35m import Transformer, TransformerConfig
    from training.optimizers import build_optimizer
    from training.tracking import define_metrics, log_update

    volume.reload()
    root = ROOT / label
    out = Path("/vol/sft/runs") / label
    out.mkdir(exist_ok=True)
    output = out / "summary.json"
    identity = read(root / "train-manifest.json")
    if recipe.digest(root / "train-prompts.json") != identity["sha256"]:
        raise ValueError("Training prompt bytes differ from their manifest")
    settings = dict(input_budget=input_budget, peak_lr=PEAK_LR, rows_per_budget=4 if smoke else ROWS_PER_BUDGET,
                    max_updates=3 if benchmark else 2 if smoke else None, prompt_sha256=identity["sha256"], initializer=str(INIT))
    if output.exists():
        cached = read(output)
        if cached["settings"] != settings:
            raise ValueError("Existing training summary has different settings")
        return cached
    started = time.perf_counter()
    torch.manual_seed(SEED)
    state = torch.load(INIT, map_location="cpu", weights_only=True)
    config = TransformerConfig(**state["model_config"])
    student, teacher = Transformer(config), Transformer(config)
    for model in (student, teacher):
        model.load_state_dict(state["model"])
        model.cuda().eval()
    teacher.requires_grad_(False)
    del state
    rows = read(root / "train-prompts.json")
    if any(max(len(row["teacher_ids"]), len(row["prompt_ids"])) + MAX_NEW > config.max_seq_len
           for row in rows):
        raise ValueError("Every complete rollout must fit both causal contexts")
    pools = {budget: [row for row in rows if row["budget"] == budget] for budget in BUDGETS}
    optimizer = build_optimizer(student, SimpleNamespace(optimizer="muon", peak_lr=PEAK_LR,
                                                        companion_peak_lr=PEAK_LR * .1, weight_decay=0.))
    completed = seen = 0
    history = []
    saved = out / "resume.pt"
    if saved.exists():
        resume = torch.load(saved, map_location="cpu", weights_only=True)
        if resume["settings"] != settings:
            raise ValueError("Resume checkpoint has different settings")
        student.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        history, seen, completed = resume["history"], resume["tokens"], resume["update"]
        del resume
    hf_config, _ = native_hf_weights(config, student.state_dict())
    kind = hf_config.pop("model_type")
    decoder = AutoModelForCausalLM.from_config(AutoConfig.for_model(kind, **hf_config))
    decoder.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    refresh_decoder(decoder, student)
    probe = torch.tensor([rows[0]["prompt_ids"]], device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        native = student._vocabulary_logits(student.forward_hidden(probe)[:, -1:]).float()
        exported = decoder(input_ids=probe, use_cache=False).logits[:, -1:].float()
        torch.testing.assert_close(exported, native, rtol=.06, atol=.3)
        parity_error = (exported - native).abs().max().item()
    del native, exported
    initial = student.token_embedding.weight.detach().clone() if smoke and not completed else None
    teacher_initial = teacher.token_embedding.weight.detach().clone() if smoke else None
    with wandb.init(entity=TRACKING_ENTITY, project=TRACKING_PROJECT, name=label,
                    id=hashlib.sha256(label.encode()).hexdigest()[:24],
                    resume="allow" if wandb_mode == "online" else None,
                    mode=wandb_mode, dir=str(out), config=settings) as tracker:
        define_metrics(tracker)
        with (out / "history.jsonl").open("w") as log:
            for row in history:
                log.write(json.dumps(row) + "\n")
            while seen < input_budget and (not settings["max_updates"] or completed < settings["max_updates"]):
                step_started = time.perf_counter()
                refresh_decoder(decoder, student)
                batch = batch_for_update(pools, completed, settings["rows_per_budget"])
                started_rollout = time.perf_counter()
                batch, truncated = sample_native_student(decoder, batch, SEED + completed)
                rollout_seconds = time.perf_counter() - started_rollout
                total_tokens = sum(len(r["prompt_ids"]) + len(r["response_ids"]) for r in batch)
                count = sum(len(r["response_ids"]) for r in batch)
                used = seen + total_tokens
                lr = PEAK_LR * cosine_ratio(used, input_budget)
                for group in optimizer.param_groups:
                    group["lr"] = lr * group.get("lr_scale", 1.)
                optimizer.zero_grad(set_to_none=True)
                step_loss = torch.zeros((), device="cuda")
                # Normalize by the full update's response count before each
                # backward. Otherwise short microbatches get too much weight.
                for start in range(0, len(batch), 8):
                    loss = forward_kl_sum(student, teacher, batch[start:start + 8]) / count
                    loss.backward()
                    step_loss += loss.detach()
                grad = torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                completed, seen = completed + 1, used
                metrics = {"train/loss": step_loss.item(), "train/lr": lr, "train/grad_norm": grad.item(),
                           "data/input_tokens": seen, "data/answer_tokens": count,
                           "data/truncated": truncated, "perf/rollout_seconds": rollout_seconds}
                metrics["perf/update_seconds"] = time.perf_counter() - step_started
                log_update(tracker, completed, metrics, history, log)
                log.flush()
                print(dict(update=completed, **metrics), flush=True)
                if completed % 5 == 0 or seen >= input_budget or smoke:
                    checkpoint = saved.with_suffix(".writing")
                    torch.save(dict(model=student.state_dict(), optimizer=optimizer.state_dict(),
                                    settings=settings, history=history, tokens=seen, update=completed), checkpoint)
                    checkpoint.replace(saved)
                    volume.commit()
        table = wandb.Table(columns=["update", "forward_kl"],
                            data=[[r["optimizer_update"], r["train/loss"]] for r in history])
        tracker.log({"charts/forward_kl": wandb.plot.line(table, "update", "forward_kl", title="Forward KL")})
        run_path, run_url = tracker.path, tracker.url
    if initial is not None and torch.equal(initial, student.token_embedding.weight):
        raise RuntimeError("Smoke updates did not change the student")
    if teacher_initial is not None and not torch.equal(teacher_initial, teacher.token_embedding.weight):
        raise RuntimeError("Frozen teacher embedding changed")
    if any(parameter.grad is not None for parameter in teacher.parameters()):
        raise RuntimeError("Gradients reached the teacher")
    latest = out / "latest.writing"
    torch.save(dict(run_id=label, model=student.state_dict(), model_config=asdict(config),
                    tokens=seen, update=completed), latest)
    latest.replace(out / "latest.pt")
    visited = {row["id"] for step in range(completed)
               for row in batch_for_update(pools, step, settings["rows_per_budget"])}
    result = dict(distinct_prompts=len(visited), settings=settings, tokens=seen, updates=completed, history=history,
                  seconds=time.perf_counter() - started, peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                  decoder_parity_max_error=parity_error, wandb_path=run_path, wandb_url=run_url,
                  wandb_mode=wandb_mode)
    save(output, result)
    volume.commit()
    return result


@app.function(image=recipe.image, volumes=VOLUMES, secrets=[wandb_secret], cpu=.5, timeout=1200)
def check_tracking(label, summary):
    """Check the logged forward-KL scalar steps and the chart's actual rows."""
    import wandb

    expected = [r["optimizer_update"] for r in summary["history"]]
    for delay in (0, 3, 10, 25, 45):
        time.sleep(delay)
        try:
            run = wandb.Api(timeout=30).run(summary["wandb_path"])
            actual = [int(r["optimizer_update"]) for r in run.scan_history(
                keys=["optimizer_update", "train/loss"], use_cache=False)]
            table = run.summary.get("charts/forward_kl_table") or {}
            if sorted(actual) == expected and table.get("nrows") == len(expected):
                return dict(verified=True, updates=len(expected), table_rows=table["nrows"])
        except wandb.errors.Error:
            continue
    raise RuntimeError(f"W&B history or chart was incomplete for {label}")


@app.function(image=recipe.image, volumes=VOLUMES, cpu=.125, timeout=18000, max_containers=1)
def run(label, smoke, input_budget, wide=False):
    started = time.perf_counter()
    if wide:
        manifest = prepare.remote(label, 0, unique_families=False, all_sources=True)
        print(f"Full panel: {manifest['prompts']} of {manifest['candidate_sources']} sources", flush=True)
    elif not smoke:
        volume.reload()
        source = ROOT / TRAINING_PANEL / "panel.json"
        if not source.exists():
            prepare.remote(TRAINING_PANEL, 512)
    panel = prepare_training.remote(label, smoke, wide)
    summary = fit_pruned_forward_kl.remote(label, smoke, input_budget, "disabled" if wide else "online")
    tracking = dict(mode="local") if wide else check_tracking.remote(label, summary)
    result = dict(panel=panel, training=summary, tracking=tracking)
    if not smoke:
        before = evaluate_checkpoint(INIT.parent.name, INIT, 8_000_000, EVALUATION_BASELINE)
        after = evaluate_checkpoint(label, Path("/vol/sft/runs") / label / "latest.pt",
                                    summary["tokens"], label, EVALUATION_BASELINE)
        result.update(before=before, after=after)
    result["seconds"] = time.perf_counter() - started
    volume.reload()
    save(ROOT / label / "result.json", result)
    volume.commit()
    return result


@app.local_entrypoint()
def main(label: str = "on-policy-pruned-kl-smoke-v1", smoke: bool = True,
         input_budget: int = SCREEN_TOKENS, output: str = "", wide: bool = False):
    if not label.startswith("on-policy-pruned-kl-") or any(
        c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in label
    ):
        raise ValueError("Use a lowercase on-policy-pruned-kl- label")
    if input_budget <= 0:
        raise ValueError("The student input-token budget must be positive")
    call = run.spawn(label, smoke, input_budget, wide)
    print(f"Forward KL call {call.object_id}", flush=True)
    result = call.get()
    if output:
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result["training"].items() if k not in ("settings", "history")})
