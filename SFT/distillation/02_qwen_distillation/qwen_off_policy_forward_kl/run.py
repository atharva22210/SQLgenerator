"""Run fixed-response forward KL and evaluate both Qwen student checkpoints."""

import json
import random
from pathlib import Path
import time

import modal

from SFT.distillation.off_policy_kd import train as recipe
from SFT.distillation.off_policy_kd.config import D2Config, PANEL
from SFT.distillation.off_policy_kd.data import TEACHER_SYSTEM
from SFT.sequential_behavioral_forgetting import judgment
from . import evaluate
from .teacher_prompt import common_teacher_messages
from SFT.distillation.qwen_on_policy.rollouts import (
    MAX_NEW_TOKENS, ROLLOUT_BATCH, TEMPERATURE, sample_responses,
)

app = modal.App("sqlgen-qwen-off-policy-forward-kl")
app.include(judgment.app)
app.include(evaluate.app)
STUDENT = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
STUDENT_REVISION = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
TEACHER = "Qwen/Qwen2.5-Coder-7B-Instruct"
TEACHER_REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
CACHE = "/cache/huggingface/hub"
VOLUMES = {"/cache": recipe.cache, "/vol": recipe.volume}
ROOT = Path("/vol/sft/distillation/qwen_off_policy_forward_kl")
TOTAL_TOKENS = 2_000_000
BATCH_TOKENS = 8192
PEAK_LR = 2e-5
EOS = "<|im_end|>"
PROMPTED_TOKENS = 250_000
BUDGETS = ("zero", "low", "medium", "high")
POLICY_INITIALIZER = "qwen-common-teacher-250k-v1"


def user_text(native, ids):
    """Recover the ordinary user message from saved native-tokenizer IDs."""
    rendered = native.decode(ids, skip_special_tokens=False)
    prefix, suffix = "User:\n", "\n\nAssistant:\n"
    if not rendered.startswith(prefix) or not rendered.endswith(suffix):
        raise ValueError("Expected one native user turn followed by assistant cue")
    return rendered[len(prefix):-len(suffix)]


def prompt_ids(qwen, user, system=None):
    """Encode a normal Qwen user turn, optionally with a system instruction."""
    messages = [{"role": "user", "content": user}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    return qwen.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


class FourBudgetSampler:
    """Visit independent shuffled SQL pools in round-robin example order."""

    def __init__(self):
        from training.sft_dataset import iter_examples

        self.pools = []
        for budget in BUDGETS:
            rows = sorted(iter_examples(recipe.shared.SQL, f"sql/train/{budget}"),
                          key=lambda row: row["example_id"])
            if not rows:
                raise ValueError(f"Empty SQL pool for {budget}")
            random.Random(42).shuffle(rows)
            self.pools.append(rows)
        self.cursor = 0

    def next(self):
        offset, arm = divmod(self.cursor, len(BUDGETS))
        self.cursor += 1
        pool = self.pools[arm]
        return pool[offset % len(pool)]

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = state["cursor"]


def write_json(path, value):
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


@app.function(image=recipe.image, volumes=VOLUMES, cpu=2, memory=4096, timeout=1800)
def prepare():
    """Cache pinned weights on CPU so downloading does not consume GPU time."""
    from huggingface_hub import snapshot_download

    started = time.perf_counter()
    paths = [
        snapshot_download(name, revision=revision, cache_dir=CACHE,
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
        for name, revision in ((STUDENT, STUDENT_REVISION), (TEACHER, TEACHER_REVISION))
    ]
    if recipe.digest(Path(paths[0]) / "tokenizer.json") != recipe.digest(Path(paths[1]) / "tokenizer.json"):
        raise ValueError("The student and teacher tokenizer files differ")
    recipe.cache.commit()
    return {"paths": paths, "seconds": time.perf_counter() - started}


@app.function(image=recipe.image, volumes=VOLUMES, gpu="L40S", cpu=4,
              memory=24576, timeout=14400, max_containers=1, scaledown_window=2)
def train(prepared, label, max_updates=0, prompted=False, on_policy_direction=None,
          full_budget=False, initializer_label=None):
    """Fit the full 0.5B student against frozen teacher logits, one row at a time."""
    import math
    import torch
    from tokenizers import Tokenizer
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from SFT.distillation.shared_token_kl import shared_token_kl
    from SFT.sql_finetuning.qwen_sft.completion import score_completion

    if on_policy_direction not in (None, "forward", "reverse"):
        raise ValueError("Unsupported on-policy loss direction")
    if on_policy_direction and not prompted:
        raise ValueError("On-policy experiments require the configured teacher prompt")
    if initializer_label and not on_policy_direction:
        raise ValueError("The off-policy run must start from the original student")
    started = time.perf_counter()
    recipe.cache.reload()
    recipe.volume.reload()
    torch.manual_seed(42)
    if prompted:
        sampler = FourBudgetSampler()
    else:
        sampler, _ = recipe.load_sampler(D2Config())
    target_tokens = PROMPTED_TOKENS if prompted and not full_budget else TOTAL_TOKENS
    student_path, teacher_path = prepared["paths"]
    if on_policy_direction:
        student_path = str(ROOT / (initializer_label or POLICY_INITIALIZER) / "model")
    qwen = AutoTokenizer.from_pretrained(student_path, local_files_only=True)
    native = Tokenizer.from_file(str(recipe.shared.ROOT.parent / "tokenizer/tokenizer.json"))
    class NativeEncoder:
        def encode(self, text, add_special_tokens=False):
            return native.encode(text, add_special_tokens=add_special_tokens).ids

    native_encoder = NativeEncoder()
    student = AutoModelForCausalLM.from_pretrained(
        student_path, dtype=torch.float32, local_files_only=True).cuda().train()
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_path, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    teacher.requires_grad_(False)
    # Both checkpoints pad their output heads to different sizes. Extra rows
    # carry no tokenizer ID, so neither softmax includes them.
    vocab = len(qwen)
    if sorted(qwen.get_vocab().values()) != list(range(vocab)) or min(
        student.config.vocab_size, teacher.config.vocab_size
    ) < vocab or qwen.eos_token != EOS:
        raise ValueError("Incompatible Qwen output vocabulary or EOS")
    if student.config.eos_token_id != teacher.config.eos_token_id:
        raise ValueError("Model EOS IDs differ")

    optimizer = torch.optim.AdamW(student.parameters(), lr=PEAK_LR, weight_decay=.01)
    out = ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "resume.pt"
    finished = out / "train-summary.json"
    config = dict(
        student=STUDENT, student_revision=STUDENT_REVISION, teacher=TEACHER,
        teacher_revision=TEACHER_REVISION, batch_tokens=BATCH_TOKENS,
        train_tokens=target_tokens, peak_lr=PEAK_LR, seed=42, pilot_updates=max_updates,
        starting_checkpoint=student_path,
        prefix_source="current student" if on_policy_direction else "fixed dataset",
        loss_direction=on_policy_direction or "forward",
        rollout=dict(batch=ROLLOUT_BATCH, max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE,
                     top_p=1., top_k=0) if on_policy_direction else None,
        common_teacher_prompt=prompted, teacher_messages=common_teacher_messages("<user>") if prompted else None,
        sampling="four SQL budgets, round robin by example" if prompted else "historical high/old replay",
        sql_manifest=recipe.digest(recipe.shared.SQL / "manifest.json"),
        other_manifest=recipe.digest(recipe.shared.ROOT / "manifest.json"))

    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Existing run label has different training settings")
    write_json(config_path, config)
    if finished.exists():
        return json.loads(finished.read_text())
    seen = update = 0
    history = []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        student.load_state_dict(state["student"])
        optimizer.load_state_dict(state["optimizer"])
        sampler.load_state_dict(state["sampler"])
        seen, update, history = state["seen"], state["update"], state["history"]
        if on_policy_direction:
            torch.cuda.set_rng_state(state["rollout_rng"])
        del state

    def model_loss(student_prefix, teacher_prefix, response):
        # Align by response position. The teacher may have a longer prompt,
        # but both models predict the same first response token from the last
        # prompt position and see the same response history thereafter.
        student_ids = torch.tensor([student_prefix + response], device="cuda")
        teacher_ids = torch.tensor([teacher_prefix + response], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sh = student.model(input_ids=student_ids, use_cache=False).last_hidden_state
            with torch.no_grad():
                th = teacher.model(input_ids=teacher_ids, use_cache=False).last_hidden_state
        sh = sh[:, len(student_prefix) - 1:-1]
        th = th[:, len(teacher_prefix) - 1:-1]

        def chunk_loss(s_hidden, t_hidden):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sl = student.lm_head(s_hidden)[..., :vocab]
                with torch.no_grad():
                    tl = teacher.lm_head(t_hidden)[..., :vocab]
            mask = torch.ones(sl.shape[:-1], device=sl.device, dtype=torch.bool)
            return shared_token_kl(sl, tl, mask, on_policy_direction or "forward")

        # Recompute vocabulary logits during backward to avoid saving a full
        # [response length, 152K] float32 distribution for every layer output.
        return sum(checkpoint(chunk_loss, s, t, use_reentrant=False) * s.shape[1]
                   for s, t in zip(sh.split(32, dim=1), th.split(32, dim=1), strict=True))

    def encode_prompt(row):
        start = row["assistant_spans"][0]["start"]
        user = user_text(native, row["input_ids"][:start])
        student_prefix = prompt_ids(qwen, user, None if prompted else TEACHER_SYSTEM)
        teacher_prefix = qwen.apply_chat_template(
            common_teacher_messages(user), tokenize=True, add_generation_prompt=True
        ) if prompted else student_prefix
        return start, student_prefix, teacher_prefix

    while seen < target_tokens and (not max_updates or update < max_updates):
        rows, batch_tokens = [], 0
        truncated = 0
        rollout_seconds = 0.
        rollout_by_budget = {
            budget: dict(n=0, format_adherent=0, length_adherent=0, truncated=0)
            for budget in BUDGETS
        }
        step_start = time.perf_counter()
        while batch_tokens < min(BATCH_TOKENS, target_tokens - seen):
            batch_size = ROLLOUT_BATCH if on_policy_direction else 1
            if on_policy_direction:
                remaining = min(BATCH_TOKENS, target_tokens - seen) - batch_tokens
                batch_size = max(1, min(batch_size, (remaining + 199) // 200))
            batch = [sampler.next() for _ in range(batch_size)]
            encoded = [encode_prompt(row) for row in batch]
            if on_policy_direction:
                rollout_start = time.perf_counter()
                if any(max(len(s), len(t)) + MAX_NEW_TOKENS > 8192 for _, s, t in encoded):
                    raise ValueError("A rollout prompt exceeds the supported context")
                responses = sample_responses(student, qwen, [s for _, s, _ in encoded])
                rollout_seconds += time.perf_counter() - rollout_start
            else:
                responses = [
                    (qwen.encode(native.decode(row["input_ids"][start:-1], skip_special_tokens=False),
                                 add_special_tokens=False) + [qwen.eos_token_id], False)
                    for row, (start, _, _) in zip(batch, encoded, strict=True)
                ]
            # The optimizer stays fixed throughout rollout collection. Once it
            # updates, all prefixes for the next update are sampled anew.
            for row, (_, student_prefix, teacher_prefix), (response, hit_cap) in zip(
                batch, encoded, responses, strict=True,
            ):
                if not response or max(len(student_prefix), len(teacher_prefix)) + len(response) > 8192:
                    raise ValueError(f"Unsupported sequence length for {row['example_id']}")
                rows.append((student_prefix, teacher_prefix, response, row["budget"]))
                batch_tokens += len(student_prefix) + len(response)
                truncated += int(hit_cap)
                if on_policy_direction:
                    budget = row["budget"]
                    quality = score_completion(
                        qwen.decode(response, skip_special_tokens=True), budget, "sql",
                        "length" if hit_cap else "eos", native_encoder,
                        budget_caps=dict(zero=0, low=55, medium=79, high=512),
                    )
                    counts = rollout_by_budget[budget]
                    counts["n"] += 1
                    counts["format_adherent"] += int(quality["format_adherent"])
                    counts["length_adherent"] += int(quality["length_adherent"])
                    counts["truncated"] += int(hit_cap)
        targets = sum(len(response) for _, _, response, _ in rows)
        end = seen + batch_tokens
        warmup = target_tokens * .03
        rate = min(end / warmup, 1) if end < warmup else (
            .1 + .9 * (.5 + .5 * math.cos(math.pi * min((end - warmup) / (target_tokens - warmup), 1))))
        optimizer.param_groups[0]["lr"] = PEAK_LR * rate
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device="cuda")
        for student_prefix, teacher_prefix, response, _ in rows:
            loss = model_loss(student_prefix, teacher_prefix, response) / targets
            loss.backward()
            loss_sum += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        seen = end
        update += 1
        record = dict(update=update, input_tokens=seen, batch_tokens=batch_tokens,
                      targets=targets, budget_examples={b: sum(row[3] == b for row in rows) for b in BUDGETS},
                      **{(on_policy_direction or "forward") + "_kl": loss_sum.item()},
                      grad_norm=norm.item(), rollout_seconds=rollout_seconds,
                      rollout_truncated=truncated,
                      rollout_by_budget=rollout_by_budget if on_policy_direction else None,
                      lr=optimizer.param_groups[0]["lr"], seconds=time.perf_counter() - step_start,
                      peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        history.append(record)
        print(json.dumps(record), flush=True)
        if not max_updates and update % 25 == 0:
            path = state_path.with_suffix(".writing")
            torch.save(dict(student=student.state_dict(), optimizer=optimizer.state_dict(),
                            sampler=sampler.state_dict(), seen=seen, update=update, history=history,
                            rollout_rng=torch.cuda.get_rng_state() if on_policy_direction else None), path)
            path.replace(state_path)
            recipe.volume.commit()

    if not max_updates:
        student.to(dtype=torch.bfloat16).save_pretrained(out / "model")
        qwen.save_pretrained(out / "model")
    result = dict(input_tokens=seen, updates=update, seconds=time.perf_counter() - started,
                  peak_gib=torch.cuda.max_memory_allocated() / 2**30, history=history)
    write_json(finished, result)
    recipe.volume.commit()
    return result


@app.function(image=recipe.image, cpu=.125, timeout=86400)
def pilot(label):
    """Run two updates with the full-screen recipe and persist measurements."""
    prepared = prepare.remote()
    return train.remote(prepared, label, max_updates=2)


@app.function(image=recipe.image, volumes={"/vol": recipe.volume}, cpu=.125, timeout=86400)
def screen(label, prompted=False, on_policy_direction=None):
    """Measure the starting model, train, then score the same prompts again."""
    started = time.perf_counter()
    prepared = prepare.remote()
    baseline_name = POLICY_INITIALIZER if on_policy_direction else label + "-baseline"
    student_system = None if prompted else TEACHER_SYSTEM
    panel_size = 32 if prompted else 0
    baseline_checkpoint = str(ROOT / POLICY_INITIALIZER / "model") if on_policy_direction else prepared["paths"][0]
    baseline = evaluate.generate.remote(baseline_name, baseline_checkpoint, PANEL, student_system, panel_size)
    before_judge_start = time.perf_counter()
    before = judgment.judge.remote(baseline_name, "", 0, wandb_mode="disabled")
    before_judge_seconds = time.perf_counter() - before_judge_start
    trained = train.remote(prepared, label, prompted=prompted, on_policy_direction=on_policy_direction)
    evaluation = evaluate.generate.remote(label, str(ROOT / label / "model"), PANEL, student_system, panel_size)
    after_judge_start = time.perf_counter()
    after = judgment.judge.remote(label, baseline_name, trained["input_tokens"], wandb_mode="disabled")
    result = dict(
        prepare=prepared, baseline_generation=baseline, before=before,
        training={k: v for k, v in trained.items() if k != "history"},
        post_generation=evaluation, after=after,
        before_judge_wall_seconds=before_judge_seconds,
        after_judge_wall_seconds=time.perf_counter() - after_judge_start,
        wall_seconds=time.perf_counter() - started,
    )
    recipe.volume.reload()
    write_json(ROOT / label / "comparison.json", result)
    recipe.volume.commit()
    return result


FULL_OFF = "qwen-common-teacher-off-policy-forward-2m-v1"
FULL_FORWARD = "qwen-common-teacher-on-policy-forward-2m-v1"
FULL_REVERSE = "qwen-common-teacher-on-policy-reverse-2m-v1"
FULL_BASELINE = "qwen-coder-05b-original-full-sft-v1"


def full_metrics(judged):
    """Keep the established zero subset separate from the 3,061-query main score."""
    groups = judged["summary"]
    expected = {f"sql/{budget}": count for budget, count in evaluate.FULL_SFT_COUNTS.items()}
    if {group: values["n"] for group, values in groups.items()} != expected:
        raise ValueError("Full MySQL evaluation has unexpected budget counts")
    main = [groups[f"sql/{budget}"] for budget in ("low", "medium", "high")]
    metrics = ("correct", "format_adherent", "length_adherent")
    return dict(
        original_3061={metric: sum(round(row[metric] * row["n"]) for row in main)
                       for metric in metrics},
        zero_576={metric: round(groups["sql/zero"][metric] * 576) for metric in metrics},
        by_budget=groups,
    )


@app.function(image=recipe.image, volumes={"/vol": recipe.volume}, cpu=.125, timeout=86400,
              max_containers=1)
def full_series():
    """Train three complete checkpoints, then score the original frozen panel."""
    started = time.perf_counter()
    prepared = prepare.remote()
    stages = ((FULL_OFF, None), (FULL_FORWARD, "forward"), (FULL_REVERSE, "reverse"))
    completions = {}
    for label, direction in stages:
        print(f"Training full stage {label}", flush=True)
        trained = train.remote(
            prepared, label, prompted=True, on_policy_direction=direction,
            full_budget=True, initializer_label=FULL_OFF if direction else None,
        )
        if trained["input_tokens"] < TOTAL_TOKENS:
            raise ValueError(f"{label} did not reach the full token budget")
        completions[label] = {key: value for key, value in trained.items() if key != "history"}

    evaluation = {}
    for label in (FULL_BASELINE, FULL_OFF, FULL_FORWARD, FULL_REVERSE):
        print(f"Evaluating the archived full SFT panel for {label}", flush=True)
        path = prepared["paths"][0] if label == FULL_BASELINE else str(ROOT / label / "model")
        generated = evaluate.generate.remote(label, path, evaluate.FULL_SFT_PANEL, None)
        judged = judgment.judge.remote(
            label, "" if label == FULL_BASELINE else FULL_BASELINE,
            completions.get(label, {}).get("input_tokens", 0), wandb_mode="disabled",
        )
        evaluation[label] = dict(generation=generated, scores=full_metrics(judged))
        recipe.volume.reload()
        write_json(ROOT / "full-2m-series-v1.json", dict(
            training=completions, evaluation=evaluation, wall_seconds=time.perf_counter() - started,
            complete=len(evaluation) == 4,
        ))
        recipe.volume.commit()
    return dict(training=completions, evaluation=evaluation, wall_seconds=time.perf_counter() - started)


@app.local_entrypoint()
def main(label: str = "qwen-forward-kl-pilot-v1", mode: str = "pilot"):
    if mode not in ("pilot", "screen", "prompted-screen", "on-policy-forward", "on-policy-reverse", "full-series"):
        raise ValueError("Unknown experiment mode")
    if mode == "full-series":
        call = full_series.spawn()
    elif mode == "pilot":
        call = pilot.spawn(label)
    else:
        direction = mode.rsplit("-", 1)[-1] if mode.startswith("on-policy-") else None
        call = screen.spawn(label, mode != "screen", direction)
    print(call.object_id, flush=True)
