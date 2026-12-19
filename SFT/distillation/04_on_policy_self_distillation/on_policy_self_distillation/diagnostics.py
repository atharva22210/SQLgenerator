"""Read saved training and evaluation artifacts without modifying checkpoints."""
from collections import Counter
from pathlib import Path
import json
import modal

from SFT.distillation.self_distillation.fixed_run import EVALUATION_BASELINE, VOLUMES, recipe, volume
from SFT.distillation.self_distillation.artifacts import ROOT, read
from SFT.distillation.qwen_off_policy_forward_kl.run import FourBudgetSampler, ROOT as QWEN
from SFT.distillation.off_policy_kd.config import D2Config

app = modal.App("sqlgen-distillation-coverage")
RUNS = ("on-policy-pruned-kl-screen-v1", "on-policy-pruned-kl-2m-v1")
EVAL = Path("/vol/sft/evaluations")


def coverage(rows):
    """Count source questions once across multiple budget versions."""
    return dict(draws=len(rows), sources=len({str(r["source_id"]) for r in rows
                                             if "abstention" not in r["example_id"]}),
                budgets=Counter(r["budget"] for r in rows))


@app.function(image=recipe.image, volumes=VOLUMES, cpu=4, memory=16384, timeout=1200)
def audit(extra=""):
    """Replay deterministic sampler order and pair held-out rows by example ID."""
    from sqlglot import parse_one, exp
    from sqlglot.errors import SqlglotError
    volume.reload()
    sampler = FourBudgetSampler()
    data = dict(pool=coverage([r for pool in sampler.pools for r in pool]))
    data["qwen"] = {}
    for path in QWEN.glob("*/*.json"):
        if path.stat().st_size > 10_000_000:
            continue
        obj = read(path)
        if not isinstance(obj, dict) or not obj.get("history"):
            continue
        history = obj["history"]
        if "budget_examples" not in history[0]:
            continue
        counts = Counter()
        for row in history:
            counts.update(row["budget_examples"])
        data["qwen"][str(path.relative_to(QWEN))] = dict(counts)
    for name, counts in list(data["qwen"].items()):
        if "common" in name or "full" in name or "on-policy" in name:
            sampler.cursor = 0
            rows = [sampler.next() for _ in range(sum(counts.values()))]
            if coverage(rows)["budgets"] == counts:
                data["qwen"][name] = coverage(rows)
    replay, _ = recipe.load_sampler(D2Config())
    rows, tokens = [], 0
    while tokens < 2_000_000:
        row = replay.next()
        rows.append(row)
        tokens += row["sequence_length"]
    data["gold"] = dict(coverage(rows), tokens=tokens, kinds=Counter(r["example_id"].split(":")[0] for r in rows))
    fixed = ROOT / "fixed-plain-three-draw-2m-v1"
    panel = read(fixed / "panel.json")
    data["fixed_panel"] = len({r["source_id"] for r in panel})
    data["checkpoints"] = {name: [p.name for p in (Path("/vol/sft/runs") / name).glob("*.pt")] for name in RUNS}
    base = read(EVAL / EVALUATION_BASELINE / "scored.json")
    data["paired"] = {}
    for name in (*RUNS, *([extra] if extra else [])):
        after = read(EVAL / name / "scored.json")
        changes = []
        for old, new in zip(base, after, strict=True):
            assert old["id"] == new["id"]
            if bool(old["correct"]) == bool(new["correct"]):
                continue
            good, bad = (old, new) if old["correct"] else (new, old)
            category = "wrong_result" if bad["runnable"] else "execution_failure"
            if not bad["generated_sql"]:
                category = "missing_sql"
            elif bad["truncated"]:
                category = "truncated"
            features = []
            try:
                a, b = [parse_one(r["generated_sql"], read="mysql") for r in (good, bad)]
                for feature, kind in (("filter", exp.Where), ("join", exp.Join), ("group", exp.Group),
                                      ("aggregate", exp.AggFunc), ("order", exp.Order), ("limit", exp.Limit)):
                    if list(a.find_all(kind)) != list(b.find_all(kind)):
                        features.append(feature)
                if a.selects != b.selects:
                    features.append("projection")
            except (SqlglotError, AttributeError, RecursionError, TypeError):
                features.append("parse_failure")
            changes.append(dict(budget=old["budget"], lost=bool(old["correct"]), category=category,
                                features=features, id=old["id"]))
        data["paired"][name] = changes
    return data


@app.local_entrypoint()
def main(output: str, extra: str = ""):
    Path(output).write_text(json.dumps(audit.remote(extra), indent=2))


@app.function(image=recipe.image, volumes=VOLUMES, cpu=2, memory=16384, timeout=900)
def replay_original():
    """Reconstruct the original unprompted run in its own tokenizer's units."""
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer
    from SFT.distillation.qwen_off_policy_forward_kl.run import prompt_ids, user_text, TEACHER_SYSTEM

    volume.reload()
    native = Tokenizer.from_file(str(recipe.shared.ROOT.parent / "tokenizer/tokenizer.json"))
    qwen = AutoTokenizer.from_pretrained(str(QWEN / "qwen-common-teacher-250k-v1" / "model"),
                                         local_files_only=True)
    sampler, _ = recipe.load_sampler(D2Config())
    rows, tokens = [], 0
    while tokens < 2_000_000:
        row = sampler.next()
        rows.append(row)
        start = row["assistant_spans"][0]["start"]
        user = user_text(native, row["input_ids"][:start])
        answer = native.decode(row["input_ids"][start:-1], skip_special_tokens=False)
        # Replace native EOS with one Qwen EOS, as in the original training loop.
        tokens += len(prompt_ids(qwen, user, TEACHER_SYSTEM)) + len(qwen.encode(answer, add_special_tokens=False)) + 1
    result = dict(coverage(rows), tokens=tokens, kinds=Counter(r["example_id"].split(":")[0] for r in rows))
    print(json.dumps(result), flush=True)
    return result
