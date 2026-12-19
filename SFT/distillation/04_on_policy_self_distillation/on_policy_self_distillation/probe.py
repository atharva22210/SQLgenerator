"""Fixed train/validation prefix probes for comparing saved student checkpoints."""
from collections import defaultdict
import json
from pathlib import Path

import modal
from .diagnostics import EVAL, EVALUATION_BASELINE, RUNS
from .metrics import BUDGETS
from .hints import build_teacher_messages
from SFT.distillation.self_distillation.artifacts import ROOT, TOKENIZER, USER, ASSISTANT, read, selection_key
from SFT.distillation.self_distillation.fixed_run import INIT, VOLUMES, forward_kl_sum, recipe, volume

app = modal.App("sqlgen-pruned-fixed-kl")


@app.function(image=recipe.image, volumes=VOLUMES, cpu=4, memory=12288, timeout=900)
def make_probe():
    """Match fixed baseline-generated answer prefixes with ordinary and pruned prompts."""
    from tokenizers import Tokenizer


    volume.reload()
    tok = Tokenizer.from_file(str(TOKENIZER))
    train = {r["id"]: r for r in read(ROOT / RUNS[1] / "train-prompts.json")}
    folder = EVAL / EVALUATION_BASELINE
    val = read(folder / "scored.json")
    prompts = read(folder / "prompts.json")
    probes = defaultdict(list)
    # Use frozen ordinary SFT generations for both splits. Keep failed answers.
    sampled = {}
    for shard in range(22):
        path = ROOT / f"fixed-plain-three-draw-2m-v1-shard-{shard:02d}" / "first-generation.json"
        for row in read(path)["rows"]:
            if row["id"] in train:
                sampled[row["id"]] = row
    for budget in BUDGETS:
        items = sorted((r for r in train.values() if r["budget"] == budget and r["id"] in sampled),
                       key=lambda r: selection_key("probe:" + r["id"]))
        for row in items[:32]:
            ids = sampled[row["id"]]["ids"]
            probes["train"].append(dict(row, source=row["id"].split(":")[-1], response_ids=ids))
        order = sorted((i for i, row in enumerate(val) if row["budget"] == budget),
                       key=lambda i: selection_key("probe:" + str(val[i]["id"])))
        for i in order:
            item = val[i]
            ids = prompts[i]
            user = tok.decode(ids, skip_special_tokens=False)[len(USER):-len(ASSISTANT)]
            messages, _ = build_teacher_messages(user, item["reference"])
            if messages["schema"] == user:
                continue
            teacher = tok.encode(USER + messages["schema"] + ASSISTANT, add_special_tokens=False).ids
            generation = read(folder / f"generations-{i//256*256}.json")[i%256]
            probes["val"].append(dict(id=item["id"], source=str(item["source_id"]), budget=budget,
                                      prompt_ids=ids, teacher_ids=teacher, response_ids=generation["ids"]))
            if sum(r["budget"] == budget for r in probes["val"]) == 32:
                break
        for split in ("train", "val"):
            if sum(r["budget"] == budget for r in probes[split]) != 32:
                raise ValueError(f"Insufficient {split}/{budget} rows")
    if {r["source"] for r in probes["train"]} & {r["source"] for r in probes["val"]}:
        raise ValueError("Overlapping probe source IDs")
    return dict(probes)


@app.function(image=recipe.image, volumes=VOLUMES, gpu="A10", cpu=2, memory=8192, timeout=900, scaledown_window=2)
def measure(probes, names):
    """Measure mean forward KL per assistant token on identical prefixes across runs."""
    import torch
    from model.transformer_35m import Transformer, TransformerConfig
    volume.reload()
    state = torch.load(INIT, map_location="cpu", weights_only=True)
    config = TransformerConfig(**state["model_config"])
    teacher, student = [Transformer(config).cuda().eval() for _ in range(2)]
    teacher.load_state_dict(state["model"])
    results = {}
    with torch.no_grad():
        for name in ["initial", *names]:
            if name != "initial":
                state = torch.load(Path("/vol/sft/runs") / name / "latest.pt", map_location="cpu", weights_only=True)
            student.load_state_dict(state["model"])
            results[name] = {}
            for split, rows in probes.items():
                total = sum(forward_kl_sum(student, teacher, rows[i:i+8]).item()
                            for i in range(0, len(rows), 8))
                tokens = sum(len(row["response_ids"]) for row in rows)
                results[name][split] = dict(tokens=tokens, kl=total/tokens, ids=[r["id"] for r in rows])
    return results


@app.local_entrypoint()
def main(output: str, extra: str = ""):
    probes = make_probe.remote()
    result = measure.remote(probes, [*RUNS, *([extra] if extra else [])])
    Path(output).write_text(json.dumps(result, indent=2))
