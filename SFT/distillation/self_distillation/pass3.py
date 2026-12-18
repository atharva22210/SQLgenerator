"""Measure the incremental yield of one plain third attempt."""

import modal

from .artifacts import ROOT, read, save
from .generate import generate
from .pilot import app as core_app, recipe, score, volume

app = modal.App("sqlgen-50m-plain-pass3")
app.include(core_app)


@app.function(image=recipe.image, volumes={"/vol": volume}, cpu=.125, timeout=7200)
def check(label):
    volume.reload()
    out = ROOT / label
    first = read(out / "first-scored.json")
    second = read(out / "unhinted-scored.json")
    generate.remote(label, "third")
    third = score.remote(label, "third")
    remaining = {r["id"] for r in second if r["outcome"] != "accepted"}
    if remaining != {r["id"] for r in third} or len(remaining) != len(third):
        raise ValueError("Expected one third attempt for each unresolved prompt")
    counts = {}
    for budget in ("zero", "low", "medium", "high"):
        counts[budget] = {
            "prompts": sum(row["budget"] == budget for row in first),
            "first_accepted": sum(row["budget"] == budget and row["outcome"] == "accepted" for row in first),
            "second_accepted": sum(row["budget"] == budget and row["outcome"] == "accepted" for row in second),
            "third_attempted": sum(row["budget"] == budget for row in third),
            "third_accepted": sum(row["budget"] == budget and row["outcome"] == "accepted" for row in third),
        }
    volume.reload()
    save(out / "pass3-summary.json", counts)
    volume.commit()
    print(counts, flush=True)
    return counts


@app.local_entrypoint()
def main(label: str = "fixed-dataset-hint-pilot-v1"):
    print(check.spawn(label).object_id, flush=True)
