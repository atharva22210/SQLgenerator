"""Measure identical three-update training jobs on A10 and H100."""
from pathlib import Path
import json
import shutil
import modal
from .train import ROOT, VOLUMES, fit_pruned_forward_kl, recipe, volume

app = modal.App("sqlgen-pruned-gpu-timing")


def benchmark(gpu):
    """Use a GPU-specific scratch checkpoint and the same immutable prompt bytes."""
    volume.reload()
    label = "pruned-timing-v1-" + gpu
    root = ROOT / label
    root.mkdir(exist_ok=True)
    for name in ("train-manifest.json", "train-prompts.json"):
        shutil.copyfile(ROOT / "on-policy-pruned-kl-2m-v1" / name, root / name)
    volume.commit()
    return fit_pruned_forward_kl.local(label, False, 2_000_000, "disabled", benchmark=True)


options = dict(image=recipe.image, volumes=VOLUMES, cpu=4, memory=16384, timeout=600, scaledown_window=2)


@app.function(gpu="A10", **options)
def a10():
    return benchmark("A10")


@app.function(gpu="H100", **options)
def h100():
    return benchmark("H100")


@app.local_entrypoint()
def main(output: str):
    data = {}
    for gpu, fn in (("A10", a10), ("H100", h100)):
        data[gpu] = fn.remote()
        Path(output).write_text(json.dumps(data, indent=2))
