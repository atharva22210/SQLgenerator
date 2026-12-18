"""GPU-only suffix sampling for the paired continuation pilot."""

import time

import modal

from SFT.distillation.self_distillation.artifacts import EXPORT, MAX_NEW, ROOT, read, save, selection_key
from SFT.distillation.self_distillation.generate import VOLUMES, _load_engine, image, volume

app = modal.App("sqlgen-50m-continuation-sampling")
gpu_image = image.add_local_python_source("SFT.distillation.on_policy_self_distillation")


@app.function(image=gpu_image, volumes=VOLUMES, gpu="A10", cpu=4, memory=16384,
              timeout=1800, scaledown_window=2)
def sample_continuations(label):
    """Append suffixes to the exact frozen response IDs, with a shared token cap."""
    from vllm import SamplingParams

    volume.reload()
    config = read(EXPORT / "model/config.json")
    limit = config["max_position_embeddings"]
    pending = {}
    for name in ("ordinary", "schema"):
        root = ROOT / f"{label}-{name}"
        if not (root / "first-generation.json").exists():
            pending[name] = read(root / "panel.json")
    if not pending:
        return
    started = time.perf_counter()
    engine = _load_engine(limit, config["head_dim"])
    for name, rows in pending.items():
        prompts, params = [], []
        for row in rows:
            prefix = row["prefix_ids"]
            ids = row["prompt_ids"] + prefix
            remaining = MAX_NEW - len(prefix)
            if remaining < 1 or len(ids) + remaining > limit:
                raise ValueError(f"Out-of-context prefix: {row['id']}")
            # The request ID has the cut and draw index, but no condition.
            # Both contexts therefore use the same seed for each comparison.
            seed = int.from_bytes(selection_key(f"suffix:{row['id']}")[:4], "little")
            prompts.append(dict(prompt_token_ids=ids))
            params.append(SamplingParams(temperature=.8, top_p=.95, seed=seed,
                                         max_tokens=remaining, stop_token_ids=[0], detokenize=False))
        answers = []
        for row, output in zip(rows, engine.generate(prompts, params, use_tqdm=False), strict=True):
            sample = output.outputs[0]
            ids = row["prefix_ids"] + list(sample.token_ids)
            answers.append(dict(id=row["id"], ids=ids, stop=sample.finish_reason))
        save(ROOT / f"{label}-{name}" / "first-generation.json", dict(rows=answers))
        volume.commit()
        print(f"{name}: {len(answers)} generated suffixes", flush=True)
    save(ROOT / label / "generation-time.json", dict(seconds=time.perf_counter() - started))
    volume.commit()
