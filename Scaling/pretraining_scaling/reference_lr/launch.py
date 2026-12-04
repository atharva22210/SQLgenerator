"""Run one direct Muon peak trial against the 13×384 controls."""
from dataclasses import replace
import json

import modal

from Scaling.pretraining_scaling.recipe import IMAGE, OUTPUT, model_recipe, reference_dataset
from training.config import volume, wandb_secret
from training.tracking import verify_uploaded_result
from training.trainer import run_training

app = modal.App('sqlgen-reference-lr')


@app.function(name="reference_trial", image=IMAGE, gpu='A10', cpu=4, memory=16384, timeout=7200,
              max_containers=1, volumes={'/vol': volume}, secrets=[wandb_secret])
def train(peak: float, smoke: bool, entity: str):
    """Train one candidate from seed 1. Smoke keeps the original LR trajectory."""
    if peak not in (0.007, 0.0035):
        raise ValueError('Use 0.007 first, then 0.0035 for a clear lower-edge win')
    config = model_recipe(13, 384, peak)
    name = f'lr-{peak}' + ('-smoke' if smoke else '')
    if smoke:
        config = replace(config, val_batches=2)
    result = run_training(config, entity, 'sqlgen-pretraining-scaling', name,
                          output_dir=OUTPUT / 'reference_lr' / name, group='reference-lr',
                          expected_dataset=reference_dataset(), x_axis='tokens_seen',
                          stop_after_update=2 if smoke else None)
    final = result['history'][-1]
    if final['tokens_seen'] != result['updates'] * 32768 or result['parameter_count'] != 34160384:
        raise ValueError('Reference recipe differs from the measured controls')
    summary = dict(peak=peak, smoke=smoke, final=final, checkpoint=result['checkpoint'],
                   **verify_uploaded_result(result))
    directory = OUTPUT / 'reference_lr' / name
    (directory / 'verified.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    volume.commit()
    return summary


@app.local_entrypoint()
def main(peak: float = 0.007, smoke: bool = False, entity: str = 'dkbsingh7-iit-delhi'):
    print(json.dumps(train.remote(peak, smoke, entity), indent=2))
