"""Run one named shape on one A10, with a local coordinator and a pinned dataset."""
from dataclasses import replace
import json
import math
from pathlib import Path

import modal

from training.config import image, volume, wandb_secret
from training.schedules import learning_rate
from training.tracking import verify_uploaded_result
from training.trainer import run_training
from .launch import ROOT, verify_diagnostics
from .plan import MILESTONES, calibration_config
from .probe import CalibrationProbe

app = modal.App('sqlgen-aspect-shapes')
PARAMETERS = {'wide': 34_800_384, 'deep': 34_160_384, 'deep-discount': 34_160_384}


def shape_config(case):
    """Return the matched 1000-update recipe. Both deep cases share seed and shape."""
    if case not in PARAMETERS:
        raise ValueError(f'Choose one of {list(PARAMETERS)}')
    layers, width = (3, 640) if case == 'wide' else (13, 384)
    peak = 0.02 * math.sqrt(6 / layers) if case == 'deep-discount' else 0.02
    return replace(calibration_config(peak), n_layers=layers, d_model=width,
                   n_heads=width // 64, n_kv_heads=width // 128,
                   ffn_dim=width * 11 // 4, readout_base_width=512)


@app.function(image=image, gpu='A10', cpu=4, memory=16384, timeout=7200,
              max_containers=1, scaledown_window=2, volumes={'/vol': volume},
              secrets=[wandb_secret])
def train(case: str, smoke: bool, entity: str):
    """Use separate durable smoke/full directories. Repeating a case resumes it."""
    config = shape_config(case)
    name = case + ('-smoke' if smoke else '-full')
    directory = ROOT / 'shape-sql40-v1' / name
    reference = json.loads(Path(__file__).with_name('measured_results.json').read_text())
    if smoke:
        # Exercise the normal schedule and actual 4096-token memory footprint.
        config = replace(config, val_batches=2)
    result = run_training(config, entity, 'sqlgen-aspect-shapes', name,
                          output_dir=directory, group='shape-sql40-v1',
                          expected_dataset=reference['plan']['dataset_identity'],
                          milestone_updates=MILESTONES, stop_after_update=2 if smoke else None,
                          x_axis='tokens_seen', probe_factory=CalibrationProbe)
    history = result['history']
    expected_steps = 2 if smoke else config.max_steps
    if (result['parameter_count'] != PARAMETERS[case] or len(history) != expected_steps
            or history[-1]['tokens_seen'] != 32768 * expected_steps):
        raise ValueError('Shape count or training budget differs from plan')
    for update, row in enumerate(history, 1):
        lr = learning_rate(update, config)
        companion = lr * config.companion_peak_lr / config.peak_lr
        if not (math.isclose(row['train/lr'], lr) and math.isclose(row['train/companion_lr'], companion)):
            raise ValueError(f'Incorrect learning rate at update {update}')
    # Verify on this worker using its W&B secret. No second container is allocated.
    verification = verify_uploaded_result(result)
    verify_diagnostics(result)
    seconds = sum(32768 / row['perf/effective_non_pad_tokens_per_sec'] for row in history)
    summary = dict(case=case, smoke=smoke, checkpoint=result['checkpoint'],
                   parameter_count=result['parameter_count'], final=history[-1],
                   peak_reserved_gib=max(r['perf/peak_reserved_gib'] for r in history),
                   training_tokens_per_second=32768 * len(history) / seconds, **verification)
    (directory / 'verified.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    volume.commit()
    return summary


@app.local_entrypoint()
def main(case: str, smoke: bool = False, entity: str = 'dkbsingh7-iit-delhi'):
    """Submit a single shape, wait for validation and print its verified measurements."""
    shape_config(case)
    print(json.dumps(train.remote(case, smoke, entity), indent=2))
