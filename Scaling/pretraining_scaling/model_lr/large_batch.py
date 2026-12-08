"""Detached 9×256 batch comparison with one shared time allowance."""
from dataclasses import fields, replace
import json
import math
import time

import modal

from Scaling.pretraining_scaling.recipe import IMAGE, OUTPUT
from training.config import TrainConfig, volume, wandb_secret
from training.schedules import wsd_boundaries
from .launch import run_comparison

app = modal.App('sqlgen-9x256-batch')


def batch_config(base, batch):
    """Round each token boundary to an update. 4259 baseline updates need 2130 at 64K."""
    if batch not in (16384, 65536):
        raise ValueError('Expected one of the two outer batches')
    scale = 32768 / batch
    warm, fork = wsd_boundaries(base)
    steps, warm, fork = (round(x * scale) for x in (base.max_steps, warm, fork))
    return replace(base, peak_lr=base.peak_lr / math.sqrt(scale),
                   min_lr=base.min_lr / math.sqrt(scale), warmup_steps=warm,
                   max_steps=steps, wsd_stable_frac=(fork-warm)/steps,
                   wsd_decay_frac=(steps-fork)/steps, eval_every=round(base.eval_every*scale),
                   grad_accum_steps=batch // (base.micro_batch_size * base.seq_len))


@app.function(image=IMAGE, gpu='A10', cpu=4, memory=16384, volumes={'/vol': volume},
              secrets=[wandb_secret], timeout=4000, startup_timeout=120, retries=0,
              scaledown_window=2, max_containers=1)
def trial(batch: int):
    volume.reload()
    path = OUTPUT / 'model_lr/9x256-muon-0.5x'
    settings = json.loads((path / 'settings.json').read_text())
    control = json.loads((path / 'comparison.json').read_text())
    base = TrainConfig(**{f.name: settings[f.name] for f in fields(TrainConfig)})
    config = batch_config(base, batch)
    tokens = batch * config.max_steps
    if abs(tokens-control['final']['tokens_seen']) > batch/2:
        raise ValueError('Token budget differs by more than a half-update')
    expected = dict(tokens=tokens, parameters=settings['parameter_count'],
                    final=control['final'], wandb_url=control['wandb_url'])
    return run_comparison(config, '9x256', f'9x256-b{batch}-lr{config.peak_lr:.9g}', settings, expected)


@app.function(image=IMAGE, cpu=0.125, memory=256, timeout=7800, retries=0)
def study():
    """Share the remaining time between trials; allow the smaller batch the balance."""
    deadline = time.monotonic() + 7500
    results = []
    for batch in (65536, 16384):
        seconds = min(4000 if batch == 65536 else 7500, int(deadline-time.monotonic())-125)
        if seconds < 1:
            raise RuntimeError('Time allowance exhausted')
        results.append(trial.with_options(timeout=seconds).remote(batch))
    return results


if __name__ == '__main__':
    with modal.enable_output(), app.run(detach=True):
        print('Coordinator:', study.spawn().object_id, flush=True)
