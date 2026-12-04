"""Run the bounded middle-model LR search and conditional batch comparison."""
from dataclasses import fields, replace
import json
import math

import modal

from .launch import run_comparison
from Scaling.pretraining_scaling.recipe import IMAGE, OUTPUT
from training.config import TrainConfig, volume, wandb_secret

app = modal.App('sqlgen-middle-lr')


def matched_config(base, peak, batch):
    """Preserve warmup, decay and total exposure in tokens across accumulation sizes."""
    if batch not in (16384, 32768, 65536):
        raise ValueError('Unsupported batch')
    scale = 32768 / batch
    return replace(base, peak_lr=peak, min_lr=peak * base.min_lr / base.peak_lr,
                   max_steps=int(base.max_steps * scale), warmup_steps=int(base.warmup_steps * scale),
                   eval_every=int(base.eval_every * scale),
                   grad_accum_steps=batch // (base.micro_batch_size * base.seq_len))


@app.function(image=IMAGE, gpu='A10', cpu=4, memory=16384, volumes={'/vol': volume},
              secrets=[wandb_secret], timeout=10800, max_containers=1)
def trial(peak: float, batch: int):
    volume.reload()
    control = OUTPUT / 'compute_allocation/6x192-lr-0.013587324409735148/c2'
    settings = json.loads((control / 'settings.json').read_text())
    baseline = json.loads((control / 'verified.json').read_text())
    base = TrainConfig(**{f.name: settings[f.name] for f in fields(TrainConfig)})
    config = matched_config(base, peak, batch)
    return run_comparison(config, '6x192', f'6x192-b{batch}-lr{peak:.9g}', settings, baseline)


@app.function(image=IMAGE, timeout=86400)
def study():
    """Prefer 0.010 in a practical tie. Extend a clear lower edge once."""
    results = [trial.remote(p, 32768) for p in (0.010, 0.005)]
    losses = {r['peak']: r.get('final', {}).get('val/sql_loss', math.inf) for r in results}
    losses[0.020] = results[0]['control_loss']
    best = min(losses.values())
    if losses[0.005] + 0.002 < min(losses[0.010], losses[0.020]):
        results.append(trial.remote(0.0025, 32768))
        return results  # Two batch comparisons would exceed the four-run budget.
    peak = next(p for p in (0.010, 0.020, 0.005) if losses[p] <= best + 0.002)
    for batch in (16384, 65536):
        results.append(trial.remote(peak * math.sqrt(batch / 32768), batch))
    return results


if __name__ == '__main__':
    with modal.enable_output(), app.run(detach=True):
        print('Coordinator:', study.spawn().object_id, flush=True)
