"""Submit the four matched LR comparisons as a detached sequential job."""
from dataclasses import fields, replace
import json

import modal

from Scaling.pretraining_scaling.recipe import IMAGE, OUTPUT
from training.config import TrainConfig, volume, wandb_secret
from training.errors import NumericalDivergence
from training.tracking import verify_uploaded_result
from training.trainer import run_training

app = modal.App('sqlgen-model-lr')
CONTROLS = {'4x128': 'c1', '9x256': 'c3'}


def trial_config(settings, factor):
    """Clone the verified endpoint recipe. Keep AdamW's absolute peak fixed."""
    base = TrainConfig(**{f.name: settings[f.name] for f in fields(TrainConfig)})
    if factor not in (0.25, 0.5, 2.0):
        raise ValueError('Choose one quarter, half or twice the measured control peak')
    return replace(base, peak_lr=base.peak_lr * factor, min_lr=base.min_lr * factor)


@app.function(image=IMAGE, gpu='A10', cpu=4, memory=16384, volumes={'/vol': volume},
              secrets=[wandb_secret], timeout=10800, max_containers=1)
def train(shape: str, factor: float):
    """Use the original token horizon and WSD phases in an independent run directory."""
    return matched_trial(shape, factor)


def matched_trial(shape, factor):
    """Reuse the original budget and persist an independently verified LR trial."""
    volume.reload()
    control = OUTPUT / 'compute_allocation' / f'{shape}-lr-0.013587324409735148' / CONTROLS[shape]
    settings = json.loads((control / 'settings.json').read_text())
    baseline = json.loads((control / 'verified.json').read_text())
    config = trial_config(settings, factor)
    name = f'{shape}-muon-{factor}x'
    return run_comparison(config, shape, name, settings, baseline)


def run_comparison(config, shape, name, settings, baseline):
    """Train in an isolated directory and verify the matched endpoint and charts."""
    directory = OUTPUT / 'model_lr' / name
    summary = dict(shape=shape, factor=config.peak_lr / settings['peak_lr'], peak=config.peak_lr,
                   control_loss=baseline['final']['val/sql_loss'], control_url=baseline['wandb_url'])
    try:
        result = run_training(config, 'dkbsingh7-iit-delhi', 'sqlgen-pretraining-scaling', name,
                              group='model-lr', output_dir=directory, x_axis='tokens_seen',
                              expected_dataset=settings['dataset_identity'])
    except NumericalDivergence as exc:
        summary['divergence'] = str(exc)
    else:
        final = result['history'][-1]
        if final['tokens_seen'] != baseline['tokens'] or result['parameter_count'] != baseline['parameters']:
            raise ValueError('Trial did not match its control exposure or parameter count')
        summary.update(final=final, **verify_uploaded_result(result))
    (directory / 'comparison.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    volume.commit()
    return summary


@app.function(image=IMAGE, timeout=86400)
def study():
    """Finish each verification before starting the next authorized trial."""
    return [train.remote(shape, factor) for shape in CONTROLS for factor in (0.5, 2.0)]


if __name__ == '__main__':
    with modal.enable_output(), app.run(detach=True):
        print('Coordinator:', study.spawn().object_id, flush=True)
