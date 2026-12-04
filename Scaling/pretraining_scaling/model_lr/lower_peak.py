"""One budget-limited extension of each outer model's LR grid."""
import modal

from .launch import matched_trial
from Scaling.pretraining_scaling.recipe import IMAGE
from training.config import volume, wandb_secret

app = modal.App('sqlgen-lower-peak')


@app.function(image=IMAGE, gpu='A10', cpu=4, memory=16384, volumes={'/vol': volume},
              secrets=[wandb_secret], timeout=3200, startup_timeout=120,
              scaledown_window=2, max_containers=1, retries=0)
def lower_peak(shape: str):
    """Cap GPU time and resume only the quarter-rate run for this shape."""
    return matched_trial(shape, 0.25)


@app.function(image=IMAGE, cpu=0.125, memory=256, timeout=6900, retries=0)
def study():
    """Run the higher-priority large model first. A timeout stops the sequence."""
    return [lower_peak.remote(shape) for shape in ('9x256', '4x128')]


@app.function(image=IMAGE, cpu=0.125, memory=256, timeout=3000, retries=0)
def finish_trials():
    """Resume the interrupted large run, then allow the small run its own time budget."""
    results = []
    for shape, seconds in [('9x256', 1000), ('4x128', 1400)]:
        worker = lower_peak.with_options(timeout=seconds)
        results.append(worker.remote(shape))
    return results


if __name__ == '__main__':
    with modal.enable_output(), app.run(detach=True):
        print('Coordinator:', study.spawn().object_id, flush=True)
