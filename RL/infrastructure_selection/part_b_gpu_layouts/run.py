"""Prepare the 1F verifier before reserving the two A10 devices."""
import json
from pathlib import Path
import time
import modal
from ..part_b_rl_profiling.exp_1f_colocated_rl.reward import app as cpu_app, Judge
from .gpu import app as gpu_app, profile

app = modal.App('sqlgen-1g-layout')
app.include(cpu_app)
app.include(gpu_app)


@app.local_entrypoint()
def main(mode: str):
    """Use --mode sync or --mode async for a fresh ten-step run from SFT-1."""
    if mode not in ('sync','async'):
        raise ValueError('Choose sync or async')
    start = time.monotonic()
    judge = Judge()
    startup, fixtures = judge.ready.remote()
    run_id = f'{mode}-{time.time_ns()}'
    print('Verifier ready', startup, fixtures, flush=True)
    print('Run', run_id, flush=True)
    result = profile.remote(judge.score, run_id, mode=='async')
    result.update(cpu_startup_s=startup, fixtures=fixtures, wall_s=time.monotonic()-start)
    folder = Path('artifacts/rl/1g')/run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(folder)
