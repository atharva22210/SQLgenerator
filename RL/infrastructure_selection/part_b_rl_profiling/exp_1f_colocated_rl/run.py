"""Preload the CPU verifier, then allocate the single shared GPU."""
import json
from pathlib import Path
import time
import modal
from .gpu import app as gpu_app, profile
from .reward import app as reward_app, Judge

app = modal.App('sqlgen-1f-colocated')
app.include(gpu_app)
app.include(reward_app)


@app.local_entrypoint()
def main():
    """Launch only the bounded profile. Keep the summary on the laptop."""
    start = time.monotonic()
    judge = Judge()
    startup, fixtures = judge.ready.remote()
    print('Verifier ready', startup, fixtures, flush=True)
    run_id = str(time.time_ns())
    print('Run', run_id, flush=True)
    result = profile.remote(judge.score, run_id)
    result.update(cpu_startup_s=startup, fixtures=fixtures, wall_s=time.monotonic()-start)
    folder = Path('artifacts/rl/1f')/run_id
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(folder)
