"""Launch one curriculum cycle with the shared SQL verifier and A10 learner."""

from datetime import datetime, timezone
import time

import modal

from RL.full_cycle.gpu import app as gpu_app, train
from RL.hyperparameter_search.verifier import Judge, app as judge_app

app = modal.App('sqlgen-grpo-curriculum')
app.include(judge_app)
app.include(gpu_app)


@app.local_entrypoint()
def main(run_id: str = ''):
    """Supply an existing ID only to recover an interrupted cycle on the volume."""
    run_id = run_id or datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S') + '-curriculum'
    if not all(c.isalnum() or c == '-' for c in run_id):
        raise ValueError('Invalid run ID')
    deadline = time.time() + 7200
    print('RUN_ID', run_id, flush=True)
    judge = Judge()
    job = judge.ready.spawn()
    try:
        digest, seconds, fixtures = job.get(timeout=1200)
        print('VERIFIER_READY', seconds, fixtures, flush=True)
        job = train.spawn(judge.score, run_id, digest, deadline, curriculum=True)
        print('GPU_CALL', job.object_id, flush=True)
        result = job.get(timeout=max(1, deadline-time.time()))
    except modal.exception.TimeoutError:
        job.cancel(terminate_containers=True)
        raise
    print('RESULT', result, flush=True)
    if result['state'] != 'completed':
        raise RuntimeError(result['state'])
