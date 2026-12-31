"""Launch one shuffled, Gretel-only GRPO cycle with the existing adaptive sampler."""

from datetime import datetime, timezone
import re
import time

import modal

from RL.full_cycle.gpu import app as gpu_app, runtime, train


app = modal.App('sqlgen-gretel-only-grpo')
app.include(gpu_app)

if modal.is_local():
    # Only the launcher constructs the verifier. Its MySQL image and imports
    # belong to the CPU judge, not to the remote handoff process.
    from RL.hyperparameter_search.verifier import Judge, app as judge_app

    app.include(judge_app)


@app.function(image=runtime, timeout=7300, cpu=0.125, memory=512, retries=0)
def orchestrate(ready, score, run_id, deadline):
    """Keep the verifier-to-GPU handoff alive in a single detached app."""
    startup = ready.spawn()
    try:
        digest, seconds, fixtures = startup.get(timeout=max(1, min(600, deadline-time.time())))
    except modal.exception.TimeoutError:
        startup.cancel(terminate_containers=True)
        raise
    print('VERIFIER_READY', round(seconds, 2), 'seconds', fixtures, 'Gretel fixtures', flush=True)
    job = train.spawn(score, run_id, digest, deadline, gretel_only=True)
    print('GPU_CALL', job.object_id, flush=True)
    try:
        return job.get(timeout=max(1, deadline-time.time()+30))
    except modal.exception.TimeoutError:
        job.cancel(terminate_containers=True)
        raise


@app.local_entrypoint()
def main(run_id: str = '', minutes: int = 105):
    """Use one A10, reserving one run ID for the checkpoint and its recovery."""
    from RL.gretel_grpo.report import archive

    run_id = run_id or datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-gretel'
    if not re.fullmatch('[a-zA-Z0-9-]+', run_id) or not 10 <= minutes <= 120:
        raise ValueError('Expected a safe run ID and a bounded duration in minutes')
    deadline = time.time() + 60*minutes
    print('RUN_ID', run_id, 'DEADLINE_UTC', datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
          flush=True)
    judge = Judge(gretel_only=True)
    job = orchestrate.spawn(judge.ready.hydrate(), judge.score.hydrate(), run_id, deadline)
    print('CYCLE_CALL', job.object_id, flush=True)
    receipt = job.get()
    print('TRAIN_RESULT', receipt, flush=True)
    if receipt['state'] != 'completed':
        raise RuntimeError(f"Cycle ended in {receipt['state']} at update {receipt['completed_updates']}")
    print('REPORT', archive(run_id), flush=True)
