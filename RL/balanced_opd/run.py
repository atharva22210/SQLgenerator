"""Launch the audited balanced SFT-1 distillation pilot."""

import json
import time
import modal
from .judge import Judge, app as judge_app
from .worker import experiment, app as worker_app

app=modal.App('sqlgen-sft1-balanced-opd')
app.include(judge_app)
app.include(worker_app)


@app.local_entrypoint()
def main():
    deadline=time.time()+40*60
    judge=Judge()
    ready=judge.ready.spawn()
    try:
        identity,summary=ready.get(timeout=480)
    except modal.exception.TimeoutError:
        ready.cancel(terminate_containers=True)
        raise
    print('NATIVE_AUDIT',json.dumps(summary),flush=True)
    job=experiment.spawn(judge.score,identity,deadline)
    print('GPU_CALL',job.object_id,flush=True)
    try:
        result=job.get(timeout=max(1,deadline-time.time()))
    except modal.exception.TimeoutError:
        job.cancel(terminate_containers=True)
        raise
    print('OPD_RESULT',json.dumps(result),flush=True)
