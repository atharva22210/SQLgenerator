"""Launch exactly one approved dynamic GRPO run and enforce its elapsed limit."""

import json
from datetime import datetime, timezone
from pathlib import Path
import time

import modal

from RL.hyperparameter_search.verifier import Judge, app as judge_app
from .gpu import app as gpu_app, train
from .evaluate_validation import score_validation

app = modal.App('sqlgen-grpo-dynamic16-cycle')
app.include(judge_app)
app.include(gpu_app)


@app.local_entrypoint()
def main(run_id: str = '', minutes: int = 120, finish_eval_by: str = ''):
    """Use a single A10 plus its CPU judge within the approved two-hour window."""
    if not 10 <= minutes <= 120:
        raise ValueError('Expected a time limit within the approved two-hour window')
    run_id = run_id or datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-dynamic16'
    if any(not (ch.isalnum() or ch=='-') for ch in run_id):
        raise ValueError('Invalid run ID')
    deadline = time.time()+60*minutes
    if finish_eval_by:
        cutoff = datetime.fromisoformat(finish_eval_by)
        if cutoff.tzinfo is None or not time.time() < cutoff.timestamp() <= deadline:
            raise ValueError('Recovery needs an approved upcoming deadline with its timezone')
        deadline = cutoff.timestamp()
    print('RUN_ID',run_id,'DEADLINE_UTC',datetime.fromtimestamp(deadline,timezone.utc).isoformat(),flush=True)
    judge = Judge()
    prepared = judge.ready.spawn()
    try:
        digest,seconds,fixtures = prepared.get(timeout=max(1,deadline-time.time()-180))
    except modal.exception.TimeoutError:
        prepared.cancel(terminate_containers=True)
        raise
    print('VERIFIER_READY',digest,round(seconds,2),fixtures,flush=True)
    trial = train.spawn(judge.score,run_id,digest,deadline,evaluation_only=bool(finish_eval_by))
    print('GPU_CALL',trial.object_id,flush=True)
    try:
        result = trial.get(timeout=max(1,deadline-time.time()))
    except modal.exception.TimeoutError:
        trial.cancel(terminate_containers=True)
        result = dict(run_id=run_id,state='time_limit',phase='launcher')
    output = Path('artifacts/rl/full_cycle')/run_id
    output.mkdir(parents=True,exist_ok=True)
    (output/'launcher-result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('RESULT',json.dumps(result),flush=True)


@app.local_entrypoint()
def validation(run_id: str = '20261230-115445-dynamic16'):
    """Bound both the verifier startup and the evaluation-only GPU call."""
    if not run_id or any(not (ch.isalnum() or ch == '-') for ch in run_id):
        raise ValueError('Invalid run ID')
    deadline = time.time() + 25 * 60
    judge = Judge()
    prepared = judge.ready.spawn()
    try:
        digest, seconds, fixtures = prepared.get(timeout=420)
    except modal.exception.TimeoutError:
        prepared.cancel(terminate_containers=True)
        raise
    print('VERIFIER_READY', round(seconds, 2), fixtures, flush=True)
    job = score_validation.spawn(judge.score, run_id, digest, deadline)
    print('GPU_CALL', job.object_id, flush=True)
    try:
        summary = job.get(timeout=max(1, deadline - time.time()))
    except modal.exception.TimeoutError:
        job.cancel(terminate_containers=True)
        raise
    print('FINAL_VALIDATION', json.dumps(summary), flush=True)
