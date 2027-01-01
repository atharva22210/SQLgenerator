"""Run selection and, after a passing data audit, both matched training arms."""
import json

import modal

from .evaluate import evaluate, app as eval_app
from .judge import Judge, app as judge_app
from .select import select, app as select_app
from .train import train, app as train_app

app=modal.App('sqlgen-contrast-rpo-trial')
for component in (eval_app,judge_app,select_app,train_app):
    app.include(component)


@app.local_entrypoint()
def main(select_only: bool = False):
    """Keep both arms identical through mining, ordering, and replay."""
    volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
    receipt=json.loads(b''.join(volume.read_file('/sft/runs/sft1-step8-contrast-rpo-v1/native-audit.json')))
    audit=select.spawn(receipt).get(timeout=490)
    print('CONTRAST_SELECTION_FINAL',json.dumps(audit),flush=True)
    if select_only or not audit['launchable']:
        return
    trial(Judge(),receipt)


def trial(judge,receipt):
    from hashlib import sha256
    volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
    raw=b''.join(volume.read_file('/sft/runs/sft1-step8-contrast-rpo-v1/selection.json'))
    pool=json.loads(raw)
    if not pool['audit']['launchable']:
        raise ValueError('Data gate failed')
    identity=sha256(raw).hexdigest()
    # Training uses frozen native receipts. Bring up the CPU evaluation
    # verifier concurrently so a fixture reload cannot hold the GPUs idle.
    prepared=judge.ready.spawn()
    calls=[train.spawn(arm,identity) for arm in ('rpo','chosen_control')]
    print('CONTRAST_TRAIN_CALLS',json.dumps([c.object_id for c in calls]),flush=True)
    trained=[c.get() for c in calls]
    if prepared.get(timeout=800)!=receipt:
        raise ValueError('The evaluation verifier changed fixture coverage')
    evaluations=[evaluate.spawn(judge.score,result,lane,2) for result in trained for lane in range(2)]
    print('CONTRAST_EVAL_CALLS',json.dumps([c.object_id for c in evaluations]),flush=True)
    print('CONTRAST_TRIAL_DONE',json.dumps([c.get() for c in evaluations]),flush=True)
