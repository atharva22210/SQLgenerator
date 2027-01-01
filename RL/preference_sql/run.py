"""Run audited preference training and the locked inference evaluation."""
import json

import modal

from .judge import ValidationJudge,app as judge_app,verify_training
from .validation import app as validation_app,evaluate
from .worker import app as worker_app,train

app=modal.App('sqlgen-sql-preference-pilot')
app.include(judge_app)
app.include(worker_app)
app.include(validation_app)


@app.local_entrypoint()
def main(evaluation_only: bool=False):
    if not evaluation_only:
        receipt=verify_training.remote()
        print('PREFERENCE_NATIVE_READY',json.dumps(receipt),flush=True)
        result=train.remote(receipt['dataset_sha256'])
        print('PREFERENCE_TRAINED',json.dumps(result),flush=True)
    judge=ValidationJudge()
    # The ready call hydrates the class before the sampler receives its method.
    # Looking up the method first would pass an uninitialized Modal handle.
    identity=judge.ready.remote()
    print('PREFERENCE_VALIDATION_READY',identity,flush=True)
    call=evaluate.spawn(judge.score,identity)
    print('PREFERENCE_VALIDATION_CALL',call.object_id,flush=True)
    validation=call.get()
    print('PREFERENCE_RESULT',json.dumps(validation),flush=True)
