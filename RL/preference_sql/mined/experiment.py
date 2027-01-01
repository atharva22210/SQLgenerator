"""Run the approved controlled pilot and gate frozen evaluation on retention."""
import json

import modal

from .evaluate import app as eval_app,evaluate_dev,evaluate_frozen
from .learn import ARMS,app as learn_app,train_arm
from .verify import Judge,app as judge_app
from RL.preference_sql.judge import ValidationJudge,app as frozen_app

app=modal.App('sqlgen-mined-preference-experiment')
app.include(eval_app)
app.include(learn_app)
app.include(judge_app)
app.include(frozen_app)


@app.local_entrypoint()
def main(eval_only: bool=False):
    if not eval_only:
        calls={arm:train_arm.spawn(arm) for arm in ARMS}
        print('MINED_TRAIN_CALLS',json.dumps({k:v.object_id for k,v in calls.items()}),flush=True)
        print('MINED_TRAIN_DONE',json.dumps({k:v.get() for k,v in calls.items()}),flush=True)
    judge=Judge(mode='combined')
    judge.ready.remote()
    call=evaluate_dev.spawn(judge.score)
    print('MINED_DEV_CALL',call.object_id,flush=True)
    result=call.get()
    print('MINED_DEV_RESULT',json.dumps(result),flush=True)
    if result['promoted'] is None:
        print('MINED_STOP_AT_DEV',flush=True)
        return
    frozen=ValidationJudge()
    digest=frozen.ready.remote()
    call=evaluate_frozen.spawn(frozen.score,digest)
    print('MINED_HOLDOUT_CALL',call.object_id,flush=True)
    print('MINED_HOLDOUT_RESULT',json.dumps(call.get()),flush=True)
