"""Run matched balanced validation on the original frozen GRPO fixtures."""
import json

import modal

from RL.preference_sql.judge import ValidationJudge,app as judge_app
from .balanced_validation import app as evaluate_app,evaluate

app=modal.App('sqlgen-balanced-validation-after-dpo')
app.include(judge_app)
app.include(evaluate_app)


@app.local_entrypoint()
def main():
    judge=ValidationJudge()
    identity=judge.ready.remote()
    calls=[evaluate.spawn(judge.score,identity,lane) for lane in (0,1)]
    print('BALANCED_CALLS',json.dumps([call.object_id for call in calls]),flush=True)
    print('BALANCED_DONE',json.dumps([call.get() for call in calls]),flush=True)
