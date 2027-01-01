"""Evaluate both saved checkpoints with the scoped Shop SQL verifier."""
import json

import modal

from RL.preference_sql.judge import ValidationJudge,app as judge_app
from .shop_recovery import MODELS,app as sampler_app,evaluate

app=modal.App('sqlgen-shop-heldout-recovery')
app.include(judge_app)
app.include(sampler_app)


@app.local_entrypoint()
def main():
    judge=ValidationJudge(scope='shop_sql')
    identity=judge.ready.remote()
    calls={m:evaluate.spawn(judge.score,identity,m) for m in MODELS}
    print('SHOP_RECOVERY_CALLS',json.dumps({m:c.object_id for m,c in calls.items()}),flush=True)
    results={m:c.get() for m,c in calls.items()}
    print('SHOP_RECOVERY_DONE',json.dumps(results),flush=True)
