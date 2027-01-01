"""Use step-8's own compatible thinking to mine additional authentic negatives."""
import json
from pathlib import Path

import modal

from .conditioned import resample, app as sampler_app
from .settings import CONDITIONED_LOCAL
from .judge import Judge, app as judge_app

app=modal.App('sqlgen-contrast-rpo-conditioned')
app.include(judge_app)
app.include(sampler_app)


@app.local_entrypoint()
def main(stage: str = 'conditioned', lanes: int = 4):
    if stage not in ('conditioned','refined') or not 1<=lanes<=4:
        raise ValueError('Invalid supplemental mining stage')
    deck=json.loads(Path(CONDITIONED_LOCAL).read_text())['panel']
    scope=sorted({r['example'] for r in deck})
    judge=Judge(mining_only=True,scope_json=json.dumps(scope))
    receipt=judge.ready.spawn().get(timeout=800)
    calls=[resample.spawn(judge.score,receipt,i,lanes,stage) for i in range(lanes)]
    print('CONTRAST_CONDITIONED_CALLS',json.dumps([call.object_id for call in calls]),flush=True)
    print('CONTRAST_CONDITIONED_DONE',json.dumps([call.get() for call in calls]),flush=True)
