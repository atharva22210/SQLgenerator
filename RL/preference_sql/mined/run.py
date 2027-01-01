"""Launch the verified mining phase. Training starts after the pool is audited."""
import json
import modal

from .mining import app as mining_app,mine
from .verify import app as judge_app,Judge

app=modal.App('sqlgen-mined-sql-preference')
app.include(mining_app)
app.include(judge_app)


@app.local_entrypoint()
def mining(anchors: bool=False):
    judge=Judge(mode='anchors' if anchors else 'main')
    receipt=judge.ready.remote()
    lanes=2
    calls=[mine.spawn(judge.score,receipt['dataset_sha256'],i,lanes,anchors) for i in range(lanes)]
    print('MINED_CALLS',json.dumps([c.object_id for c in calls]),flush=True)
    print('MINED_COMPLETE',json.dumps([c.get() for c in calls]),flush=True)
