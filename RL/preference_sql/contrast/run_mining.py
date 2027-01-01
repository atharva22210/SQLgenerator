"""Preflight native references and launch bounded mining lanes."""
import json
import modal

from .judge import Judge, app as judge_app
from .mine import mine, app as mining_app

app=modal.App('sqlgen-contrast-rpo-preparation')
app.include(judge_app)
app.include(mining_app)


@app.local_entrypoint()
def main(lanes: int = 4):
    """Use the shared MySQL judge and four inference workers to mine candidates."""
    if not 1<=lanes<=4:
        raise ValueError('Use at most four mining workers')
    judge=Judge()
    ready=judge.ready.spawn().get(timeout=800)
    jobs=[mine.spawn(judge.score,ready,i,lanes) for i in range(lanes)]
    print('CONTRAST_MINING_CALLS',json.dumps([x.object_id for x in jobs]),flush=True)
    print('CONTRAST_MINING_DONE',json.dumps([x.get() for x in jobs]),flush=True)
