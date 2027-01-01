"""Profile unrestricted native mining and run the bounded candidate release."""

import json
import modal

from .mine import app as mining_app,mine
from .mining_judge import app as judge_app,MiningJudge

app=modal.App('sqlgen-gawpo-mining')
app.include(mining_app)
app.include(judge_app)


@app.local_entrypoint()
def main(stage: str='smoke',lanes: int=4,limit_per_lane: int=0):
    """Keep the smoke output separate from the full and refreshed datasets."""
    if stage not in ('smoke','initial') or not 1<=lanes<=4:
        raise ValueError('Expected smoke or initial with one to four lanes')
    limit=48 if stage=='smoke' else limit_per_lane
    judges=[MiningJudge(lane=i,lanes=lanes,limit=limit) for i in range(lanes)]
    setup=[j.ready.spawn() for j in judges]
    jobs=[mine.spawn(j.grade,s.get(),stage,i,lanes,limit,4)
          for i,(j,s) in enumerate(zip(judges,setup,strict=True))]
    print('GAW_MINING_CALLS',[x.object_id for x in jobs],flush=True)
    result=[x.get() for x in jobs]
    print('GAW_MINING_DONE',json.dumps(result),flush=True)
