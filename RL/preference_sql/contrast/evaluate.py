"""Score development families and the fixed Gretel/Shop validation panel."""
import json
from pathlib import Path
from random import Random
import time

import modal

from RL.balanced_opd.evaluation import sample_panel
from RL.baseline_goldilocks.common import volume, write_json
from RL.hyperparameter_search.gpu import evaluate as greedy_evaluate
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.mined.evaluate import load_sampler
from RL.preference_sql.settings import BASELINE
from .settings import OUT, SAMPLES

app=modal.App('sqlgen-contrast-rpo-evaluate')


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=1750,
              startup_timeout=420,volumes={'/vol':volume},retries=0,single_use_containers=True)
def evaluate(score, training, lane=0, lanes=2):
    """Shard inference by position while preserving identities and original seeds."""
    volume.reload()
    arm=training['identity']['arm']
    checkpoint=Path(training['checkpoints'][-1])
    dest=OUT/'arms'/arm/'validation'/f'lane-{lane:02}'
    return evaluate_checkpoint(score, training, checkpoint, OUT/'selection.json', dest, lane, lanes)


def evaluate_checkpoint(score, training, checkpoint, selection, dest, lane, lanes):
    """Score a requested milestone with the original panel, seeds and verifier."""
    arm=training['identity']['arm']
    llm,_=load_sampler(checkpoint,training['identity'])
    original=json.loads((BASELINE/'manifest.json').read_text())['panel']
    shop={r['example'] for r in original if r['source']=='shop_sql'}
    gretel=sorted({r['example'] for r in original if r['source']=='unused_filtered_gretel'})
    chosen=shop | set(Random(42).sample(gretel,len(shop)))
    held=[row for row in original if row['example'] in chosen]
    if len(held)!=664 or len(shop)!=83:
        raise ValueError('Unexpected real validation panel')
    development=json.loads(selection.read_text())['development']
    started=time.monotonic()

    def check():
        if time.monotonic()-started>1550:
            raise TimeoutError('Validation reached the worker cap')

    for label, panel in (('development',development[lane::lanes]),('heldout',held[lane::lanes])):
        records=[]
        for offset in range(0,len(panel),32):
            records.extend(sample_panel(llm,score,panel[offset:offset+32],SAMPLES,
                                       dest/f'{label}-{offset:04}.json',check))
            print('CONTRAST_EVAL',arm,lane,label,len(records),len(panel),flush=True)
        write_json(dest/f'{label}.json',records)
        volume.commit()
    greedy=[]
    held=held[lane::lanes]
    for offset in range(0,len(held),64):
        check()
        greedy.extend(greedy_evaluate(llm,held[offset:offset+64],score,detailed=True))
    write_json(dest/'greedy.json',greedy)
    result=dict(arm=arm,lane=lane,lanes=lanes,heldout=len(held),development=len(development[lane::lanes]))
    write_json(dest/'finished.json',result)
    volume.commit()
    return result
