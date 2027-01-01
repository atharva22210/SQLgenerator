"""Paired end-to-end validation with a frozen early sentinel and full panel."""

from hashlib import sha256
import json
from pathlib import Path
from random import Random

import modal

from RL.balanced_opd.evaluation import sample_panel
from RL.baseline_goldilocks.common import digest,volume,write_json
from RL.hyperparameter_search.gpu import evaluate as greedy_evaluate
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.mined.evaluate import load_sampler
from RL.preference_sql.settings import BASELINE,INITIAL
from .settings import INI_SHA,OUTPUT

app=modal.App('sqlgen-gawpo-validation')


def frozen_panel(manifest,full):
    """Keep original prompts and seeds; sentinel selection is source-stratified."""
    original=json.loads(manifest)['panel']
    shop=sorted({r['example'] for r in original if r['source']=='shop_sql'})
    gretel=sorted({r['example'] for r in original if r['source']=='unused_filtered_gretel'})
    if len(shop)!=83:raise ValueError('Expected the frozen Shop SQL set')
    gretel=sorted(Random(42).sample(gretel,len(shop)))
    chosen=set(shop+gretel) if full else set(Random(530).sample(shop,16)+Random(535).sample(gretel,16))
    return [r for r in original if r['example'] in chosen]


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=1800,
              startup_timeout=420,volumes={'/vol':volume},retries=0,max_containers=4,
              single_use_containers=True)
def run(score,fixture_identity,checkpoint,label,identity=None,full=False,lane=0,lanes=2):
    """Decode eight unrestricted responses and one greedy on a paired shard."""
    import time

    volume.reload()
    raw=(BASELINE/'manifest.json').read_bytes()
    if sha256(raw).hexdigest()!=fixture_identity or digest(INITIAL)!=INI_SHA:
        raise ValueError('Original holdout or reference model changed')
    path=Path(checkpoint) if checkpoint else INITIAL
    population=frozen_panel(raw,full)
    panel=population[lane::lanes]
    dest=OUTPUT/'validation'/('full' if full else 'sentinel')/label/f'lane-{lane:02}'
    proof=dict(checkpoint=digest(path),lane=lane,lanes=lanes,validation_sha=fixture_identity,full=full)
    final=dest/'finished.json'
    if final.exists():
        recorded=json.loads(final.read_text())
        if recorded['identity']!=proof:raise ValueError('Validation cache received a different model')
        return recorded
    llm,_=load_sampler(path,identity)
    deadline=time.monotonic()+1650
    def check():
        if time.monotonic()>deadline:raise TimeoutError('Validation exceeded its bounded worker budget')
    scored=[]
    for off in range(0,len(panel),32):
        batch=panel[off:off+32]
        scored.extend(sample_panel(llm,score,batch,8,dest/f'part-{off:04}.json',check))
    greedy=[]
    for off in range(0,len(panel),48):
        check()
        greedy.extend(greedy_evaluate(llm,panel[off:off+48],score,detailed=True))
    write_json(dest/'sampled.json',scored)
    write_json(dest/'greedy.json',greedy)
    result=dict(identity=proof,label=label,rows=len(scored),scope='full' if full else 'sentinel')
    write_json(final,result)
    volume.commit()
    print('GAW_VALIDATION',label,lane,len(scored),flush=True)
    return result
