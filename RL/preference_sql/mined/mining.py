"""Sample real SQL errors from the frozen step-8 policy and keep each shard."""
from hashlib import sha256
import json
import time

import modal

from RL.baseline_goldilocks.common import volume,write_json
from RL.full_cycle.plan import CAPS
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import initialize,refresh,runtime
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.stream import generate
from RL.preference_sql.settings import INITIAL
from .settings import ANCHOR_OUT,OUT,SEED,SAMPLES

app=modal.App('sqlgen-mined-preference-sampler')


def sample(llm,score,panel,path,check):
    """Persist each micro-panel so preemptions preserve completed generator work."""
    check()
    if path.is_file():
        result=json.loads(path.read_text())
    else:
        groups=[dict(g) for g in panel]
        generate(llm,groups,0,score,limit=CAPS,samples=SAMPLES,split=panel[0]['split'])
        result=[]
        for row in groups:
            answers=[{k:a[k] for k in ('ids','reward','reason','parseable','reasoning_tokens','truncated','formatted','adherent','both_wrong','fixture_rewards') if k in a}
                     for a in row['answers']]
            result.append(dict(example=row['example'],budget=row['budget'],source=row['source'],answers=answers))
        write_json(path,result)
        volume.commit()
    if [(r['example'],r['budget']) for r in result]!=[(r['example'],r['budget']) for r in panel]:
        raise ValueError('Reused rollout shard has a different panel')
    return result


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=1800,
              startup_timeout=420,retries=1,volumes={'/vol':volume},single_use_containers=True,scaledown_window=2)
def mine(score,identity, lane, lanes, anchors=False):
    import torch
    volume.reload()
    destination=ANCHOR_OUT if anchors else OUT
    raw=(destination/'candidates.json').read_bytes()
    if sha256(raw).hexdigest()!=identity:
        raise ValueError('Sampler did not receive the audited dataset')
    payload=json.loads(raw)
    runtime_panel=payload['prompts'][lane::lanes]
    llm,model=initialize()
    initial=torch.load(INITIAL,weights_only=True,map_location='cpu',mmap=True)
    manifest=json.loads((INITIAL.parent/'manifest.json').read_text())
    if initial['update']!=8 or initial['settings']!=manifest:
        raise ValueError('Expected the selected original preference initializer')
    model.load_state_dict(initial['model']);del initial
    if refresh(llm,model)!=123:
        raise ValueError('Preference miner initialized with incorrect weights')
    deadline=time.monotonic()+26*60
    def check():
        if time.monotonic()>deadline:
            raise TimeoutError('Mining reached the bounded worker time')
    found=[]
    for offset in range(0,len(runtime_panel),32):
        chunk=runtime_panel[offset:offset+32]
        found.extend(sample(llm,score,chunk,destination/'mining'/f'lane-{lane:02}-{offset:04}.json',check))
        print('MINED_PROGRESS',lane,len(found),len(runtime_panel),flush=True)
    demos={r['example_id']:r for r in payload['rows']}
    # Give tasks from other budgets a zero-budget pass when they have a genuine
    # failure but limited usable compatible reasoning. Keep independent seeds.
    fallback=[]
    def needs_zero(r):
        if r['budget']=='zero':
            return False
        correct=sum(a['reward']==1 for a in r['answers'])
        return correct<6 and any(a['both_wrong'] for a in r['answers'])
    for row in found:
        if needs_zero(row):
            item=demos[row['example']]
            fallback.append(dict(example=row['example'],budget='zero',source=row['source'],split='train',
                ids=item['prompt_variants']['zero']['prompt_ids'],seed=SEED+20000+lane*1000+len(fallback)))
    zero=[]
    for offset in range(0,len(fallback),32):
        part=fallback[offset:offset+32]
        zero.extend(sample(llm,score,part,destination/'mining'/f'zero-{lane:02}-{offset:04}.json',check))
        print('MINED_ZERO_PROGRESS',lane,len(zero),len(fallback),flush=True)
    result=dict(lane=lane,primary=len(found),fallback=len(zero),sha256=identity)
    write_json(destination/'mining'/f'finished-{lane:02}.json',result)
    volume.commit()
    return result
