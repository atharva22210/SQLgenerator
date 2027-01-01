"""Check repair and retention on hidden domains before touching the full holdout."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import time

import modal

from RL.baseline_goldilocks.common import volume,write_json
from RL.baseline_goldilocks.metrics import pass_at_k
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import initialize,refresh,runtime
from RL.preference_sql.settings import BASELINE,INITIAL
from RL.preference_sql.validation import read_baseline,summarize
from .mining import sample
from .settings import LEARN_OUT,SAMPLES,TRAIN_LOCAL,TRAIN_PAYLOAD

app=modal.App('sqlgen-mined-preference-eval')


def groups(baseline,current,panel):
    """Reduce only fully scored paired groups, keeping each source and role visible."""
    output={}
    for role in ('repair','retention'):
        for source in ('all','gretel_style','shop_style'):
            left=[]; right=[]; planned=0
            for a,b,prompt in zip(baseline,current,panel,strict=True):
                if any(r['example']!=prompt['example'] or r['budget']!=prompt['budget'] for r in (a,b)):
                    raise ValueError('Development prompt order changed')
                if prompt['role']!=role or source not in ('all',prompt['source']):
                    continue
                planned+=1
                rewards=[[x['reward'] for x in row['answers']] for row in (a,b)]
                if all(None not in r and len(r)==SAMPLES for r in rewards):
                    left.append(sum(rewards[0]));right.append(sum(rewards[1]))
            side=lambda seq:{str(k):mean(pass_at_k(n,SAMPLES,k) for n in seq) for k in (1,4,8)} if seq else {}
            x=side(left);y=side(right)
            output[role+'/'+source]=dict(scored=len(left),planned=planned,before=x,after=y,
                                         delta={k:y[k]-x[k] for k in x})
    return output


def gate(parts):
    """Require repair improvement with a bounded retention change in both styles."""
    reasons=[]
    for key,row in parts.items():
        if row['scored']<8 or row['scored']<.9*row['planned']:
            reasons.append(f'{key} incomplete development scores')
            continue
        delta=row['delta']
        if key=='repair/all' and delta['1']<.01:
            reasons.append(f'{key} pass@1 gain below one point')
        if key.startswith('repair/') and key!='repair/all' and delta['1']<0:
            reasons.append(f'{key} pass@1 regressed')
        if key.startswith('retention/'):
            tolerance=.03 if key=='retention/all' else .05
            if min(delta['1'],delta['8']) < -tolerance:
                reasons.append(f'{key} beyond the retention margin')
    return reasons


def load_sampler(checkpoint,identity=None):
    import torch
    llm,model=initialize()
    state=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    if identity is not None and state['identity']!=identity:
        raise ValueError('Checkpoint was trained on a different dataset')
    model.load_state_dict(state['model'])
    if refresh(llm,model)!=123:
        raise ValueError('Model refresh is incomplete')
    return llm,model


@app.function(image=runtime.add_local_file(TRAIN_LOCAL,str(TRAIN_PAYLOAD)),gpu='A10',cpu=(2,4),memory=16384,
              timeout=1600,startup_timeout=420,volumes={'/vol':volume},retries=1,single_use_containers=True,scaledown_window=2)
def evaluate_dev(score):
    import torch
    volume.reload()
    raw=TRAIN_PAYLOAD.read_bytes()
    pool=json.loads(raw)
    digest=sha256(raw).hexdigest()
    panel=pool['development']
    marker=LEARN_OUT/'selected-training-pool.json'
    if marker.exists() and marker.read_bytes()!=raw:
        raise ValueError('Development checkpoint labels changed')
    if not marker.exists():
        marker.write_bytes(raw)
        volume.commit()
    llm,model=load_sampler(INITIAL)
    deadline=time.monotonic()+24*60
    def check():
        if time.monotonic()>deadline:
            raise TimeoutError('Development sampling reached the time cap')
    def read(label):
        rows=[]
        for i in range(0,len(panel),32):
            rows.extend(sample(llm,score,panel[i:i+32],LEARN_OUT/'dev'/label/f'part-{i:04}.json',check))
        return rows
    baseline=read('step8')
    scores=[]
    survivors=[]
    for arm in ('preference','chosen_only'):
        meta=json.loads((LEARN_OUT/'arms'/arm/'training.json').read_text())
        if meta['identity']['dataset_sha256']!=digest:
            raise ValueError('Checkpoint and development manifest differ')
        for file in meta['milestones']:
            state=torch.load(file,map_location='cpu',weights_only=True,mmap=True)
            if state['identity']!=meta['identity']:
                raise ValueError('Development evaluation would load a different arm')
            model.load_state_dict(state['model'])
            del state
            if refresh(llm,model)!=123:
                raise ValueError('Incomplete model refresh')
            label=arm+'-'+Path(file).stem
            parts=groups(baseline,read(label),panel)
            reasons=gate(parts)
            row=dict(arm=arm,checkpoint=file,metrics=parts,gate_failures=reasons)
            scores.append(row)
            if arm=='preference' and not reasons:
                survivors.append(row)
            print('MINED_DEV_SCORE',json.dumps(row),flush=True)
    winning=max(survivors,key=lambda row:row['metrics']['repair/all']['delta']['1']) if survivors else None
    result=dict(paired_dev=len(panel),all_candidates=scores,promoted=winning)
    write_json(LEARN_OUT/'development-metrics.json',result)
    volume.commit()
    return result


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=1800,
              startup_timeout=420,volumes={'/vol':volume},retries=1,single_use_containers=True,scaledown_window=2)
def evaluate_frozen(score,identity):
    volume.reload()
    approved=json.loads((LEARN_OUT/'development-metrics.json').read_text())['promoted']
    if approved is None:
        raise ValueError('Preference checkpoint did not clear development')
    raw=(BASELINE/'manifest.json').read_bytes()
    if sha256(raw).hexdigest()!=identity:
        raise ValueError('Frozen validation digest changed')
    panel=json.loads(raw)['panel']
    llm,_=load_sampler(approved['checkpoint'])
    deadline=time.monotonic()+26*60
    def check():
        if time.monotonic()>deadline:
            raise TimeoutError('Frozen holdout evaluation reached time cap')
    rows=[]
    for i in range(0,len(panel),32):
        rows.extend(sample(llm,score,panel[i:i+32],LEARN_OUT/'holdout'/f'part-{i:04}.json',check))
        print('MINED_HOLDOUT_PROGRESS',len(rows),len(panel),flush=True)
    result=summarize(panel,dict(sft1=read_baseline('sft1',panel),pilot_08=read_baseline('pilot_08',panel),preference=rows))
    result.update(checkpoint=approved['checkpoint'],validation_sha256=identity)
    write_json(LEARN_OUT/'validation-metrics.json',result)
    volume.commit()
    return result
