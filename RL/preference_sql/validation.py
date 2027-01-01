"""Measure the final checkpoint on the previously sampled frozen holdout."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
import time

import modal

from RL.baseline_goldilocks.common import digest,volume,write_json
from RL.baseline_goldilocks.metrics import pass_at_k
from RL.balanced_opd.evaluation import sample_panel
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import initialize,refresh,runtime
from .settings import BASELINE,OUT

app=modal.App('sqlgen-preference-validation')
MODELS=('sft1','pilot_08','preference')
SHARD=128
SAMPLES=8


def key(row):
    return row['example'],row['budget'],row['source']


def measure(rows):
    """Score only rows which have all eight execution verdicts."""
    correct=[sum(a['reward'] for a in row['answers']) for row in rows]
    all_answers=[a for row in rows for a in row['answers']]
    return dict(groups=len(rows),passes={str(k):mean(pass_at_k(c,SAMPLES,k) for c in correct) for k in (1,4,8)},
                mixed=sum(0<c<SAMPLES for c in correct),all_correct=sum(c==SAMPLES for c in correct),
                all_incorrect=sum(c==0 for c in correct),parseability=mean(a['parseable'] for a in all_answers),
                truncation=mean(a['truncated'] for a in all_answers))


def confidence(part,before,after):
    """Resample questions within each source, retaining all their budgets."""
    groups=defaultdict(lambda:defaultdict(list))
    for i,pair in enumerate(part):
        groups[pair[2]][pair[0]].append(i)
    blocks=[]
    for source in sorted(groups):
        rows=[]
        for indices in groups[source].values():
            increments=[]
            for k in (1,8):
                increments.append(sum(pass_at_k(after[i],8,k)-pass_at_k(before[i],8,k) for i in indices))
            rows.append((len(indices),*increments))
        blocks.append(rows)
    rng=Random(74323)
    draws=[[],[]]
    for _ in range(2000):
        count=0
        gains=[0.,0.]
        for source in blocks:
            for n,a,b in rng.choices(source,k=len(source)):
                count+=n
                gains[0]+=a
                gains[1]+=b
        for values,value in zip(draws,gains,strict=True):
            values.append(value/count)
    return {str(k):[sorted(values)[49],sorted(values)[1949]] for k,values in zip((1,8),draws,strict=True)}


def summarize(panel, arrays):
    """Use the same known, fully judged groups under all three checkpoints."""
    expected=list(map(key,panel))
    for model,answers in arrays.items():
        if list(map(key,answers))!=expected or any(len(r['answers'])!=SAMPLES for r in answers):
            raise ValueError(f'Wrong evaluation rows for {model}')
    complete=[i for i in range(len(panel)) if all(all(a['reward'] in (0,1) for a in arrays[m][i]['answers']) for m in MODELS)]
    def select(condition):
        chosen=[i for i in complete if condition(panel[i])]
        metrics={m:measure([arrays[m][i] for i in chosen]) for m in MODELS}
        a,b=([sum(x['reward'] for x in arrays[m][i]['answers']) for i in chosen] for m in ('pilot_08','preference'))
        metrics['change_from_step8']=dict(pass_at_k={k:metrics['preference']['passes'][k]-metrics['pilot_08']['passes'][k] for k in ('1','4','8')},
                                         recovered=sum(x==0<y for x,y in zip(a,b,strict=True)),
                                         lost=sum(y==0<x for x,y in zip(a,b,strict=True)),
                                         question_bootstrap_95=confidence([expected[i] for i in chosen],a,b))
        return metrics
    result=dict(target_groups=len(panel),paired_groups=len(complete),samples=SAMPLES,temperature=1.0,
                overall=select(lambda _:True),
                by_source={s:select(lambda row:row['source']==s) for s in sorted({r['source'] for r in panel})},
                by_budget={b:select(lambda row:row['budget']==b) for b in ('zero','low','medium','high')})
    kept=set(complete)
    result['unpaired_groups']=[dict(example=row['example'],budget=row['budget'],source=row['source'],
                            blocked=[m for m in MODELS if any(a['reward'] is None for a in arrays[m][i]['answers'])])
                            for i,row in enumerate(panel) if i not in kept]
    return result


def read_baseline(label,panel):
    rows=[]
    root=BASELINE/label
    finished=json.loads((root/'finished.json').read_text())
    if finished['prompt_sha256']!=sha256((BASELINE/'manifest.json').read_bytes()).hexdigest():
        raise ValueError('Prior baseline measured a different holdout')
    for i in range(0,len(panel),SHARD):
        rows.extend(json.loads((root/f'part-{i:04}.json').read_text()))
    indexed={(r['example'],r['budget']):r for r in rows}
    for audit in json.loads((BASELINE/'regrades.json').read_text()):
        if audit['model']==label and audit['reward'] is not None:
            verdict=indexed[audit['example'],audit['budget']]['answers'][audit['rollout']]
            if verdict['reward'] is not None or verdict['reason']!=audit['before']:
                raise ValueError('Saved baseline regrade no longer matches')
            verdict['reward']=audit['reward']
            verdict['reason']=audit['after']
    return rows


@app.function(image=runtime,gpu='A10',volumes={'/vol':volume},cpu=(2,4),memory=16384,
              timeout=1800,startup_timeout=420,retries=1,single_use_containers=True,scaledown_window=2)
def evaluate(score,identity):
    import torch

    volume.reload()
    run=json.loads((OUT/'training.json').read_text())
    raw=(BASELINE/'manifest.json').read_bytes()
    if sha256(raw).hexdigest()!=identity or run['settings']['validation_sha256']!=identity:
        raise ValueError('Validation, training, and baseline manifest disagree')
    result_path=OUT/'validation-metrics.json'
    if result_path.exists():
        result=json.loads(result_path.read_text())
        if result['checkpoint_sha256']!=run['checkpoint_sha256']:
            raise ValueError('Existing validation disagrees with the final trained checkpoint')
        return result
    spec=json.loads(raw)
    panel=spec['panel']
    if len(panel)!=1000 or spec['samples']!=8 or spec['temperature']!=1.:
        raise ValueError('Unexpected validation controls')
    checkpoint=Path(run['checkpoint'])
    if digest(checkpoint)!=run['checkpoint_sha256']:
        raise ValueError('Final checkpoint digest changed')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    if state['update']!=run['settings']['updates'] or state['manifest']!=run['settings']:
        raise ValueError('Validation requires the fully trained checkpoint')
    llm,model=initialize()
    model.load_state_dict(state['model'])
    del state
    if refresh(llm,model)!=123:
        raise ValueError('Incomplete SQL preference sampler refresh')
    deadline=time.monotonic()+26*60
    def check():
        if time.monotonic()>deadline:
            raise TimeoutError('Full preference validation reached its limit')
    rows=[]
    for i in range(0,len(panel),SHARD):
        check()
        rows.extend(sample_panel(llm,score,panel[i:i+SHARD],SAMPLES,OUT/'validation'/f'part-{i:04}.json',check))
        print('PREFERENCE_VALIDATION',len(rows),'of',len(panel),flush=True)
    arrays={m:read_baseline(m,panel) for m in MODELS[:-1]}
    arrays['preference']=rows
    result=summarize(panel,arrays)
    result.update(checkpoint=run['checkpoint'],checkpoint_sha256=run['checkpoint_sha256'],validation_sha256=identity)
    write_json(result_path,result)
    volume.commit()
    print('PREFERENCE_RESULT_SAVED',result['paired_groups'],flush=True)
    return result
