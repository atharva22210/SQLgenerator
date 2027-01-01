"""Train matched RPO and supervised controls from the same mined SQL pool."""
from collections import Counter,defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from random import Random

import modal

from RL.baseline_goldilocks.common import digest,volume,write_json
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.settings import INITIAL
from RL.preference_sql.worker import load_initializer
from .settings import ANCHOR_OUT,CONFIG,LEARN_OUT,OUT,SEED,TRAIN_LOCAL,TRAIN_PAYLOAD

app=modal.App('sqlgen-mined-preference-learn')
ARMS=('preference','chosen_only')


def check_mined(pool):
    """Require exact scored provenance for both real negatives and replay positives."""
    raw=(OUT/'candidates.json').read_bytes()
    if sha256(raw).hexdigest()!=pool['audit']['candidate_sha256']:
        raise ValueError('Selected pairs refer to another candidate set')
    candidates={row['example_id']:row for row in json.loads(raw)['rows']}
    scored={}
    runs=[OUT]
    extension_ids=set()
    expected=pool['audit'].get('retention_extension_sha256')
    if expected:
        more=(ANCHOR_OUT/'candidates.json').read_bytes()
        if sha256(more).hexdigest()!=expected:
            raise ValueError('Retention extension checksum changed')
        extra={row['example_id']:row for row in json.loads(more)['rows']}
        extension_ids=set(extra)
        if set(candidates)&extension_ids:
            raise ValueError('Replay provenance was duplicated')
        candidates.update(extra)
        runs.append(ANCHOR_OUT)
    for path in runs:
        for file in (path/'mining').glob('*.json'):
            if file.name.startswith(('lane-','zero-')):
                for result in json.loads(file.read_text()):
                    key=(result['example'],result['budget'])
                    if key in scored:
                        raise ValueError('Mined group duplicated on Modal')
                    scored[key]=result['answers']
    for row in pool['rows']:
        source=candidates[row['example_id']]
        budget,draw=row['rank_source']
        if source['split']!='train' or budget!=row['budget'] or row['prompt_ids']!=source['prompt_variants'][budget]['prompt_ids']:
            raise ValueError('Training row crossed splits or prompt budgets')
        answer=scored[row['example_id'],budget][draw]
        if row['role']=='repair':
            if row['example_id'] in extension_ids:
                raise ValueError('Retention-only questions entered repair training')
            if not answer['both_wrong'] or row['rejected_ids']!=answer['ids'] or row['chosen_sql']!=source['reference_sql']:
                raise ValueError('Rejected answer lacks authentic two-fixture failure evidence')
            if row['chosen_ids'][:row['chosen_start']]!=row['rejected_ids'][:row['rejected_start']]:
                raise ValueError('Compared SQL branches have different reasoning prefixes')
        elif (row['role']!='retention' or answer['reward']!=1 or row['chosen_ids']!=answer['ids'] or
              sum(a['reward']==1 for a in scored[row['example_id'],budget])<6):
            raise ValueError('Retention row lacks stable verified provenance')
    for row in pool['development']:
        source=candidates[row['example']]
        if source['split']!='development' or row['ids']!=source['prompt_variants'][row['budget']]['prompt_ids']:
            raise ValueError('Development row changed from the independently reserved domain')


def batches(rows):
    """Interleave both styles and preserve the selected replay ratio in each pass."""
    groups=defaultdict(list)
    for row in rows:
        groups[row['style'],row['role']].append(row)
    if len(groups)!=4:
        raise ValueError('Missing a repair or retention stratum')
    rng=Random(SEED)
    for rows_ in groups.values():
        rng.shuffle(rows_)
    styles=[]
    for style in sorted({key[0] for key in groups}):
        repair=groups[style,'repair']; keep=groups[style,'retention']
        buckets=[]
        # Place replay rows evenly rather than making a block of easy examples.
        for i,row in enumerate(repair):
            buckets.append((i/len(repair),row))
        for i,row in enumerate(keep):
            buckets.append(((i+.5)/len(keep),row))
        styles.append([row for _,row in sorted(buckets,key=lambda x:x[0])])
    if len(styles[0])!=len(styles[1]):
        raise ValueError('Expected equal unique counts by style')
    ordered=[r for pair in zip(*styles,strict=True) for r in pair]
    for start in range(0,len(ordered),CONFIG['batch']):
        batch=ordered[start:start+CONFIG['batch']]
        yield batch


@app.function(image=runtime.add_local_file(TRAIN_LOCAL,str(TRAIN_PAYLOAD)),gpu='A10',cpu=(2,4),memory=16384,
              timeout=1000,startup_timeout=420,volumes={'/vol':volume},retries=0,single_use_containers=True,scaledown_window=2)
def train_arm(arm):
    import torch
    from RL.preference_sql.loss import answer_scores,preference_loss

    if arm not in ARMS:
        raise ValueError('Unknown objective arm')
    volume.reload()
    raw=TRAIN_PAYLOAD.read_bytes()
    pool=json.loads(raw)
    if pool['audit']['issues']:
        raise ValueError(f"Repair and retention audit failed: {pool['audit']['issues']}")
    check_mined(pool)
    steps=list(batches(pool['rows']))
    if len(steps)>CONFIG['max_steps']:
        raise ValueError('Selected pool exceeds the authorized modest pilot')
    ident=dict(settings=CONFIG,dataset_sha256=sha256(raw).hexdigest(),initializer_sha256=digest(INITIAL),arm=arm)
    dest=LEARN_OUT/'arms'/arm
    final=dest/'training.json'
    if final.is_file():
        state=json.loads(final.read_text())
        if state['identity']!=ident:
            raise ValueError('Previous training used a different mined dataset')
        return state
    torch.manual_seed(SEED)
    model=load_initializer()
    ref={}
    if arm=='preference':
        repair=[r for r in pool['rows'] if r['role']=='repair']
        with torch.inference_mode():
            for i in range(0,len(repair),CONFIG['microbatch']):
                part=repair[i:i+CONFIG['microbatch']]
                sums,_=answer_scores(model,part)
                ref.update((r['example_id'],v) for r,v in zip(part,sums.T.cpu().tolist(),strict=True))
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=0.)
    history=[]
    dest.mkdir(parents=True,exist_ok=True)
    milestones=(4,len(steps)) if len(steps)>4 else (len(steps),)
    for i,batch in enumerate(steps,1):
        optimizer.zero_grad(set_to_none=True)
        meter=defaultdict(float)
        for role in ('repair','retention'):
            rows=[r for r in batch if r['role']==role]
            for start in range(0,len(rows),CONFIG['microbatch']):
                part=rows[start:start+CONFIG['microbatch']]
                compared=arm=='preference' and role=='repair'
                sides=('chosen','rejected') if compared else ('chosen',)
                sums,lengths=answer_scores(model,part,sides=sides)
                nll=-sums[0]/lengths[0]
                if compared:
                    base=torch.tensor([ref[r['example_id']] for r in part],device=sums.device).T
                    total,dpo,_,margin=preference_loss(*sums,*base,lengths[0],CONFIG['beta'],CONFIG['chosen_weight'])
                    meter['dpo']+=float(dpo.detach().sum())/len(batch)
                    meter['margin']+=float(margin.detach().sum())/len(batch)
                else:
                    # The control and retention both use the identical chosen
                    # term. This isolates the extra pairwise gradient.
                    total=CONFIG['chosen_weight']*nll
                if not torch.isfinite(total).all():
                    raise ValueError('Invalid preference gradient')
                (total.sum()/len(batch)).backward()
                meter[role+'_nll']+=float(nll.detach().sum())/len(rows)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=i,norm=float(norm),**meter))
        if i in milestones:
            path=dest/f'step-{i:02}.pt'
            temp=path.with_suffix('.tmp')
            torch.save(dict(update=i,model=model.state_dict(),model_config=asdict(model.config),optimizer=optimizer.state_dict(),identity=ident),temp)
            temp.replace(path)
            write_json(dest/'history.json',history)
            volume.commit()
        print('MINED_TRAIN_UPDATE',arm,i,len(steps),flush=True)
    result=dict(identity=ident,steps=len(steps),milestones=[str(dest/f'step-{i:02}.pt') for i in milestones],history=history)
    write_json(final,result)
    volume.commit()
    return result
