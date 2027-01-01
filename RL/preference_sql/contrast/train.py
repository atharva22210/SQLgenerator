"""Matched RPO and chosen-answer control with forward KL on replay only."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from random import Random
import time

import modal

from RL.baseline_goldilocks.common import digest, volume, write_json
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.settings import INITIAL
from RL.preference_sql.worker import load_initializer
from .settings import CONFIG, OUT, SEED

app=modal.App('sqlgen-contrast-rpo-train')


def replay_kl(model, reference, rows):
    """Return one KL value per replay prompt, averaged over response contexts.

    Both policies read the same archived correct trajectory. The target is the
    reference distribution at each response position, including reasoning, and
    not the sampled token ID. Right padding is excluded from every KL term.
    """
    import torch
    from torch.nn import functional as F

    lengths=[len(r['context_ids']) for r in rows]
    offsets=[len(r['prompt_ids']) for r in rows]
    width=max(p+n for p,n in zip(offsets,lengths,strict=True))
    device=next(model.parameters()).device
    tokens=torch.tensor([r['prompt_ids']+r['context_ids']+[0]*(width-p-n)
                         for r,p,n in zip(rows,offsets,lengths,strict=True)],device=device)
    if not all(offsets) or not all(lengths):
        raise ValueError('Replay requires both context and response positions')
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        def positions(network):
            hidden=network.forward_hidden(tokens)
            return torch.cat([hidden[i,p-1:p-1+n] for i,(p,n) in enumerate(zip(offsets,lengths,strict=True))])
        with torch.no_grad():
            old=positions(reference)
        current=positions(model)
        values=[]
        for left,right in zip(current.split(192),old.split(192),strict=True):
            with torch.no_grad():
                reference_log=reference._vocabulary_logits(right).float().log_softmax(-1)
            current_log=model._vocabulary_logits(left).float().log_softmax(-1)
            values.append(F.kl_div(current_log,reference_log,reduction='none',log_target=True).sum(-1))
    return torch.stack([v.mean() for v in torch.cat(values).split(lengths)])


def batches(rows):
    """Spread source, budget, and replay roles over the matched training pass."""
    strata=defaultdict(list)
    for row in rows:
        strata[row['style'],row['budget'],row['bucket']].append(row)
    rng=Random(SEED)
    ordered=[]
    for group in strata.values():
        rng.shuffle(group)
        ordered.extend(((i+rng.random())/len(group),row) for i,row in enumerate(group))
    ordered=[r for _,r in sorted(ordered,key=lambda x:x[0])]
    return [ordered[i:i+CONFIG['batch']] for i in range(0,len(ordered),CONFIG['batch'])]


def check_provenance(pool):
    """Verify exact selected branch tokens against the locked native mining results."""
    raw=(OUT/'candidates.json').read_bytes()
    audit=pool['audit']
    if not audit['launchable'] or sha256(raw).hexdigest()!=audit['candidate_sha256']:
        raise ValueError('The training sets did not clear the four-budget data gate')
    candidates={r['example_id']:r for r in json.loads(raw)['rows']}
    active={r['example_id'] for r in pool['rows']}
    if len(active)!=len(pool['rows']):
        raise ValueError('A selected question appears more than once')
    scored={}
    for f in sorted((OUT/'mined').glob('lane-*/part-*.json')):
        for row in json.loads(f.read_text()):
            if row['example'] in active:
                scored[row['example']]=row
    for f in [p for phase in ('conditioned','refined') for p in sorted((OUT/phase).glob('lane-*/part-*.json'))]:
        for group in json.loads(f.read_text()):
            if group['example'] in active:
                base=scored[group['example']]
                if base['budget']!=group['budget']:
                    raise ValueError('Conditional negative changed its budget')
                base['answers'].extend(group['answers'])
    for row in pool['rows']:
        eid=row['example_id']
        case=candidates[eid]
        group=scored[eid]
        answer=group['answers'][row['rank_source']]
        budget=row['budget']
        if (case['split']!='train' or budget!=group['budget'] or row['bucket']!=case['bucket']
                or row['prompt_ids']!=case['prompt_variants'][budget]['prompt_ids']):
            raise ValueError('A selected example crossed a split or changed its prompt')
        if row['bucket']=='replay':
            if row['context_ids']!=answer['ids'] or answer['reward']!=1:
                raise ValueError('Replay requires an authentic verified step-8 context')
        elif (row['rejected_ids']!=answer['ids'] or answer['reward']!=0
              or row['chosen_sql']!=case['reference_sql']
              or row['chosen_ids'][:row['chosen_start']]!=row['rejected_ids'][:row['rejected_start']]):
            raise ValueError('Preference pair lost its verified origin or shared prefix')


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=950,
              startup_timeout=420,volumes={'/vol':volume},retries=0,single_use_containers=True)
def train(arm, selection_sha):
    """Compare the same verified data, with and without an added preference term."""
    if arm not in ('rpo','chosen_control'):
        raise ValueError('Unexpected matched arm')
    volume.reload()
    raw=(OUT/'selection.json').read_bytes()
    if sha256(raw).hexdigest()!=selection_sha:
        raise ValueError('Training and preflight selected different rows')
    pool=json.loads(raw)
    check_provenance(pool)
    return train_policy(arm, selection_sha, pool['rows'], OUT)


def train_policy(arm, selection_sha, rows, output, *, checkpoint_steps=(4,),
                 max_steps=20, timeout_seconds=800):
    """Run the shared one-pass optimizer on an already verified selection."""
    import torch
    from RL.preference_sql.loss import answer_scores, answer_token_scores, decision_scores
    from RL.preference_sql.loss import preference_term

    start=time.monotonic()
    torch.manual_seed(SEED)
    initial_hash=digest(INITIAL)
    if initial_hash!='5ae4226996c37ba39b59f2ef1b9889b8eee719aa7e9901f6bfe5379d4edf550b':
        raise ValueError('Expected original distillation step 8')
    identity=dict(arm=arm,selection_sha256=selection_sha,initializer_sha256=initial_hash,config=CONFIG)
    dest=output/'arms'/arm
    finished=dest/'training.json'
    if finished.exists():
        result=json.loads(finished.read_text())
        if result['identity']!=identity:
            raise ValueError('A different experiment previously used this arm')
        return result
    model=load_initializer()
    reference=load_initializer().requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=0.)
    plan=batches(rows)
    if not 1<=len(plan)<=max_steps:
        raise ValueError('Pilot size is outside the one-pass experiment')
    history=[]
    saved=[]
    for step,batch in enumerate(plan,1):
        if time.monotonic()-start>timeout_seconds:
            raise TimeoutError('Preference arm reached its bounded window')
        optimizer.zero_grad(set_to_none=True)
        stats=Counter()
        for bucket in ('paired','replay'):
            current_batch=[r for r in batch if (r['bucket']=='replay')==(bucket=='replay')]
            for offset in range(0,len(current_batch),CONFIG['microbatch']):
                chunk=current_batch[offset:offset+CONFIG['microbatch']]
                if bucket=='replay':
                    kl=replay_kl(model,reference,chunk)
                    loss=CONFIG['retention_kl']*kl
                    stats['replay_kl']+=float(kl.detach().sum())/len(current_batch)
                else:
                    if arm=='local_dpo':
                        tokens=answer_token_scores(model,chunk)
                        nll=-torch.stack([branch.mean() for branch in tokens[:len(chunk)]])
                        current=decision_scores(tokens,chunk)
                        with torch.no_grad():
                            frozen=decision_scores(answer_token_scores(reference,chunk),chunk)
                    else:
                        sides=('chosen',) if arm=='chosen_control' else ('chosen','rejected')
                        values,lengths=answer_scores(model,chunk,sides=sides)
                        nll=-values[0]/lengths[0]
                        current=values
                        if arm!='chosen_control':
                            with torch.no_grad():
                                frozen,_=answer_scores(reference,chunk)
                    stats['chosen_nll']+=float(nll.detach().sum())/len(current_batch)
                    loss=CONFIG['chosen_weight']*nll
                    if arm!='chosen_control':
                        pair,margin=preference_term(*current,*frozen,CONFIG['beta'])
                        loss=loss+pair
                        stats['preference']+=float(pair.detach().sum())/len(current_batch)
                        stats['margin']+=float(margin.detach().sum())/len(current_batch)
                if not bool(torch.isfinite(loss).all()):
                    raise ValueError('Nonfinite contrast loss')
                (loss.sum()/len(batch)).backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step,unclipped_norm=float(norm),**stats))
        if step in checkpoint_steps or step==len(plan):
            dest.mkdir(parents=True,exist_ok=True)
            path=dest/f'step-{step:02}.pt'
            part=path.with_suffix('.tmp')
            torch.save(dict(update=step,model=model.state_dict(),optimizer=optimizer.state_dict(),
                            identity=identity,history=history),part)
            part.replace(path)
            saved.append(str(path))
            write_json(dest/'history.json',history)
            volume.commit()
        print('CONTRAST_UPDATE',arm,step,len(plan),flush=True)
    result=dict(identity=identity,steps=len(plan),checkpoints=saved,history=history,
                peak_allocated_bytes=torch.cuda.max_memory_allocated())
    write_json(finished,result)
    volume.commit()
    return result
