"""Train restartable GAW-PO blocks against the fixed distillation reference."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import modal

from RL.baseline_goldilocks.common import digest,volume,write_json
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.settings import INITIAL
from RL.preference_sql.worker import load_initializer
from .settings import CONFIG,INI_SHA,OUTPUT

app=modal.App('sqlgen-gawpo-train')


def rate(update,config=CONFIG):
    """Learning rate for a one-indexed global update; refreshes cannot reset it."""
    total=config['updates']
    if not 1<=update<=total:
        raise ValueError('Update outside the global schedule')
    warm=max(1,round(total*config['warmup_fraction']))
    if update<=warm:
        return config['peak_lr']*update/warm
    progress=(update-warm)/(total-warm)
    cosine=(1+math.cos(math.pi*progress))/2
    return config['min_lr']+(config['peak_lr']-config['min_lr'])*cosine


def common_context(row):
    """Preserve distributions for shared SQL, stopping before the wrong branch."""
    left,right=row['chosen_ids'],row['rejected_ids']
    shared=next((i for i,(a,b) in enumerate(zip(left,right)) if a!=b),min(len(left),len(right)))
    offset=row['chosen_start']
    if shared<=offset or offset!=row['rejected_start']:
        return None
    return dict(prompt_ids=row['prompt_ids']+left[:offset],context_ids=left[offset:shared])


def metrics_for_gradients(components):
    """Summarize weighted update vectors accumulated across all microbatches."""
    import torch

    names=list(components)
    norms={k:sum(float(g.float().square().sum()) for g in components[k])**.5 for k in names}
    cosine={}
    for i,name in enumerate(names):
        for other in names[i+1:]:
            dot=sum(float((a.float()*b.float()).sum()) for a,b in zip(components[name],components[other],strict=True))
            scale=norms[name]*norms[other]
            cosine[f'{name}/{other}']=dot/scale if scale else None
    return dict(norms=norms,cosine=cosine)


def score_inputs(rows):
    """Adapt ordinary replies to the shared scorer's complete assistant mask."""
    return [dict(row,chosen_start=0,rejected_start=0) for row in rows]


def terms(model,reference,paired,replay,ref_cache,weights):
    """Compute two preservation losses and weighted preference on the current slice."""
    import torch
    from RL.preference_sql.contrast.train import replay_kl
    from RL.preference_sql.loss import answer_token_scores
    from .weights import preference_loss

    loss={}
    report=Counter()
    if paired:
        tokens=answer_token_scores(model,score_inputs(paired))
        chosen=tokens[:len(paired)]
        rejected=tokens[len(paired):]
        items=[]
        for row,pos,neg in zip(paired,chosen,rejected,strict=True):
            eid=row['example_id']
            ref_pos,ref_neg=ref_cache[eid]
            weight=weights[eid]
            value,margin,good,bad=preference_loss(pos,neg,ref_pos,ref_neg,weight,CONFIG['beta'])
            items.append(value)
            report['margin']+=float(margin.detach())
            report['positive_logp']+=float(pos.detach().mean())
            report['negative_logp']+=float(neg.detach().mean())
            report['positive_eos']+=float(pos[-1].detach())
            report['negative_eos']+=float(neg[-1].detach())
            report['chosen_relative']+=float(good.detach())
            report['weighted_rejected_relative']+=float(bad.detach())
            prefix=common_context(row)
            start=row['chosen_start']
            if prefix:
                stop=start+len(prefix['context_ids'])
                report['shared_sql_logp']+=float(pos[start:stop].detach().mean())
                report['shared_sql_examples']+=1
            lo=row.get('decision_spans',{}).get('rejected')
            if lo:
                a,b=lo
                report['edited_rejected_logp']+=float(neg[row['rejected_start']+a:row['rejected_start']+b].detach().mean())
                report['edited_examples']+=1
        loss['preference']=torch.stack(items).sum()
        nll=-torch.stack([x.mean() for x in chosen]).sum()
        report['nll']+=float(nll.detach())
        loss['nll']=CONFIG['nll']*nll
        prefixes=[p for p in map(common_context,paired) if p]
        if prefixes:
            kl=replay_kl(model,reference,prefixes).sum()
            report['kl_shared']+=float(kl.detach())
            loss['kl']=CONFIG['kl']*kl
    if replay:
        answers=[dict(prompt_ids=r['prompt_ids'],chosen_start=0,chosen_ids=r['context_ids']) for r in replay]
        logp=answer_token_scores(model,answers,sides=('chosen',))
        nll=-torch.stack([x.mean() for x in logp]).sum()
        kl=replay_kl(model,reference,replay).sum()
        report.update(nll=float(nll.detach()),kl_replay=float(kl.detach()))
        loss['nll']=CONFIG['nll']*nll
        loss['kl']=CONFIG['kl']*kl
    return loss,report


def gradients(losses,params,parts):
    """Collect component gradients on diagnostic updates, then backpropagate once."""
    import torch

    if parts is not None:
        for name,value in losses.items():
            values=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
            for out,g in zip(parts[name],values,strict=True):
                if g is not None:
                    out.add_(g.detach())
    sum(losses.values()).backward()


def source_weight_stats(pairs, weights):
    """Summarize continuous weight mass on shared, edited and sampled error families."""
    from statistics import mean

    sums={}
    def append(label, values):
        if not values:return
        entry=sums.setdefault(label,[])
        entry.extend(values)
    for row,ws in zip(pairs,weights,strict=True):
        left,right=row['chosen_ids'],row['rejected_ids']
        share=next((i for i,(a,b) in enumerate(zip(left,right)) if a!=b),min(len(left),len(right)))
        start=row['rejected_start']
        append('shared_sql',ws[start:share])
        append('format_or_thinking',ws[:start])
        append('unshared_sql',ws[max(start,share):])
        append('category/'+row['primary'],ws[max(start,share):])
        if 'decision_spans' in row:
            a,b=row['decision_spans']['rejected']
            append('previous_edit_window',ws[start+a:start+b])
        append('eos',ws[-1:])
        for name,positions in row.get('token_roles',{}).items():
            append('token_role/'+name,[ws[i] for i in positions])
    return {k:dict(count=len(x),mass=sum(x),mean=mean(x),min=min(x),max=max(x)) for k,x in sums.items()}


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=2100,
              startup_timeout=420,volumes={'/vol':volume},retries=0,single_use_containers=True)
def train_block(block,start,previous,selection_sha):
    """Verify the block, precompute its weights at a frozen snapshot, then optimize."""
    import torch
    from RL.preference_sql.loss import answer_token_scores
    from .weights import compute_weights

    volume.reload()
    folder=OUTPUT/'blocks'/block
    raw=(folder/'selection.json').read_bytes()
    if sha256(raw).hexdigest()!=selection_sha or digest(INITIAL)!=INI_SHA:
        raise ValueError('Training selection or fixed reference changed')
    identity=dict(arm='gawpo',fixed_reference=INI_SHA,config=CONFIG)
    marker=folder/'training.json'
    if marker.is_file():
        prior=json.loads(marker.read_text())
        if prior['selection_sha256']!=selection_sha:
            raise ValueError('Updating a previously completed block requires a distinct run')
        return prior

    spec=json.loads(raw)
    model=load_initializer()
    reference=load_initializer().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['peak_lr'],weight_decay=0.)
    if previous:
        state=torch.load(previous,map_location='cpu',weights_only=True,mmap=True)
        if state['identity']!=identity or state['update']!=start:
            raise ValueError('A refresh must resume the same optimizer and global schedule')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        del state
    elif start:
        raise ValueError('Noninitial block requires its previous state')
    trained={r['example_id']:r for r in spec['pairs']}
    if len(trained)!=len(spec['pairs']) or not trained:
        raise ValueError('Each active preference question appears at most once per block')
    weight_file=folder/'weights.json'
    snapshot=digest(previous) if previous else INI_SHA
    torch.cuda.reset_peak_memory_stats()
    if weight_file.is_file():
        receipt=json.loads(weight_file.read_text())
        if receipt['selection_sha256']!=selection_sha or receipt['snapshot_sha256']!=snapshot:
            raise ValueError('Token weights changed snapshot or token sequence')
        token_weights=receipt['values']
    else:
        token_weights,timing=compute_weights(model,spec['pairs'],verify=True)
        write_json(weight_file,dict(values=token_weights,selection_sha256=selection_sha,
                                    snapshot_sha256=snapshot,profile=timing,
                                    totals=source_weight_stats(spec['pairs'],token_weights)))
        volume.commit()
    weights={r['example_id']:torch.tensor(w,device='cuda') for r,w in zip(spec['pairs'],token_weights,strict=True)}
    cache={}
    with torch.inference_mode():
        for off in range(0,len(spec['pairs']),CONFIG['microbatch']):
            group=spec['pairs'][off:off+CONFIG['microbatch']]
            values=answer_token_scores(reference,score_inputs(group))
            for i,row in enumerate(group):cache[row['example_id']]=(values[i],values[i+len(group)])
    replay={r['example_id']:r for r in spec['replay']}
    parameters=tuple(model.parameters())
    history=[]
    saved=[]
    initial={name:p.detach().clone() for name,p in model.named_parameters()}
    for offset,batch in enumerate(spec['batches'],1):
        update=start+offset
        lr=rate(update)
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        sums=Counter()
        debug=({k:[torch.zeros_like(p) for p in parameters] for k in ('preference','nll','kl')}
               if offset==1 or update%CONFIG['evaluation_interval']==0 else None)
        divisor=len(batch['pairs'])+len(batch['replay'])
        for key,library in (('pairs',trained),('replay',replay)):
            rows=[library[eid] for eid in batch[key]]
            for off in range(0,len(rows),CONFIG['microbatch']):
                chunk=rows[off:off+CONFIG['microbatch']]
                args=(chunk,[]) if key=='pairs' else ([],chunk)
                ls,info=terms(model,reference,*args,cache,weights)
                gradients({k:v/divisor for k,v in ls.items()},parameters,debug)
                sums.update(info)
        norm=torch.nn.utils.clip_grad_norm_(parameters,CONFIG['clip'],error_if_nonfinite=True)
        optimizer.step()
        entry=dict(update=update,lr=lr,gradient_norm=float(norm),pairs=len(batch['pairs']),
                   replay=len(batch['replay']),**sums)
        if debug is not None:
            entry['components']=metrics_for_gradients(debug)
            del debug
        history.append(entry)
        if update%CONFIG['evaluation_interval']==0 or offset==len(spec['batches']):
            displacement=sum(float((p.detach()-initial[n]).square().sum()) for n,p in model.named_parameters())**.5
            path=folder/f'step-{update:03}.pt'
            temporary=path.with_suffix('.tmp')
            torch.save(dict(update=update,identity=identity,model=model.state_dict(),
                            optimizer=optimizer.state_dict(),selection_sha256=selection_sha),temporary)
            temporary.replace(path)
            saved.append(str(path))
            entry.update(displacement_from_block_start=displacement)
            write_json(folder/'history.json',history)
            volume.commit()
        print('GAW_UPDATE',block,update,float(norm),flush=True)
    result=dict(identity=identity,selection_sha256=selection_sha,steps=start+len(spec['batches']),
                checkpoints=saved,history=history,weights_snapshot_sha256=snapshot,
                peak_bytes=torch.cuda.max_memory_allocated())
    write_json(marker,result)
    volume.commit()
    return result
