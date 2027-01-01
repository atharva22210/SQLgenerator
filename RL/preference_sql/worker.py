"""Run a single fixed SQL preference pass and save recoverable checkpoints."""
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from random import Random
import time

import modal

from RL.baseline_goldilocks.common import CHECKPOINT,digest,volume,write_json
from RL.external_source_profile.settings import EXPECTED_CHECKPOINT_SHA
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from .settings import CONFIG,INITIAL,LOCAL,OUT,PAYLOAD

app=modal.App('sqlgen-preference-train')


def make_batches(rows):
    """Draw two examples from every style/budget cell per 16-pair update."""
    grouped=defaultdict(list)
    for row in rows:
        grouped[row['style'],row['budget']].append(row)
    if len(grouped)!=8 or {len(v) for v in grouped.values()}!={24}:
        raise ValueError('Dataset does not evenly cover both styles and four budgets')
    rng=Random(CONFIG['seed'])
    for key in sorted(grouped):
        rng.shuffle(grouped[key])
    for start in range(0,24,2):
        batch=[row for key in sorted(grouped) for row in grouped[key][start:start+2]]
        rng.shuffle(batch)
        yield batch


def load_initializer():
    """Verify the exact archived pilot and original model architecture."""
    import torch
    from model.transformer_35m import Transformer,TransformerConfig

    run=INITIAL.parent
    prior=json.loads((run/'result.json').read_text())
    settings=json.loads((run/'manifest.json').read_text())
    if prior['checkpoint']!=str(INITIAL) or prior['selected_step']!=8 or prior['settings']!=settings:
        raise ValueError('Initializer does not match the selected OPD step-8 checkpoint')
    if digest(CHECKPOINT)!=EXPECTED_CHECKPOINT_SHA:
        raise ValueError('Original SFT-1 model architecture source changed')
    state=torch.load(CHECKPOINT,map_location='cpu',weights_only=True,mmap=True)
    config=TransformerConfig(**state['model_config'])
    checkpoint=torch.load(INITIAL,map_location='cpu',weights_only=True,mmap=True)
    if checkpoint['update']!=8 or checkpoint['settings']!=settings or len(checkpoint['history'])!=8:
        raise ValueError('Initializer file does not identify the eight-update OPD policy')
    model=Transformer(config).float()
    model.load_state_dict(checkpoint['model'])
    return model.cuda().eval()


def measure_answers(model,rows,reference=None):
    """Measure per-answer probability before and after on the same training pairs."""
    import torch
    from .loss import answer_scores

    groups=defaultdict(list)
    with torch.inference_mode():
        for offset in range(0,len(rows),CONFIG['microbatch']):
            part=rows[offset:offset+CONFIG['microbatch']]
            probs,lengths=answer_scores(model,part)
            for row,scores,sizes in zip(part,probs.T.cpu().tolist(),lengths.T.cpu().tolist(),strict=True):
                c,r=scores
                if reference is not None:
                    base=reference[row['example_id']]['sums']
                    gain=(c-base[0])-(r-base[1])
                else:
                    gain=0.
                groups[row['style']].append(dict(example_id=row['example_id'],sums=scores,sizes=sizes,
                                                 chosen_per_token=c/sizes[0],rejected_per_token=r/sizes[1],margin_gain=gain))
    return groups


def summarize_answers(groups):
    from statistics import mean
    return {name:{key:mean(row[key] for row in values) for key in
                  ('chosen_per_token','rejected_per_token','margin_gain')} for name,values in groups.items()}


def store_checkpoint(step,model,optimizer,identity,history):
    import torch
    file=OUT/f'step-{step:02}.pt'
    temp=file.with_suffix('.tmp')
    torch.save(dict(update=step,model=model.state_dict(),model_config=asdict(model.config),
                    optimizer=optimizer.state_dict(),manifest=identity,history=history),temp)
    temp.replace(file)
    volume.commit()
    return file


@app.function(image=runtime.add_local_file(LOCAL,str(PAYLOAD)),gpu='A10',volumes={'/vol':volume},
              cpu=(2,4),memory=16384,timeout=1100,retries=0,single_use_containers=True,scaledown_window=2)
def train(receipt_identity):
    import torch
    from statistics import mean
    from .loss import answer_scores,preference_loss

    started=time.monotonic()
    volume.reload()
    raw=PAYLOAD.read_bytes()
    data=json.loads(raw)
    identity=sha256(raw).hexdigest()
    native=json.loads((OUT/'native-audit.json').read_text())
    rows=data['rows']
    if identity!=receipt_identity or native['dataset_sha256']!=identity or native['native_checked']!=2*len(rows):
        raise ValueError('Verified MySQL receipt does not authorize this dataset')
    if data['config']!=CONFIG or data['static_audit']['overlaps'] or any(r['rl_eligible'] for r in rows):
        raise ValueError('Settings or contamination audit changed')
    batches=list(make_batches(rows))
    settings=dict(**CONFIG,initializer=str(INITIAL),initializer_sha256=digest(INITIAL),
                  dataset_sha256=identity,validation_sha256=data['validation_sha256'],updates=len(batches))
    result_path=OUT/'training.json'
    if result_path.exists():
        saved=json.loads(result_path.read_text())
        if saved['settings']!=settings:
            raise ValueError('A prior training run has different settings')
        return saved
    torch.manual_seed(CONFIG['seed'])
    model=load_initializer()
    # Cache reference scores from the exact frozen initializer before any update.
    # Keeping scalar scores on the host avoids a second GPU model during training.
    initial=measure_answers(model,rows)
    reference={r['example_id']:r for values in initial.values() for r in values}
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=0.)
    history=[]
    existing=sorted(OUT.glob('step-*.pt'))
    if existing:
        snapshot=torch.load(existing[-1],map_location='cpu',weights_only=True,mmap=True)
        if snapshot['manifest']!=settings or len(snapshot['history'])!=snapshot['update']:
            raise ValueError('Checkpoint does not match the fixed batch order')
        model.load_state_dict(snapshot['model'])
        optimizer.load_state_dict(snapshot['optimizer'])
        history=snapshot['history']
        del snapshot
    write_json(OUT/'training-manifest.json',settings)
    print('PREFERENCE_SMOKE_START',len(batches),flush=True)
    for step,batch in enumerate(batches[len(history):],len(history)+1):
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        metrics=defaultdict(list)
        for start in range(0,len(batch),CONFIG['microbatch']):
            part=batch[start:start+CONFIG['microbatch']]
            sums,lengths=answer_scores(model,part)
            base=torch.tensor([reference[r['example_id']]['sums'] for r in part],device=sums.device).T
            total,dpo,nll,margin=preference_loss(*sums,*base,lengths[0],CONFIG['beta'],CONFIG['chosen_nll_weight'])
            if not bool(torch.isfinite(total).all()):
                raise ValueError('Non-finite preference loss')
            (total.sum()/len(batch)).backward()
            for kind,values in [('loss',total),('dpo',dpo),('chosen_nll',nll),('margin_gain',margin),
                                ('chosen_logp_per_token',sums[0]/lengths[0]),('rejected_logp_per_token',sums[1]/lengths[1])]:
                metrics[kind].extend(values.detach().cpu().tolist())
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        event=dict(step=step,gradient_norm=float(norm),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                   examples=[r['example_id'] for r in batch],**{k:mean(v) for k,v in metrics.items()})
        history.append(event)
        if step in (1,4,8,len(batches)):
            store_checkpoint(step,model,optimizer,settings,history)
        write_json(OUT/'history.json',history)
        volume.commit()
        print('PREFERENCE_UPDATE',step,'/',len(batches),'loss',event['loss'],'GiB',event['peak_gib'],flush=True)
    final=measure_answers(model,rows,reference)
    result=dict(settings=settings,updates=len(history),checkpoint=str(OUT/f'step-{len(history):02}.pt'),
                checkpoint_sha256=digest(OUT/f'step-{len(history):02}.pt'),elapsed_s=time.monotonic()-started,
                reference= summarize_answers(initial),trained=summarize_answers(final),
                peak_gib=max(r['peak_gib'] for r in history))
    write_json(OUT/'pair-scores.json',dict(before=initial,after=final))
    write_json(result_path,result)
    volume.commit()
    return result
