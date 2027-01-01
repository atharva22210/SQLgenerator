"""Inference-only probability probes for the saved SQL preference checkpoints."""
from hashlib import sha256
import json
import os
from pathlib import Path

import modal

from RL.baseline_goldilocks.common import digest,volume,write_json
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from .settings import BASELINE,INITIAL,OUT

app=modal.App('sqlgen-preference-probability-audit')
LOCAL=os.environ.get('SQLGEN_PREFERENCE_PROBE','/tmp/sqlgen-preference-postmortem/probe.json')
MOUNTED=Path('/mnt/sql-preference-probability-probe.json')
REPORT=OUT/'probability-audit-v1'


def first_difference(chosen,rejected):
    """Locate the local choice under the same exact left context."""
    for i,(a,b) in enumerate(zip(chosen,rejected)):
        if a!=b:
            return i
    raise ValueError('Expected two distinguishable completions with EOS')


def score_batch(model,rows,side,paired):
    """Score SQL suffixes under teacher forcing and the first divergent token."""
    import torch
    from torch.nn import functional as F

    start=[]
    context=[]
    choices=[]
    answer_lengths=[]
    for row in rows:
        prompt=row['prompt_ids']
        answer=row[side+'_ids']
        i=row[side+'_start']
        divergence=first_difference(row['chosen_ids'],row['rejected_ids']) if paired else i
        if divergence<i:
            raise ValueError('Preference divergence occurred before the scored SQL')
        start.append(len(prompt)+i)
        answer_lengths.append(len(answer)-i)
        choices.append(divergence-i)
        context.append(prompt+answer)
    width=max(map(len,context))
    ids=torch.tensor([row+[0]*(width-len(row)) for row in context],device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        hidden=model.forward_hidden(ids)
        activations=torch.cat([hidden[j,i-1:i-1+n] for j,(i,n) in enumerate(zip(start,answer_lengths,strict=True))])
        logits=model._vocabulary_logits(activations)
    labels=torch.cat([ids[j,i:i+n] for j,(i,n) in enumerate(zip(start,answer_lengths,strict=True))])
    log_probs=F.log_softmax(logits.float(),dim=-1)
    token_logps=log_probs.gather(-1,labels[:,None]).squeeze(-1)
    counts=[]
    base=0
    for n,offset in zip(answer_lengths,choices,strict=True):
        i=base+offset
        sequence=token_logps[base:base+n]
        rank=1+int((log_probs[i]>token_logps[i]).sum())
        counts.append(dict(total=float(sequence.sum()),mean=float(sequence.mean()),tokens=n,
                           first_decision=float(token_logps[i]),first_rank=rank,
                           suffix_total=float(sequence[offset:].sum()),suffix_tokens=n-offset))
        base+=n
    return counts


@app.function(image=runtime.add_local_file(LOCAL,str(MOUNTED)),gpu='A10',volumes={'/vol':volume},
              cpu=(2,4),memory=16384,timeout=950,retries=1,single_use_containers=True,scaledown_window=2)
def run_probe():
    """Measure saved weights only. Use holdout references for diagnosis after training."""
    import torch
    from .worker import load_initializer

    volume.reload()
    training=json.loads((OUT/'training.json').read_text())
    raw=(OUT/'experiment.json').read_bytes()
    protected=MOUNTED.read_bytes()
    evaluation=json.loads(protected)
    if sha256(raw).hexdigest()!=training['settings']['dataset_sha256']:
        raise ValueError('Dataset no longer matches saved preference checkpoint')
    manifest=(BASELINE/'manifest.json').read_bytes()
    full=json.loads(manifest)['panel']
    manifest_sha=sha256(manifest).hexdigest()
    if evaluation['validation_sha256']!=manifest_sha or manifest_sha!=training['settings']['validation_sha256']:
        raise ValueError('Evaluation prefix probe is outside the frozen holdout')
    ids={(r['example'],r['budget'],r['source']):r['ids'] for r in full}
    for row in evaluation['heldout_pairs']+evaluation['heldout_gold']:
        if ids[row['example'],row['budget'],row['source']]!=row['prompt_ids']:
            raise ValueError('Probability probe prompt tokens differ from frozen validation')
    cases=json.loads(raw)['rows']
    model=load_initializer()
    if digest(INITIAL)!=training['settings']['initializer_sha256']:
        raise ValueError('Starting weights changed')
    fingerprint=sha256(protected+training['checkpoint_sha256'].encode()).hexdigest()
    results={}
    for stage in (0,1,4,8,12):
        path=REPORT/f'step-{stage:02}.json'
        if path.is_file():
            result=json.loads(path.read_text())
            if result['fingerprint']!=fingerprint:
                raise ValueError('Existing diagnostic used different held-out inputs')
            results[str(stage)]=result['scores']
            continue
        if stage:
            checkpoint=OUT/f'step-{stage:02}.pt'
            if stage==12 and digest(checkpoint)!=training['checkpoint_sha256']:
                raise ValueError('Final checkpoint changed')
            state=torch.load(checkpoint,weights_only=True,map_location='cpu',mmap=True)
            if state['update']!=stage or state['manifest']!=training['settings']:
                raise ValueError('Preference snapshot does not match the pilot')
            model.load_state_dict(state['model'])
            del state
        size=12
        measured={}
        with torch.inference_mode():
            for group,rows in [('training',cases),('heldout_pairs',evaluation['heldout_pairs']),('heldout_gold',evaluation['heldout_gold'])]:
                measured[group]=[]
                for start in range(0,len(rows),size):
                    part=rows[start:start+size]
                    paired=group!='heldout_gold'
                    chosen=score_batch(model,part,'chosen',paired)
                    rejected=score_batch(model,part,'rejected',paired) if paired else [None]*len(part)
                    for row,a,b in zip(part,chosen,rejected,strict=True):
                        record={k:row[k] for k in ('example_id','example','style','source','family','budget','model_found_good') if k in row}
                        measured[group].append(dict(record,chosen=a,rejected=b))
        results[str(stage)]=measured
        write_json(path,dict(fingerprint=fingerprint,scores=measured))
        volume.commit()
        print('PREFERENCE_PROBE_STEP',stage,flush=True)
    write_json(REPORT/'complete.json',dict(fingerprint=fingerprint,stages=list(results),
        sizes={k:len(v) for k,v in results['0'].items()},checkpoint_sha256=training['checkpoint_sha256']))
    volume.commit()
    print('PREFERENCE_PROBE_COMPLETE',fingerprint,flush=True)


@app.local_entrypoint()
def main():
    call=run_probe.spawn()
    print('PROBE_CALL',call.object_id,flush=True)
    call.get()
