"""Bounded on-policy forward KL on a locked distillation-only SQL dataset."""

import copy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import time

import modal

from RL.full_cycle.diagnostics import rollout_evidence
from RL.full_cycle.gpu import POOL, initialize, refresh, runtime, volume, write_json
from RL.full_cycle.plan import CAPS, cycle_plan, reward_state
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.stream import generate

from .evaluation import pair_report, sample_panel
from .settings import LOCAL_PAYLOAD, PAYLOAD

app = modal.App('sqlgen-balanced-opd-worker')
OUT = Path('/vol/sft/runs/sft1-balanced-opd-v3')
LEARNING_RATE = 1e-5
UPDATES = 12
BATCH = 16


def answer_hidden(model, batch, prefix):
    """Align hidden states by answer position despite different prompt lengths."""
    import torch
    sequences=[]
    spans=[]
    for row in batch:
        trimmed=(prefix=='teacher_ids' and row.get('teacher_has_verified_prefix',False))
        assigned=row[prefix]
        start=row['loss_start']
        sampled=row['response_ids']
        if trimmed:
            # Both models predict the same sampled SQL tokens. The teacher
            # supplies its verified planning prefix instead of the student's.
            sequences.append(assigned+sampled[start:])
            spans.append((len(assigned)-1,len(assigned)-1+len(sampled)-start))
        else:
            sequences.append(assigned+sampled)
            spans.append((len(assigned)-1+start,len(assigned)-1+len(sampled)))
    width=max(map(len,sequences))
    ids=torch.tensor([seq+[0]*(width-len(seq)) for seq in sequences],device='cuda')
    hidden=model.forward_hidden(ids)
    return torch.cat([hidden[i,start:end] for i,(start,end) in enumerate(spans)]).unsqueeze(0)


def distill_step(student, teacher, batch, optimizer):
    """Average forward KL over the student's actual sampled answer positions."""
    import torch
    from torch.utils.checkpoint import checkpoint
    from SFT.distillation.shared_token_kl import shared_token_kl

    tokens = sum(len(row['response_ids'])-row['loss_start'] for row in batch)
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    for offset in range(0,len(batch),4):
        microbatch = batch[offset:offset+4]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            student_hidden = answer_hidden(student,microbatch,'prompt_ids')
            with torch.no_grad():
                teacher_hidden = answer_hidden(teacher,microbatch,'teacher_ids')

        def project(student_acts, teacher_acts):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                student_logits = student._vocabulary_logits(student_acts)
                with torch.no_grad():
                    teacher_logits = teacher._vocabulary_logits(teacher_acts)
            mask = torch.ones(student_logits.shape[:-1],device='cuda',dtype=torch.bool)
            return shared_token_kl(student_logits,teacher_logits,mask,'forward') * student_acts.shape[1] / tokens

        loss=sum(checkpoint(project,left,right,use_reentrant=False) for left,right in
                 zip(student_hidden.split(128,dim=1),teacher_hidden.split(128,dim=1),strict=True))
        loss.backward()
        total+=float(loss.detach())
    norm=torch.nn.utils.clip_grad_norm_(student.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    if any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError('Gradient reached the frozen teacher')
    return dict(forward_kl=total, gradient_norm=float(norm), response_tokens=tokens)


def sql_prefix(tokenizer, ids):
    """Return an actual sampled prefix through the opening SQL tag."""
    text=tokenizer.decode(ids,skip_special_tokens=False)
    span=text.find('<sql>')
    if span<0 or text.count('<sql>')!=1:
        return None
    for end in range(1,len(ids)+1):
        partial=tokenizer.decode(ids[:end],skip_special_tokens=False)
        if partial.startswith(text[:span]+'<sql>'):
            return ids[:end]


def prefills(llm, score, dev, plain, tokenizer, check):
    """Reuse incorrect student reasoning, then compare ways to start the SQL."""
    sources={row['example_id']:row for row in dev}
    examples=[]
    for group in plain:
        row=sources[group['example']]
        for response in group['answers']:
            if response['reward'] != 0:
                continue
            prefix=sql_prefix(tokenizer,response['ids'])
            if prefix and len(prefix)+16<CAPS[row['budget']]:
                examples.append((row,prefix))
                break
    # The same student prefixes and seeds appear in every arm. Eval receives
    # the original prefix as part of the answer, so reasoning budget is scored.
    arms=[('plain','prompt_ids'),('repair','repair_ids'),('scoped_repair','scoped_repair_ids')]
    for arm,column in arms:
        check()
        results=[]
        for start in range(0,len(examples),16):
            batch=examples[start:start+16]
            groups=[dict(example=r['example_id'],source=r['source'],budget=r['budget'],
                         seed=6492+start+i,ids=r[column]+(prefix if arm=='plain' else []))
                    for i,(r,prefix) in enumerate(batch)]
            generate(llm,groups,0,None,limit=CAPS,samples=4)
            items=[]
            for i,((row,prefix),group) in enumerate(zip(batch,groups,strict=True)):
                for j,answer in enumerate(group['answers']):
                    ids=(prefix+answer['ids'])[:CAPS[row['budget']]]
                    answer['ids']=ids
                    items.append((f'{i}/{j}',row['example_id'],row['budget'],ids))
            for start_item in range(0,len(items),32):
                verdicts,_=score.remote(items[start_item:start_item+32])
                for verdict in verdicts:
                    i,j=map(int,verdict['key'].split('/'))
                    groups[i]['answers'][j].update(verdict)
            for group in groups:
                group['initial_state']=reward_state(group['answers'])
            results.extend(rollout_evidence(groups,retain_tokens=True))
        write_json(OUT/f'prefix-{arm}.json',results)
        volume.commit()
        yield arm,results


@app.function(image=runtime.add_local_python_source('SFT.distillation').add_local_file(LOCAL_PAYLOAD,str(PAYLOAD)),
              gpu='A10', volumes={'/vol':volume}, timeout=2400, retries=0,
              cpu=(2,4), memory=16384, single_use_containers=True, scaledown_window=2)
def experiment(score, identity, deadline):
    """Calibrate the teacher on student SQL prefixes, then do a bounded KL pilot."""
    import torch
    from transformers import PreTrainedTokenizerFast
    from RL.baseline_goldilocks.common import TOKENIZER

    def check():
        if time.time()+30>=deadline:
            raise TimeoutError('Balanced OPD pilot reached its time cap')

    payload=PAYLOAD.read_bytes()
    if sha256(payload).hexdigest()!=identity:
        raise ValueError('The native verifier audited different dataset bytes')
    spec=json.loads(payload)
    train,held=[list(map(json.loads,path.read_text().splitlines()))
                for path in (POOL,POOL.with_name('validation.jsonl'))]
    plan=cycle_plan(train,held)
    if plan['digest']!=spec['rl_digest']:
        raise ValueError('RL split changed after the disjointness audit')
    reserved_tokens={tuple(v['prompt_ids']) for row in train+held for v in row['prompt_variants'].values()}
    reserved_ids={row['example_id'] for row in train+held}
    rows=spec['rows']
    if any(row['example_id'] in reserved_ids or tuple(row['prompt_ids']) in reserved_tokens or row['rl_eligible']
           for row in rows):
        raise ValueError('Distillation inputs overlap a frozen RL split')
    pools={role:[r for r in rows if r['purpose']==role] for role in ('target','anchor','teacher_gate','retention')}
    if {role:len(rows) for role,rows in pools.items()}!=dict(target=96,anchor=96,teacher_gate=24,retention=32):
        raise ValueError('Unexpected disjoint pool sizes')
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=OUT/'manifest.json'
    settings=dict(dataset_sha256=identity,initializer='original SFT-1',updates=UPDATES,
                  batch=BATCH,lr=LEARNING_RATE,base_replay_fraction=.5,retention_pass1_floor_delta=.03)
    if manifest.is_file() and json.loads(manifest.read_text())!=settings:
        raise ValueError('Existing run uses different settings')
    result_path=OUT/'result.json'
    if result_path.exists():
        if not manifest.is_file():
            raise ValueError('Completed run is missing its manifest')
        return json.loads(result_path.read_text())
    write_json(manifest,settings)

    check()
    llm, student=initialize()
    teacher=copy.deepcopy(student).requires_grad_(False)
    tokenizer=PreTrainedTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True)
    if refresh(llm,student)!=123:
        raise ValueError('SFT-1 sampler refresh was incomplete')
    dev=pools['teacher_gate']
    gate=[dict(example=r['example_id'],source=r['source'],budget=r['budget'],split='train',
               ids=r['prompt_ids'],seed=54185+i) for i,r in enumerate(dev)]
    previous=OUT.with_name('sft1-balanced-opd-v2')/'gate-plain.json'
    if previous.is_file() and not (OUT/'gate-plain.json').exists():
        # v2 used the same student, prompt bytes, seeds and fixture for
        # every teacher-gate question. The corrected policy changes only
        # teacher context, so reuse those exact observed reasoning prefixes.
        in_scope=json.loads(previous.read_text())
        if [(r['example'],r['budget']) for r in in_scope]!=[(r['example'],r['budget']) for r in gate]:
            raise ValueError('Previous gate identities differ')
        write_json(OUT/'gate-plain.json',in_scope)
    plain=sample_panel(llm,score,gate,4,OUT/'gate-plain.json',check)
    continuations=dict(prefills(llm,score,dev,plain,tokenizer,check))
    if not continuations['plain']:
        result=dict(state='no_comparable_failed_sql_prefixes',updates=0)
        write_json(OUT/'result.json',result)
        volume.commit()
        return result
    reports={name:pair_report(continuations['plain'],continuations[name]) for name in ('repair','scoped_repair')}
    print('PREFIX_GATE',json.dumps(reports),flush=True)
    write_json(OUT/'teacher-gate.json',reports)
    qualified=[name for name,d in reports.items() if d['paired_scored']>=12
               and d['after']['solved']>d['before']['solved']
               and d['after']['pass_at_1']>d['before']['pass_at_1']]
    volume.commit()
    if not qualified:
        result=dict(state='teacher_prefix_gate_not_met',teacher_gate=reports,updates=0)
        write_json(OUT/'result.json',result)
        volume.commit()
        return result
    chosen=max(qualified,key=lambda name:(reports[name]['after']['solved'],reports[name]['after']['pass_at_1']))
    print('TEACHER_SELECTED',chosen,flush=True)
    for row in pools['target']:
        row['teacher_ids']=row[chosen+'_ids']
    for row in pools['anchor']:
        row['teacher_ids']=row['prompt_ids']
    panel={key:[row for row in spec['evaluation'] if row['panel']==key]
           for key in sorted({row['panel'] for row in spec['evaluation']})}
    verified_rl={(r['example'],r['budget']):r['ids'] for r in plan['held']}
    verified_rl.update(((row['example_id'],budget),v['prompt_ids'])
                       for row in train for budget,v in row['prompt_variants'].items())
    if any(verified_rl[row['example'],row['budget']]!=row['ids'] for row in spec['evaluation']):
        raise ValueError('RL evaluation token IDs changed')
    before={label:sample_panel(llm,score,items,8,OUT/f'{label}-before.json',check)
            for label,items in panel.items()}
    retention=[dict(example=r['example_id'],source=r['source'],budget=r['budget'],split='train',
                    ids=r['prompt_ids'],seed=69299+i) for i,r in enumerate(pools['retention'])]
    retention_before=sample_panel(llm,score,retention,8,OUT/'retention-base.json',check)

    # Randomize each half once, keeping the anchor share fixed in every update.
    for key in ('target','anchor'):
        Random(8712).shuffle(pools[key])
    optimizer=torch.optim.AdamW(student.parameters(),lr=LEARNING_RATE,weight_decay=0.)
    history=[]
    monitoring={}
    eligible=[]
    torch.cuda.reset_peak_memory_stats()
    for step in range(1,UPDATES+1):
        check()
        if refresh(llm,student)!=123:
            raise ValueError('Updated sampler refresh was incomplete')
        start=(step-1)*(BATCH//2)
        target=pools['target'][start:start+BATCH//2]
        anchor=pools['anchor'][start:start+BATCH//2]
        batch=target+anchor
        groups=[dict(example=r['example_id'],budget=r['budget'],ids=r['prompt_ids'],seed=775500+step*16+i)
                for i,r in enumerate(batch)]
        generate(llm,groups,step,None,limit=CAPS,samples=1)
        examples=[]
        supervised_targets=0
        for row,group in zip(batch,groups,strict=True):
            ids=group['answers'][0]['ids']
            if not ids:
                continue
            prefix=sql_prefix(tokenizer,ids) if row['purpose']=='target' else None
            if prefix and len(prefix)<len(ids):
                start_index=len(prefix)
                teacher_ids=row['teacher_ids']
                verified=True
                supervised_targets+=1
            else:
                # Missing or unfinished SQL gets the base-policy target. In
                # particular, don't imitate a prompted teacher's reasoning format.
                verified=False
                start_index=0
                teacher_ids=row['prompt_ids']
            examples.append(dict(row,response_ids=ids,loss_start=start_index,teacher_ids=teacher_ids,teacher_has_verified_prefix=verified))
        if not examples:
            raise ValueError('Every student continuation was empty')
        metrics=distill_step(student,teacher,examples,optimizer)
        history.append(dict(update=step,synthetic_sql_targets=supervised_targets,**metrics))
        print('UPDATE',json.dumps(history[-1]),flush=True)
        if step in (4,8,12):
            target_path=OUT/f'step-{step:02}.pt'
            temporary=target_path.with_suffix('.tmp')
            torch.save(dict(model=student.state_dict(),model_config=asdict(student.config),
                            optimizer=optimizer.state_dict(),update=step,history=history,settings=settings),temporary)
            temporary.replace(target_path)
            write_json(OUT/'history.json',history)
            volume.commit()
            if refresh(llm,student)!=123:
                raise ValueError('Evaluation sampler refresh was incomplete')
            records=sample_panel(llm,score,retention,8,OUT/f'retention-{step:02}.json',check)
            report=pair_report(retention_before,records)
            monitoring[step]=report
            print('RETENTION',step,json.dumps(report),flush=True)
            if (report['paired_scored']>=30 and
                    report['after']['pass_at_1']>=report['before']['pass_at_1']-.03):
                eligible.append(step)
            write_json(OUT/'retention.json',monitoring)
            volume.commit()
    if not eligible:
        result=dict(state='no_checkpoint_met_retention_floor',updates=len(history),
                    retention=monitoring,teacher_gate=reports,settings=settings)
    else:
        best=max(eligible)
        checkpoint_path=OUT/f'step-{best:02}.pt'
        if best!=UPDATES:
            saved=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
            student.load_state_dict(saved['model'])
            del saved
        if refresh(llm,student)!=123:
            raise ValueError('Final sampler refresh was incomplete')
        comparison={}
        for label,items in panel.items():
            after=sample_panel(llm,score,items,8,OUT/f'{label}-after.json',check)
            comparison[label]=pair_report(before[label],after)
            print('RL_PANEL',label,json.dumps(comparison[label]),flush=True)
        result=dict(state='complete',updates=len(history),selected_step=best,teacher=chosen,
                    teacher_gate=reports,retention=monitoring,eval=comparison,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                    settings=settings,checkpoint=str(checkpoint_path))
    write_json(OUT/'result.json',result)
    volume.commit()
    return result
