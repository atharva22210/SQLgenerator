"""Eight-trajectory accumulation with a fixed 2M rollout-associated-token schedule."""
from collections import defaultdict
from pathlib import Path
import json
import hashlib
import time
import torch
from SFT.distillation.sequence_level.train import generation_probe
from SFT.distillation.off_policy_kd.checkpoint import save_checkpoint,restore,trim_history
from .objective import group_advantages,trajectory_log_probability,losses
from .rollouts import select_prompts,collect_group


@torch.no_grad()
def prefix_diagnostics(student,rows):
    """Original-SFT reference NLL and closing-tag/EOS probabilities on fixed TRAIN prefixes."""
    result=[]
    for row in rows:
        ids=row['input_ids'];start=row['assistant_spans'][0]['start']
        with student.autocast():
            hidden=student._hidden(ids[:-1])[start-1:]
            targets=torch.tensor(ids[start:],device=student.device)
            nll=0.;markers=defaultdict(list)
            for offset in range(0,len(targets),student.head_chunk):
                target=targets[offset:offset+student.head_chunk]
                lp=student._head(hidden[offset:offset+student.head_chunk]).float().log_softmax(-1)
                nll-=float(lp.gather(-1,target[:,None]).sum())
                for name,idx in [('close_think',3),('close_sql',5),('eos',0)]:
                    positions=(target==idx).nonzero().flatten()
                    markers[name].extend(lp[positions,idx].exp().cpu().tolist())
        result.append(dict(id=row['example_id'],budget=row['budget'],kind=row['kind'],
            original_sft_nll_per_token=nll/len(targets),probabilities=dict(markers)))
    return result


def one_update(student,teacher,sindex,tindex,sampler,statistics,config,optimizer,step,seen):
    """Two distinct prompts × four draws → detached groups → accumulate eight losses.

    Every trajectory, including capped trajectories, has coefficient 1/8. No
    accepted-only normalization, reward-to-go, CE or reference model is used.
    """
    started=time.perf_counter()
    prompts,excluded=select_prompts(sampler,sindex,tindex,student,teacher,config)
    generator=torch.Generator(device='cpu').manual_seed(config.seed+step)
    records=[];rollout_start=time.perf_counter()
    for group,prompt in enumerate(prompts):
        entries=collect_group(student,teacher,sindex,tindex,prompt,statistics,config,generator)
        for row in entries:row['group']=group
        records.extend(entries)
    scoring_and_rollout_seconds=time.perf_counter()-rollout_start
    reward=torch.tensor([r['calibrated_reward'] for r in records],device=student.device).reshape(2,4)
    advantage,means,stds=group_advantages(reward,config)
    unique_prompt_tokens=sum(len(p['student_prompt']) for p in prompts)
    generated_tokens=sum(r['response_tokens'] for r in records)
    associated_tokens=sum(r['student_prompt_length']+r['response_tokens'] for r in records)
    assert associated_tokens==4*unique_prompt_tokens+generated_tokens
    lr=config.lr_at(seen+associated_tokens)
    for group in optimizer.param_groups:group['lr']=lr
    optimizer.zero_grad(set_to_none=True);pg_value=failure_value=0.
    for i,row in enumerate(records):
        prompt=prompts[row['group']]
        logp=trajectory_log_probability(student,prompt['student_prompt'],row['response_ids'],row['completed'],sindex.eos_id)
        a=advantage.flatten()[i].detach();failed=logp.new_tensor(float(row['truncated']))
        # Streaming backward is algebraically mean over the entire eight-path
        # batch. Dividing each group by its own completed count would be wrong.
        pg=-a*logp;failure=failed*logp
        ((pg+config.failure_coefficient*failure)/len(records)).backward()
        pg_value+=float(pg.detach())/len(records);failure_value+=float(failure.detach())/len(records)
        row.update(advantage=float(a),group_reward_mean=float(means[row['group']]),
            group_reward_std=float(stds[row['group']]),policy_log_probability=float(logp.detach()),
            failure=float(failed))
    norm=torch.nn.utils.clip_grad_norm_(student.model.parameters(),config.grad_clip,error_if_nonfinite=True)
    tick=time.perf_counter();optimizer.step();optimizer_seconds=time.perf_counter()-tick
    student.clear();teacher.clear()
    by_budget={}
    for budget in ('zero','low','medium','high'):
        subset=[r for r in records if r['budget']==budget]
        if subset:by_budget[budget]=dict(n=len(subset),completed=sum(r['completed'] for r in subset),
            truncated=sum(r['truncated'] for r in subset),mean_tokens=sum(r['response_tokens'] for r in subset)/len(subset),
            repetition_rate=sum(r['repetition_rate'] for r in subset)/len(subset))
    metrics=dict(optimizer_update=step,lr=lr,raw_gradient_norm=float(norm),clipped=bool(norm>config.grad_clip),
        loss_total=pg_value+config.failure_coefficient*failure_value,loss_pg=pg_value,
        loss_failure=failure_value,failure_coefficient=config.failure_coefficient,
        unique_prompt_tokens=unique_prompt_tokens,rollout_associated_input_tokens=associated_tokens,
        generated_tokens=generated_tokens,completed=sum(r['completed'] for r in records),
        truncated=sum(r['truncated'] for r in records),excluded_prompts=excluded,
        all_truncated_groups=sum(all(r['truncated'] for r in records if r['group']==g) for g in range(2)),
        group_means=means.cpu().tolist(),group_stds=stds.cpu().tolist(),advantages=advantage.cpu().tolist(),
        by_budget=by_budget,rollout_and_reward_seconds=scoring_and_rollout_seconds,
        optimizer_seconds=optimizer_seconds,step_seconds=time.perf_counter()-started)
    if student.device.type=='cuda':metrics['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    if any(p.grad is not None for p in teacher.model.parameters()):raise RuntimeError('Teacher has gradients')
    return metrics,records


def train_loop(directory,identity,config,statistics,student,teacher,sindex,tindex,sampler,max_updates,commit):
    """Independent original-SFT starts for smoke (2) and pilot (25); exact in-phase resume."""
    from types import SimpleNamespace
    from training.optimizers import build_optimizer
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    optimizer=build_optimizer(student.model,SimpleNamespace(optimizer='adamw',peak_lr=config.learning_rate,weight_decay=config.weight_decay))
    path=directory/'latest.pt';history=directory/'history.jsonl';seen=completed=0
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=True)
        seen,completed=restore(state,student.model,optimizer,sampler,identity);del state
    trim_history(history,completed)
    probe_file=directory/'probe-rows.json'
    if probe_file.exists():probes=json.loads(probe_file.read_text())
    else:
        # One fixed TRAIN example per SQL budget and abstention budget. This
        # covers zero/abstention retention without consuming the training RNG.
        groups=list(sampler.sql.pools)
        for budget in ('zero','low','medium'):
            groups.append([r for r in sampler.abstention if r['budget']==budget])
        probes=[min(group,key=lambda r:hashlib.sha256(r['example_id'].encode()).hexdigest()) for group in groups]
        probe_file.write_text(json.dumps(probes))
    if not (directory/'diagnostics-initial.json').exists():
        (directory/'diagnostics-initial.json').write_text(json.dumps(prefix_diagnostics(student,probes)))
        (directory/'generation-initial.json').write_text(json.dumps(generation_probe(student,sindex,probes,config.max_new_tokens)))
        commit()
    for step in range(completed+1,max_updates+1):
        metrics,records=one_update(student,teacher,sindex,tindex,sampler,statistics,config,optimizer,step,seen)
        seen+=metrics['rollout_associated_input_tokens'];metrics['rollout_associated_input_tokens_seen']=seen
        (directory/f'rollouts-{step:06d}.json').write_text(json.dumps(records))
        with history.open('a') as stream:stream.write(json.dumps(metrics)+'\n')
        save_checkpoint(path,student.model,optimizer,sampler,seen,step,identity,directory.name)
        if step%5==0 or step==max_updates:
            (directory/f'diagnostics-{step:06d}.json').write_text(json.dumps(prefix_diagnostics(student,probes)))
        commit();print(json.dumps(metrics),flush=True)
    (directory/'generation-final.json').write_text(json.dumps(generation_probe(student,sindex,probes,config.max_new_tokens)))
    commit()
    return dict(checkpoint=str(path),source_input_tokens=seen,updates=max_updates)
