"""Shared training skeleton; only rollout source and objective differ by arm."""
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import time
from types import SimpleNamespace
import torch
from .config import Config
from .models import CausalScorer
from .paths import VocabularyIndex,InvalidText
from .objectives import sample_rollout,score_response,differentiable_forward_loss,transformed_rewards
from SFT.distillation.off_policy_kd.checkpoint import save_checkpoint,restore,trim_history

SQL_BUDGET_SHARES=(.15,.25,.25,.35)  # zero, low, medium, high; within SQL prompts.

def next_sql_budget(counts):
    """Choose the greatest presentation deficit; 20 SQL draws give 3/5/5/7."""
    total=sum(counts)
    return max(range(4),key=lambda i:SQL_BUDGET_SHARES[i]*(total+1)-counts[i])

class PromptSampler:
    """Shared TRAIN pool: 95% SQL/5% abstention by prompt presentations.

    SQL budgets target 15/25/25/35% zero/low/medium/high; accepted high IDs retain the starting
    SFT model's audit. Sampling never reads validation prompts or reference SQL
    into either model's conditioning context. State includes both RNG and cursor.
    """
    def __init__(self):
        from SFT.distillation.qwen_off_policy_forward_kl.run import FourBudgetSampler
        from SFT.distillation.off_policy_kd.train import shared
        from SFT.distillation.off_policy_kd.filtering import selected_high_ids,filter_high
        from SFT.distillation.off_policy_kd.config import HIGH_FILTER
        self.sql=FourBudgetSampler()
        accepted,_=selected_high_ids(HIGH_FILTER)
        self.sql.pools[3]=filter_high(self.sql.pools[3],accepted)
        buckets,_,_,_=shared.pools()
        self.abstention=sorted([r for (kind,budget),values in buckets.items()
            if kind=='abstention' for r in values.values()],key=lambda r:r['example_id'])
        self.rng=random.Random(42)
        self.sql_counts=[0,0,0,0]
    def next(self):
        if self.rng.random()<.05:return self.rng.choice(self.abstention)
        arm=next_sql_budget(self.sql_counts);pool=self.sql.pools[arm]
        row=pool[self.sql_counts[arm]%len(pool)]
        self.sql_counts[arm]+=1;self.sql.cursor+=1
        return row
    def state_dict(self):
        return dict(recipe='sql-prompt-deficit-15-25-25-35-v1',sql=self.sql.state_dict(),
                    sql_counts=self.sql_counts.copy(),rng=self.rng.getstate())
    def load_state_dict(self,state):
        if state.get('recipe')!='sql-prompt-deficit-15-25-25-35-v1':
            raise ValueError('Cannot resume the previous equal-budget sampler with new shares')
        counts=state['sql_counts']
        if len(counts)!=4 or min(counts)<0 or sum(counts)!=state['sql']['cursor']:
            raise ValueError('Inconsistent SQL budget counters')
        self.sql.load_state_dict(state['sql']);self.sql_counts=counts.copy();self.rng.setstate(state['rng'])


def teacher_prompt(tokenizer,user,kind):
    from SFT.distillation.qwen_off_policy_forward_kl.teacher_prompt import common_teacher_messages
    from SFT.distillation.off_policy_kd.data import TEACHER_SYSTEM
    messages=common_teacher_messages(user) if kind=='sql' else [
        dict(role='system',content=TEACHER_SYSTEM),dict(role='user',content=user)]
    return tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)


def update(student,teacher,sindex,tindex,sampler,config,optimizer,draw_generator,learning_rate=None):
    """One fresh batch → detached text scores → one student update.

    No repeated optimization of stale reverse rollouts. Invalid/truncated
    responses are excluded and counted. LOO rejects incomplete prompt groups.
    Each accepted complete response has equal sequence weight, not token weight.
    Full forward mass is differentiated; reverse uses only original sample IDs.
    """
    from SFT.distillation.qwen_off_policy_forward_kl.run import user_text
    started=time.perf_counter();accepted=[];reasons=Counter();attempts=truncated=0
    presentations=Counter()
    rollout_seconds=0.;source=student if config.direction=='reverse' else teacher
    source_index=sindex if config.direction=='reverse' else tindex
    input_tokens=0;generated_tokens=0
    for prompt_number in range(config.prompts_per_update):
        row=sampler.next();presentations[row['kind']+'/'+row['budget']]+=1;start=row['assistant_spans'][0]['start'];sprompt=row['input_ids'][:start]
        user=user_text(sindex.tokenizer,sprompt);tprompt=teacher_prompt(tindex.tokenizer,user,row['kind'])
        group=[]
        if len(sprompt)+config.max_new_tokens>student.context or len(tprompt)+config.max_new_tokens>teacher.context:
            attempts+=config.rollouts_per_prompt;reasons['context_ineligible']+=config.rollouts_per_prompt
            continue
        for draw in range(config.rollouts_per_prompt):
            attempts+=1;student.clear();teacher.clear();tick=time.perf_counter()
            rollout=sample_rollout(source,sprompt if config.direction=='reverse' else tprompt,
                source_index.eos_id,config.max_new_tokens,draw_generator)
            rollout_seconds+=time.perf_counter()-tick;generated_tokens+=len(rollout.ids)
            truncated+=int(rollout.truncated)
            # Count actual source input lengths even when a sample is excluded.
            input_tokens+=len(sprompt)+len(rollout.ids) if config.direction=='reverse' else len(tprompt)+len(rollout.ids)
            try:
                sm,tm,metrics=score_response(student,teacher,sindex,tindex,sprompt,tprompt,rollout,config)
                metrics.update(prompt_id=row['example_id'],kind=row['kind'],budget=row['budget'],
                    sampled_response_ids=list(rollout.ids),response_mask=[True]*len(rollout.ids),
                    student_prompt_length=len(sprompt),teacher_prompt_length=len(tprompt),
                    source=config.direction,terminated=not rollout.truncated)
                group.append((prompt_number,row,sprompt,rollout,sm,metrics))
            except InvalidText as exc:reasons[str(exc)]+=1
            finally:student.clear();teacher.clear()
        if config.loo_baseline and len(group)!=config.rollouts_per_prompt:
            reasons['loo_incomplete_group']+=len(group)
        else:accepted.extend(group)
    if not accepted:
        return dict(updated=False,attempts=attempts,truncated=truncated,invalid=dict(reasons),
            source_input_tokens=input_tokens,generated_tokens=generated_tokens,prompt_counts=dict(presentations),rollout_seconds=rollout_seconds),[]
    rewards=torch.tensor([x[-1]['reward'] for x in accepted],device=student.device)
    coefficients=transformed_rewards(rewards,[x[0] for x in accepted],loo=config.loo_baseline,
        clip=config.reward_clip,normalize=config.normalize_rewards)
    # Source lengths are known only after generation. Set LR at the END of
    # this batch's token progress before its optimizer step, not by update count.
    if learning_rate is not None:
        lr=learning_rate(input_tokens)
        for group in optimizer.param_groups:group['lr']=lr
    optimizer.zero_grad(set_to_none=True);surrogate=0.;scoring_seconds=0.
    for i,(_,row,sprompt,rollout,sm,metrics) in enumerate(accepted):
        tick=time.perf_counter()
        if config.direction=='reverse':
            # Original student path is kept even if it was pruned from top K.
            logp=student.path_log_prob(sprompt,rollout.ids[:-1],sindex.eos_id)
            metrics['student_sample_log_prob']=float(logp.detach())
            loss=-coefficients[i].detach()*logp
        else:loss=differentiable_forward_loss(student,sprompt,sm,sindex.eos_id)
        if config.auxiliary_sft_weight:
            ref=row['input_ids'][row['assistant_spans'][0]['start']:-1]
            loss=loss-config.auxiliary_sft_weight*student.path_log_prob(sprompt,ref,sindex.eos_id)/(len(ref)+1)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite sequence surrogate')
        (loss/len(accepted)).backward();surrogate+=float(loss.detach())/len(accepted)
        scoring_seconds+=time.perf_counter()-tick
    norm=torch.nn.utils.clip_grad_norm_(student.model.parameters(),config.grad_clip,error_if_nonfinite=True)
    tick=time.perf_counter();optimizer.step();optimizer_seconds=time.perf_counter()-tick
    student.clear();teacher.clear()
    records=[x[-1] for x in accepted]
    means={key:sum(float(r[key]) for r in records)/len(records) for key in records[0]
        if isinstance(records[0][key],(float,int)) and key not in ('student_prompt_length','teacher_prompt_length')}
    result=dict(updated=True,attempts=attempts,accepted=len(accepted),truncated=truncated,invalid=dict(reasons),
        source_input_tokens=input_tokens,generated_tokens=generated_tokens,prompt_counts=dict(presentations),
        surrogate_loss=surrogate,reward_mean=float(rewards.mean()),reward_std=float(rewards.std(unbiased=False)),
        gradient_norm=float(norm),rollout_seconds=rollout_seconds,
        differentiable_student_seconds=scoring_seconds,optimizer_seconds=optimizer_seconds,
        step_seconds=time.perf_counter()-started,mean=means)
    if student.device.type=='cuda':result['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    if any(p.grad is not None for p in teacher.model.parameters()):raise RuntimeError('Teacher acquired gradients')
    return result,records



@torch.no_grad()
def generation_probe(student,index,rows,max_new_tokens):
    """Free greedy generation before/after training; finite loss is insufficient.

    Probe prompts are TRAIN-only and frozen before consuming training batches.
    This catches gross tag/repetition failures; it is not held-out SQL accuracy.
    """
    from SFT.sql_finetuning.qwen_sft.completion import score_completion
    records=[]
    for row in rows:
        prompt=row['input_ids'][:row['assistant_spans'][0]['start']];ids=[];student.clear()
        for _ in range(min(max_new_tokens,max(0,student.context-len(prompt)))):
            token=int(student.next_log_probs([tuple(prompt)+tuple(ids)])[0].argmax())
            ids.append(token)
            if token==index.eos_id:break
        stopped=bool(ids and ids[-1]==index.eos_id)
        content=ids[:-1] if stopped else ids
        try:text=index.raw_bytes(content).decode('utf8',errors='strict')
        except (InvalidText,UnicodeDecodeError):text=None
        metrics=score_completion(text,row['budget'],row['kind'],'eos' if stopped else 'length',index.tokenizer) if text is not None else {}
        records.append(dict(id=row['example_id'],budget=row['budget'],kind=row['kind'],ids=ids,
            text=text,truncated=not stopped,format_adherent=metrics.get('format_adherent',False),
            length_adherent=metrics.get('length_adherent',False)))
    student.clear();return records


def train_local(config,identity,directory,student_model,teacher_model,sindex,tindex,sampler,commit=lambda:None,stop_tokens=0):
    """Resumable native checkpoint loop using shared optimizer/checkpoint helpers.

    Checkpoint commit is authoritative: history beyond that update is trimmed.
    The draw generator is re-seeded by completed update, so resumed sampling
    continues exactly with the restored prompt sampler and RNG/model state.
    """
    from training.optimizers import build_optimizer
    if stop_tokens and not 0<stop_tokens<=config.total_tokens:
        raise ValueError('Stop must lie within the fixed total token budget')
    target=stop_tokens or config.total_tokens
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if config.total_tokens:
        snapshot=directory/'snapshots'/f'tokens-{target}.pt'
        if snapshot.exists():
            saved=torch.load(snapshot,map_location='cpu',weights_only=True,mmap=True)
            if saved['identity']!=identity:raise ValueError('Snapshot identity changed')
            return dict(checkpoint=str(snapshot),updates=saved['update'],source_input_tokens=saved['tokens'])
    student=CausalScorer(student_model,native=True,context=student_model.config.max_seq_len)
    teacher=CausalScorer(teacher_model,context=teacher_model.config.max_position_embeddings)
    optimizer=build_optimizer(student_model,SimpleNamespace(optimizer='adamw',peak_lr=config.learning_rate,weight_decay=config.weight_decay))
    checkpoint=directory/'latest.pt';history=directory/'history.jsonl';seen=completed=0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        seen,completed=restore(state,student_model,optimizer,sampler,identity)
        del state
    trim_history(history,completed)
    probe_path=directory/'probe-rows.json'
    if probe_path.exists():probe_rows=json.loads(probe_path.read_text())
    else:
        sampler_state=sampler.state_dict();probe_rows=[sampler.next() for _ in range(4)];sampler.load_state_dict(sampler_state)
        probe_path.write_text(json.dumps(probe_rows))
    if not (directory/'generation-initial.json').exists():
        (directory/'generation-initial.json').write_text(json.dumps(generation_probe(student,sindex,probe_rows,config.max_new_tokens)))
        commit()
    while seen<target if config.total_tokens else completed<config.updates:
        step=completed+1
        if not config.total_tokens:
            for group in optimizer.param_groups:group['lr']=config.lr_at(step)
        draw=torch.Generator(device='cpu').manual_seed(config.seed+step)
        metrics,records=update(student,teacher,sindex,tindex,sampler,config,optimizer,draw,
            (lambda count:config.lr_at_tokens(seen+count)) if config.total_tokens else None)
        if not metrics['updated']:
            (directory/'failed-update.json').write_text(json.dumps(metrics,indent=2));commit()
            raise RuntimeError('No valid complete responses; see failed-update.json. No optimizer step taken.')
        seen+=metrics['source_input_tokens'];completed=step
        metrics.update(update=step,optimizer_update=step,max_new_tokens=config.max_new_tokens,source_input_tokens_seen=seen,lr=optimizer.param_groups[0]['lr'])
        # Unique per-update journals retain actual sampled IDs, boundaries and
        # detached likelihood diagnostics for an auditable on-policy objective.
        path=directory/f'rollouts-{step:06d}.json';temporary=path.with_suffix('.writing')
        temporary.write_text(json.dumps(records));temporary.replace(path)
        with history.open('a') as stream:stream.write(json.dumps(metrics)+'\n')
        save_checkpoint(checkpoint,student_model,optimizer,sampler,seen,step,identity,directory.name)
        commit();print(json.dumps(metrics),flush=True)
    (directory/'generation-final.json').write_text(json.dumps(generation_probe(student,sindex,probe_rows,config.max_new_tokens)))
    # Freeze the reviewed token stop so a later continuation cannot overwrite
    # the weights used by asynchronous vLLM evaluation.
    if config.total_tokens:
        snapshot=directory/'snapshots'/f'tokens-{target}.pt';snapshot.parent.mkdir(exist_ok=True)
        if not snapshot.exists():shutil.copyfile(checkpoint,snapshot)
        checkpoint=snapshot
    commit()
    return dict(checkpoint=str(checkpoint),updates=completed,source_input_tokens=seen)
