"""Reuse original temperature-1 sampling; keep groups and every truncated path."""
from collections import Counter
import torch
from SFT.distillation.sequence_level.objectives import sample_rollout
from SFT.distillation.sequence_level.paths import InvalidText
from SFT.distillation.sequence_level.train import teacher_prompt
from SFT.distillation.qwen_off_policy_forward_kl.run import user_text
from .objective import trajectory_log_probability,calibrate


def eligible_prompt(row,sindex,tindex,student,teacher,config):
    start=row['assistant_spans'][0]['start'];sp=row['input_ids'][:start]
    user=user_text(sindex.tokenizer,sp);tp=teacher_prompt(tindex.tokenizer,user,row['kind'])
    if len(sp)+config.max_new_tokens>student.context or len(tp)+config.max_new_tokens>teacher.context:
        return None
    return dict(row=row,student_prompt=sp,teacher_prompt=tp)


def select_prompts(sampler,sindex,tindex,student,teacher,config):
    """Draw two distinct eligible TRAIN IDs. Context skips are not rollout failures."""
    selected=[];ids=set();excluded=Counter()
    for _ in range(256):
        row=sampler.next()
        if row['example_id'] in ids:excluded['duplicate_prompt']+=1;continue
        prompt=eligible_prompt(row,sindex,tindex,student,teacher,config)
        if prompt is None:excluded['context_ineligible']+=1;continue
        selected.append(prompt);ids.add(row['example_id'])
        if len(selected)==config.prompts_per_update:return selected,dict(excluded)
    raise RuntimeError('Cannot select two distinct context-eligible TRAIN prompts')


def repetition_rate(ids,n=8):
    """Fraction of repeated token n-gram windows; a diagnostic, not a semantic judge."""
    grams=[tuple(ids[i:i+n]) for i in range(max(0,len(ids)-n+1))]
    return (len(grams)-len(set(grams)))/len(grams) if grams else 0.


@torch.no_grad()
def completed_reward(student,teacher,sindex,tindex,prompt,rollout):
    """Original sampled student path versus Qwen's canonical encoding, including real EOS."""
    if rollout.truncated:raise ValueError('Truncations do not enter teacher text scoring')
    if rollout.ids[-1]!=sindex.eos_id:raise ValueError('Completed rollout lacks true EOS')
    # Score the ordinary rendered text, including visible U+FFFD for malformed
    # byte sequences. Keep the ORIGINAL sampled IDs in the student likelihood.
    # This is a text/path surrogate, not an exact byte-marginal KL objective.
    text=sindex.tokenizer.decode(list(rollout.ids[:-1]),skip_special_tokens=False,clean_up_tokenization_spaces=False)
    canonical=tindex.canonical(text.encode('utf8'))
    teacher_lp=teacher.path_log_prob(prompt['teacher_prompt'],canonical,tindex.eos_id)
    student_lp=trajectory_log_probability(student,prompt['student_prompt'],rollout.ids,True,sindex.eos_id)
    return float(teacher_lp-student_lp),float(teacher_lp),float(student_lp)


def collect_group(student,teacher,sindex,tindex,prompt,statistics,config,generator):
    """Four sequential independent draws; the generator is NOT reseeded per draw.

    Native/HF caches are cleared, so distinct histories share no mutable state.
    Infrastructure/scoring exceptions propagate; they never receive -6.
    """
    records=[];row=prompt['row']
    for draw in range(config.rollouts_per_prompt):
        student.clear();teacher.clear()
        rollout=sample_rollout(student,prompt['student_prompt'],sindex.eos_id,config.max_new_tokens,generator)
        completed=not rollout.truncated
        raw=teacher_lp=sample_lp=None
        try:
            if completed:raw,teacher_lp,sample_lp=completed_reward(student,teacher,sindex,tindex,prompt,rollout)
            reward=calibrate(raw,row['budget'],statistics,completed,config)
        except (InvalidText,UnicodeError) as exc:
            raise RuntimeError(f"Completed model response cannot be scored for {row['example_id']}: {exc}") from exc
        finally:student.clear();teacher.clear()
        records.append(dict(prompt_id=row['example_id'],budget=row['budget'],kind=row['kind'],draw=draw,
            response_ids=list(rollout.ids),completed=completed,truncated=not completed,
            raw_reward=raw,calibrated_reward=reward,teacher_log_probability=teacher_lp,
            sampled_student_log_probability=sample_lp,
            response_tokens=len(rollout.ids),response_mask=[True]*len(rollout.ids),
            decoded_text=sindex.tokenizer.decode(list(rollout.ids[:-1] if completed else rollout.ids),skip_special_tokens=False,clean_up_tokenization_spaces=False) if hasattr(sindex,'tokenizer') else None,
            student_prompt_length=len(prompt['student_prompt']),teacher_prompt_length=len(prompt['teacher_prompt']),
            repetition_rate=repetition_rate(rollout.ids[:-1] if completed else rollout.ids)))
        text=records[-1]['decoded_text']
        records[-1]['decode_replacement_count']=text.count('\ufffd') if text is not None else None
    return records
