"""Forward text-mass MLE and sequence-level reverse policy gradients."""
from dataclasses import dataclass
import time
import torch
from .paths import InvalidText,estimate_text_log_probability

@dataclass(frozen=True)
class Rollout:
    ids: tuple  # Original source-model continuation, including EOS if completed.
    truncated: bool

@torch.no_grad()
def sample_rollout(scorer,prompt,eos_id,max_new_tokens,generator=None):
    """Unfiltered temperature-1 sampling from the original model distribution."""
    if len(prompt)+max_new_tokens>scorer.context:
        raise InvalidText('Prompt plus maximum rollout exceeds context')
    ids=[]
    for _ in range(max_new_tokens):
        logp=scorer.next_log_probs([tuple(prompt)+tuple(ids)])[0]
        token=int(torch.multinomial(logp.exp(),1,generator=generator))
        ids.append(token)
        if token==eos_id:return Rollout(tuple(ids),False)
    return Rollout(tuple(ids),True)


def transformed_rewards(rewards,prompt_ids,loo=False,clip=None,normalize=False):
    """Detached coefficients. LOO groups must contain every independent draw.

    The trainer drops a whole prompt group if any rollout is invalid/truncated
    when LOO is enabled, rather than computing a baseline from a censored subset.
    """
    values=rewards.detach().clone()
    if loo:
        for key in set(prompt_ids):
            where=torch.tensor([x==key for x in prompt_ids],device=values.device)
            group=rewards.detach()[where]
            if len(group)<2:raise ValueError('LOO cannot use a single own reward')
            values[where]=group-(group.sum()-group)/(len(group)-1)
    if normalize:
        if values.numel()<2:raise ValueError('Reward normalization requires multiple samples')
        values=(values-values.mean())/values.std(unbiased=False).clamp_min(1e-8)
    if clip is not None:values=values.clamp(-clip,clip)
    return values


def reverse_policy_loss(path_log_probs,rewards,prompt_ids,**options):
    coefficients=transformed_rewards(rewards,prompt_ids,**options)
    return -(coefficients*path_log_probs).mean()


def score_response(student,teacher,sindex,tindex,sprompt,tprompt,rollout,config):
    """Select detached text paths and retain original source IDs for policy loss.

    Forward: teacher draws y, student minimizes -log summed P_student(y).
    Reverse: student draws y, reward is detached teacher mass minus student
    mass. Only the actual sampled student path supplies policy gradients.
    A uses canonical target scoring and actual source path. B searches teacher
    paths only; C searches both. Neither A nor B is claimed to be text-level KL.
    """
    if rollout.truncated:raise InvalidText('max_length_truncated')
    source_index=sindex if config.direction=='reverse' else tindex
    if not rollout.ids or rollout.ids[-1]!=source_index.eos_id:
        raise InvalidText('Missing actual termination')
    content=rollout.ids[:-1];raw=source_index.raw_bytes(content)
    try:text=raw.decode('utf8',errors='strict')
    except UnicodeDecodeError as exc:raise InvalidText('Invalid response UTF-8') from exc
    if text.encode('utf8')!=raw:raise InvalidText('Lossy decoding')
    # Both contexts must fit the actual content. Individual alternative paths
    # are checked by each scorer as well; overflow invalidates this sample.
    started=time.perf_counter()
    with torch.no_grad():
        sm=estimate_text_log_probability(student,sindex,sprompt,raw,
            config.num_paths,config.beam_width,
            [content] if config.direction=='reverse' else [],search=config.mode=='C')
    student_seconds=time.perf_counter()-started;started=time.perf_counter()
    with torch.no_grad():
        tm=estimate_text_log_probability(teacher,tindex,tprompt,raw,
            config.num_paths,config.beam_width,
            [content] if config.direction=='forward' else [],search=config.mode in ('B','C'))
    teacher_seconds=time.perf_counter()-started
    student.clear();teacher.clear()
    reward=tm.log_mass-sm.log_mass
    canonical_reward=tm.canonical_log_probability-(sm.sampled_log_probability if config.direction=='reverse' else sm.canonical_log_probability)
    metrics=dict(reward=reward,approximate_log_ratio=sm.log_mass-tm.log_mass,
        approximate_sequence_kl=(sm.log_mass-tm.log_mass) if config.direction=='reverse' else (tm.log_mass-sm.log_mass),
        source_response_tokens=len(rollout.ids),
        teacher_canonical_log_prob=tm.canonical_log_probability,teacher_log_mass=tm.log_mass,
        student_canonical_log_prob=sm.canonical_log_probability,student_log_mass=sm.log_mass,
        student_sample_log_prob=sm.sampled_log_probability,
        teacher_marginal_gain=tm.log_mass-tm.canonical_log_probability,
        student_marginal_gain=sm.log_mass-sm.canonical_log_probability,
        teacher_paths=len(tm.paths),student_paths=len(sm.paths),
        teacher_discovered_paths=tm.discovered_paths,student_discovered_paths=sm.discovered_paths,
        noncanonical_student_sample=config.direction=='reverse' and tuple(content)!=sindex.canonical(raw),
        reward_sign_changed=(reward>0)!=(canonical_reward>0),
        student_response_tokens=len(sindex.canonical(raw))+1,
        teacher_response_tokens=len(tindex.canonical(raw))+1,response_bytes=len(raw),
        student_scoring_seconds=student_seconds,teacher_scoring_seconds=teacher_seconds)
    return sm,tm,metrics


def differentiable_forward_loss(student,prompt,student_mass,eos_id):
    """Negative logsumexp over selected paths, NOT CE on just canonical IDs.

    Search/ranking is detached; gradients flow through the probabilities of all
    retained paths. This is truncated text-mass MLE on teacher-generated text,
    not exact forward KL of the fully marginalized text distributions.
    """
    logp=torch.stack([student.path_log_prob(prompt,p.ids,eos_id) for p in student_mass.paths])
    return -torch.logsumexp(logp,dim=0)
