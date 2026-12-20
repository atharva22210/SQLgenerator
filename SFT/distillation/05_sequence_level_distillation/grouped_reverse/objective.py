"""Equal-trajectory policy gradients: no hard labels, synthetic EOS or reference KL."""
import math
import torch


def calibrate(raw_reward,budget,statistics,completed,config):
    """Frozen per-BUDGET (not per-kind) TRAIN mean/population std, then clipping.

    A true capped response bypasses teacher scoring and always receives -6.
    Completed UTF-8/scoring failures must raise; they are not called truncations.
    """
    if not completed:return config.truncated_reward
    if not math.isfinite(raw_reward):raise FloatingPointError('Nonfinite completed reward')
    values=statistics[budget]
    z=(raw_reward-values['mean'])/max(values['std'],config.calibration_epsilon)
    return max(-config.reward_clip,min(config.reward_clip,z))


def group_advantages(rewards,config):
    """Return detached [2,4] advantages and per-group population diagnostics.

    Every group has four independently sampled paths from ONE prompt. Never
    center across unrelated prompts. All -6 produces zero PG advantages, while
    the independent failure loss below still supplies gradients.
    """
    if rewards.shape!=(config.prompts_per_update,config.rollouts_per_prompt):
        raise ValueError('Expected exactly two groups of four rewards')
    rewards=rewards.detach()
    mean=rewards.mean(-1,keepdim=True);std=rewards.std(-1,unbiased=False,keepdim=True)
    advantages=(rewards-mean)/std.clamp_min(config.group_std_floor)
    return advantages.detach(),mean.squeeze(-1),std.squeeze(-1)


def trajectory_log_probability(scorer,prompt_ids,response_ids,completed,eos_id):
    """Sum ONLY actual response-token likelihoods, [R] targets at positions P-1..

    Completed IDs already include EOS exactly once. Truncated IDs have no EOS;
    their last sampled ordinary token remains the final target. Nothing is
    appended or fabricated. Empty responses and inconsistent boundaries fail.
    """
    response=tuple(response_ids);prompt=tuple(prompt_ids)
    if not prompt or not response:raise ValueError('Nonempty prompt and response required')
    if completed:
        if response[-1]!=eos_id or eos_id in response[:-1]:raise ValueError('Invalid true EOS boundary')
    elif eos_id in response:raise ValueError('Truncated response contains EOS')
    with scorer.autocast():
        hidden=scorer._hidden(prompt+response[:-1])[len(prompt)-1:]
        targets=torch.tensor(response,device=scorer.device,dtype=torch.long)
        result=hidden.new_zeros((),dtype=torch.float32)
        for start in range(0,len(targets),scorer.head_chunk):
            logits=scorer._head(hidden[start:start+scorer.head_chunk]).float()
            result=result+logits.log_softmax(-1).gather(-1,targets[start:start+scorer.head_chunk,None]).sum()
        return result


def losses(path_log_probs,advantages,failures,config):
    """Average eight sequence SUMs. The binary failure term is never centered.

    For a failed path with A=0, dL/dlogP = +0.5/8: minimizing reduces its
    probability. This remains nonzero even when an entire group fails.
    """
    if path_log_probs.shape!=advantages.shape or failures.shape!=advantages.shape:
        raise ValueError('Log-probs, advantages and failures must have identical shapes')
    pg=-(advantages.detach()*path_log_probs).mean()
    failure=(failures.detach()*path_log_probs).mean()
    return pg+config.failure_coefficient*failure,pg,failure
