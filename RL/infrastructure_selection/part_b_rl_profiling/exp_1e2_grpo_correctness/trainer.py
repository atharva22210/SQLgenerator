"""One synchronous GRPO step from an immutable batch of scored completions."""
from dataclasses import dataclass
import math

import torch

from RL.vllm_rollout_correctness.metrics import example
from training.config import TrainConfig
from training.schedules import learning_rate


@dataclass(frozen=True)
class GRPOConfig(TrainConfig):
    """Use shared checkpoint and schedule settings. Equal LR endpoints disable decay."""
    micro_batch_size: int = 8
    grad_accum_steps: int = 64
    warmup_steps: int = 2
    peak_lr: float = 1e-6
    min_lr: float = 1e-6
    weight_decay: float = 0.
    sql_fraction: float = 1.
    bucket: bool = False
    group_size: int = 8
    beta: float = .01
    epsilon: float = .2


def advantages(rewards):
    """Normalize [questions, K] binary rewards within questions using population SD.

    Constant groups provide zero policy signal but remain in the loss denominator.
    """
    if rewards.ndim != 2 or not ((rewards == 0) | (rewards == 1)).all():
        raise ValueError('Require complete binary rewards')
    centered = rewards - rewards.mean(1, keepdim=True)
    return centered / (rewards.std(1, correction=0, keepdim=True) + 1e-8)


def objective(current, old, reference, advantage, config):
    """Return flat per-token loss, ratio, effective clip mask and sampled KL.

    All vectors follow the same row-major response mask. Only current requires grad.
    A large ratio clips a positive advantage, but not a negative one.
    """
    ratio = (current - old).exp()
    raw = ratio * advantage
    clipped = ratio.clamp(1-config.epsilon, 1+config.epsilon) * advantage
    delta = reference - current
    kl = delta.expm1() - delta
    return -torch.minimum(raw, clipped) + config.beta * kl, ratio, raw > clipped, kl


def _inputs(rows, device):
    # Real EOS and padding both have ID zero. Positions, never token values,
    # decide which labels are scored. Right padding cannot affect earlier states.
    lengths = [len(p)+len(a['ids']) for p, a in rows]
    width = max(lengths)
    batch = [example(p, a['ids'], width-n) for (p, a), n in zip(rows, lengths)]
    x, y, mask = [torch.stack(t).to(device) for t in zip(*batch)]
    return x, y[mask], mask


def _score(model, inputs, chunk, mark=None):
    x, targets, mask = inputs
    selected, entropy = [], []
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
        hidden = model.forward_hidden(x)[mask]
        # Project only answer positions, preserving the native scaled tied head.
        for h, y in zip(hidden.split(chunk), targets.split(chunk), strict=True):
            logp = model._vocabulary_logits(h).float().log_softmax(-1)
            selected.append(logp.gather(1, y[:, None]).squeeze(1))
            if torch.is_grad_enabled():
                if mark:
                    mark("Policy forward")
                detached = logp.detach()
                entropy.append(-(detached.exp()*detached).sum())
                if mark:
                    mark("Entropy")
    return torch.cat(selected), sum(entropy)


def _group_credit(rewards, sizes, fixed_size):
    """Return flat advantages, per-answer weights, and group reward fractions.

    A variable group of 16 answers has the same total loss weight as a group
    of eight. The fixed-group path retains its original answer-mean reduction.
    """
    if fixed_size is not None:
        uniform = rewards.view(-1, fixed_size)
        return advantages(uniform).flatten(), None, uniform.mean(1)
    groups = [part.unsqueeze(0) for part in rewards.split(sizes)]
    credit = torch.cat([advantages(group).flatten() for group in groups])
    counts = torch.tensor(sizes, device=rewards.device)
    weights = (1. / (len(groups) * counts)).repeat_interleave(counts)
    group_rewards = torch.cat([group.mean(1) for group in groups])
    return credit, weights, group_rewards


def update(model, reference, optimizer, groups, config, step, mark=None, *, monitor=True, excluded_groups=0,
           expected_groups=None, max_group_size=None, check_sampler=False):
    """Consume one fresh list of K-answer groups and return JSON-safe diagnostics.

    Set monitor=False to skip the diagnostic rescore and omit its two metrics.
    excluded_groups counts whole K-answer groups withheld by verification.
    Their tokens never enter either loss term. Variable groups use a prompt
    mean so top-ups do not increase a question's weight in the step.
    check_sampler applies the agreement gate before AdamW can change weights.
    expected_groups explicitly allows a short final batch before exclusions.
    Optional mark records the end of each timed stage on the CUDA stream.
    Each group has prompt ids and answers with ids, old sampled logprobs and
    binary reward. Step is one-based. Reference stays at SFT-1 across updates.
    """
    device = next(model.parameters()).device
    if model is reference or any(p.requires_grad for p in reference.parameters()):
        raise ValueError('Expected a separate frozen reference')
    sizes = [len(g['answers']) for g in groups]
    fixed_size = config.group_size if max_group_size is None else None
    rows = [(g['ids'], answer) for g in groups for answer in g['answers']]
    size = config.micro_batch_size
    capacity = size * config.grad_accum_steps
    if fixed_size is not None:
        if any(count != fixed_size for count in sizes):
            raise ValueError('Incomplete group')
        planned = capacity if expected_groups is None else expected_groups * fixed_size
        accounted = len(rows) + excluded_groups * fixed_size == planned
    else:
        if any(not config.group_size <= count <= max_group_size for count in sizes):
            raise ValueError('Group size outside adaptive bounds')
        if expected_groups is None:
            raise ValueError('Adaptive updates require the expected prompt count')
        planned = expected_groups * max_group_size
        accounted = len(groups) + excluded_groups == expected_groups
    if not rows or excluded_groups < 0 or planned > capacity or not accounted:
        raise ValueError('Unexpected accumulation boundary')
    if any(a['reward'] not in (0, 1) or len(a['old']) != len(a['ids']) for _, a in rows):
        raise ValueError('Unavailable reward or misaligned sampler scores')
    rewards = torch.tensor([a['reward'] for _, a in rows], dtype=torch.float32)
    adv, weights, group_rewards = _group_credit(rewards, sizes, fixed_size)
    adv = adv.to(device)
    if weights is not None:
        weights = weights.to(device)
    if config.bucket:
        # Sort only after assigning credit. A microbatch can cross question
        # boundaries, so each answer must carry its original advantage.
        order = sorted(range(len(rows)), key=lambda j: len(rows[j][0])+len(rows[j][1]['ids']))
        rows = [rows[j] for j in order]
        adv = adv[order]
        if weights is not None:
            weights = weights[order]
    lr = learning_rate(step, config)
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    model.eval()  # Disable stochastic layers without disabling autograd.
    reference.eval()
    before, ratios, clips, kls = [], [], [], []
    total_loss = mean_kl = entropy = padded = used = 0
    for i in range(0, len(rows), size):
        part = rows[i:i+size]
        inputs = _inputs(part, device)
        lengths = [len(a['ids']) for _, a in part]
        counts = torch.tensor(lengths, device=device)
        old = torch.tensor([v for _, a in part for v in a['old']], device=device)
        if mark:
            mark("Prepare")
        with torch.no_grad():
            ref, _ = _score(reference, inputs, config.loss_chunk_size)
        if mark:
            mark("Reference")
        current, ent = _score(model, inputs, config.loss_chunk_size, mark)
        if mark:
            mark("Policy forward")
        terms, ratio, clipped, kl = objective(current, old, ref,
            adv[i:i+size].repeat_interleave(counts), config)
        # Average answer tokens before applying the per-answer or per-prompt
        # weight. The complete update denominator spans all microbatches.
        token_reciprocal = counts.repeat_interleave(counts)
        if weights is None:
            loss = (terms / token_reciprocal).sum() / len(rows)
            batch_kl = (kl.detach() / token_reciprocal).sum() / len(rows)
        else:
            token_weight = weights[i:i+size].repeat_interleave(counts) / token_reciprocal
            loss = (terms * token_weight).sum()
            batch_kl = (kl.detach() * token_weight).sum()
        if mark:
            mark("GRPO loss")
        loss.backward()
        if mark:
            mark("Backward")
        total_loss += loss.detach()
        mean_kl += batch_kl
        entropy += ent
        before.append(current.detach())
        ratios.append(ratio.detach())
        clips.append(clipped)
        kls.append(kl.detach())
        padded += inputs[0].numel()
        used += sum(len(p)+len(a['ids'])-1 for p, a in part)
    if mark:
        mark("Bookkeeping")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
    ratio = torch.cat(ratios)
    if not torch.isfinite(ratio).all() or not torch.isfinite(total_loss):
        raise ValueError('Nonfinite objective')
    ratio_mean = float(ratio.mean())
    outside_clip = float(((ratio < 1-config.epsilon) | (ratio > 1+config.epsilon)).float().mean())
    if check_sampler and (abs(ratio_mean-1) > .02 or outside_clip > .05):
        optimizer.zero_grad(set_to_none=True)
        raise ValueError(f'Check sampler agreement: ratio_mean={ratio_mean:.6f}, outside_clip={outside_clip:.6f}')
    if mark:
        mark("Clip and check")
    optimizer.step()
    if mark:
        mark("AdamW")
    # Compare native with native on identical tokens, isolating update movement
    # from BF16 sampler differences. This is a diagnostic, not another update.
    if monitor:
        with torch.no_grad():
            after = [_score(model, _inputs(rows[i:i+size], device), config.loss_chunk_size)[0]
                     for i in range(0, len(rows), size)]
            change = torch.cat(after) - torch.cat(before)
        if mark:
            mark("Post-update score")
    lengths = torch.tensor([len(a['ids']) for _, a in rows], dtype=torch.float32)
    metrics = dict(optimizer_update=step, learning_rate=lr, loss=float(total_loss),
        policy_loss=float(total_loss-config.beta*mean_kl), raw_gradient_norm=float(norm), gradient_clipped=int(norm > config.grad_clip),
        mean_reward=float(group_rewards.mean()), mixed_fraction=float(((group_rewards>0)&(group_rewards<1)).float().mean()),
        all_correct=float((group_rewards==1).float().mean()), all_wrong=float((group_rewards==0).float().mean()),
        generated_tokens=ratio.numel(), input_tokens=used, padding_fraction=1-used/padded,
        entropy_nats=float(entropy/ratio.numel()), reference_kl=float(torch.cat(kls).mean()),
        ratio_mean=ratio_mean, ratio_sd=float(ratio.std(correction=0)),
        ratio_p01=float(ratio.quantile(.01)), ratio_p99=float(ratio.quantile(.99)),
        outside_5pct=float(((ratio-1).abs()>.05).float().mean()),
        outside_clip=outside_clip,
        clip_fraction=float(torch.cat(clips).float().mean()),
        length_mean=float(lengths.mean()), length_p95=float(lengths.quantile(.95)), length_max=int(lengths.max()))
    if monitor:
        metrics.update(update_kl=float((change.expm1()-change).mean()), post_ratio_mean=float(change.exp().mean()))
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ValueError('Nonfinite metrics')
    if mark:
        mark("Metrics")
    return metrics
