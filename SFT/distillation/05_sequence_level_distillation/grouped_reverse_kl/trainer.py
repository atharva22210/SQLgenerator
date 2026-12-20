"""Eight-path policy-gradient accumulation plus a frozen SFT reference anchor."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import time
import torch
from SFT.distillation.grouped_reverse.objective import group_advantages
from SFT.distillation.grouped_reverse.rollouts import select_prompts, collect_group
from SFT.distillation.grouped_reverse.trainer import prefix_diagnostics
from SFT.distillation.sequence_level.train import generation_probe
from SFT.distillation.off_policy_kd.checkpoint import save_checkpoint, restore, trim_history
from .objective import response_terms


def one_update(student, teacher, reference, sindex, tindex, sampler, statistics,
               config, optimizer, step, seen):
    """Two prompt groups × four paths; all loss components average eight sums.

    KL is added directly to the loss, outside detached rewards/group statistics.
    A separate gradient accumulator measures the weighted KL contribution before
    clipping. It does not introduce a second optimizer update or reference loss.
    """
    started = time.perf_counter()
    prompts, excluded = select_prompts(sampler, sindex, tindex, student, teacher, config)
    generator = torch.Generator(device='cpu').manual_seed(config.seed + step)
    records = []
    for group, prompt in enumerate(prompts):
        entries = collect_group(student, teacher, sindex, tindex, prompt, statistics, config, generator)
        for row in entries:
            row['group'] = group
        records.extend(entries)
    rollout_seconds = time.perf_counter() - started
    rewards = torch.tensor([r['calibrated_reward'] for r in records], device=student.device).reshape(2, 4)
    advantages, means, stds = group_advantages(rewards, config)
    unique = sum(len(p['student_prompt']) for p in prompts)
    generated = sum(r['response_tokens'] for r in records)
    associated = sum(r['student_prompt_length'] + r['response_tokens'] for r in records)
    assert len(records) == 8 and associated == 4 * unique + generated
    lr = config.lr_at(seen + associated)
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    parameters = [p for p in student.model.parameters() if p.requires_grad]
    kl_gradients = [torch.zeros_like(p) for p in parameters]
    pg_value = failure_value = kl_value = 0.
    for i, row in enumerate(records):
        prompt = prompts[row['group']]['student_prompt']
        logp, kl = response_terms(student, reference, prompt, row['response_ids'], row['completed'], sindex.eos_id)
        advantage = advantages.flatten()[i].detach()
        failure = float(row['truncated'])
        pg = -advantage * logp
        failure_term = failure * logp
        weighted_kl = config.reference_kl_coefficient * kl / 8
        # Retain the graph for the single combined backward below. Accumulate
        # KL gradients first so cross-trajectory cancellation is measured too.
        grads = torch.autograd.grad(weighted_kl, parameters, retain_graph=True, allow_unused=True)
        for accumulator, grad in zip(kl_gradients, grads, strict=True):
            if grad is not None:
                accumulator.add_(grad.detach())
        ((pg + config.failure_coefficient * failure_term) / 8 + weighted_kl).backward()
        pg_value += float(pg.detach()) / 8
        failure_value += float(failure_term.detach()) / 8
        kl_value += float(kl.detach()) / 8
        row.update(advantage=float(advantage), group_reward_mean=float(means[row['group']]),
                   group_reward_std=float(stds[row['group']]), policy_log_probability=float(logp.detach()),
                   failure=failure, reference_kl_sum=float(kl.detach()),
                   reference_kl_per_token=float(kl.detach()) / row['response_tokens'])
    kl_norm = float(torch.stack([g.float().square().sum() for g in kl_gradients]).sum().sqrt())
    policy_norm = float(torch.stack([(p.grad - g).float().square().sum()
                        for p, g in zip(parameters, kl_gradients, strict=True) if p.grad is not None]).sum().sqrt())
    norm = torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    for scorer in (student, teacher, reference):
        scorer.clear()
    by_budget = {}
    for budget in ('zero', 'low', 'medium', 'high'):
        subset = [r for r in records if r['budget'] == budget]
        if subset:
            by_budget[budget] = dict(n=len(subset), completed=sum(r['completed'] for r in subset),
                truncated=sum(r['truncated'] for r in subset),
                mean_tokens=sum(r['response_tokens'] for r in subset) / len(subset),
                repetition_rate=sum(r['repetition_rate'] for r in subset) / len(subset),
                reference_kl_per_token=sum(r['reference_kl_sum'] for r in subset) / sum(r['response_tokens'] for r in subset))
    for name, scorer in [('teacher', teacher), ('reference', reference)]:
        if any(p.grad is not None or p.requires_grad for p in scorer.model.parameters()):
            raise RuntimeError(f'{name} must stay frozen and gradient-free')
    metrics = dict(optimizer_update=step, lr=lr, raw_gradient_norm=float(norm), clipped=bool(norm > config.grad_clip),
        loss_pg=pg_value, loss_failure=failure_value, loss_reference_kl=kl_value,
        weighted_reference_kl=config.reference_kl_coefficient * kl_value,
        loss_total=pg_value + config.failure_coefficient * failure_value + config.reference_kl_coefficient * kl_value,
        failure_coefficient=config.failure_coefficient, reference_kl_coefficient=config.reference_kl_coefficient,
        reference_kl_per_token=kl_value * 8 / generated,
        weighted_kl_gradient_norm=kl_norm, policy_and_failure_gradient_norm=policy_norm,
        frozen_models_gradient_free=True, unique_prompt_tokens=unique, generated_tokens=generated,
        rollout_associated_input_tokens=associated,
        completed=sum(r['completed'] for r in records), truncated=sum(r['truncated'] for r in records),
        excluded_prompts=excluded,
        all_truncated_groups=sum(all(r['truncated'] for r in records if r['group'] == g) for g in range(2)),
        group_means=means.cpu().tolist(), group_stds=stds.cpu().tolist(), advantages=advantages.cpu().tolist(),
        by_budget=by_budget, rollout_and_reward_seconds=rollout_seconds, step_seconds=time.perf_counter()-started)
    if student.device.type == 'cuda':
        metrics['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    return metrics, records


def train_loop(directory, identity, config, statistics, student, teacher, reference,
               sindex, tindex, sampler, max_updates, commit):
    """Original-SFT phase starts; exact own-phase resume, never control weights."""
    from training.optimizers import build_optimizer
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    optimizer = build_optimizer(student.model, SimpleNamespace(optimizer='adamw',
                                peak_lr=config.learning_rate, weight_decay=config.weight_decay))
    path, history = directory / 'latest.pt', directory / 'history.jsonl'
    seen = completed = 0
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        seen, completed = restore(state, student.model, optimizer, sampler, identity)
        del state
    trim_history(history, completed)
    probe_file = directory / 'probe-rows.json'
    if probe_file.exists():
        probes = json.loads(probe_file.read_text())
    else:
        groups = list(sampler.sql.pools) + [[r for r in sampler.abstention if r['budget'] == b]
                                          for b in ('zero', 'low', 'medium')]
        probes = [min(group, key=lambda r: hashlib.sha256(r['example_id'].encode()).hexdigest()) for group in groups]
        probe_file.write_text(json.dumps(probes))
    if not (directory / 'diagnostics-initial.json').exists():
        (directory / 'diagnostics-initial.json').write_text(json.dumps(prefix_diagnostics(student, probes)))
        (directory / 'generation-initial.json').write_text(json.dumps(generation_probe(student, sindex, probes, config.max_new_tokens)))
        commit()
    for step in range(completed + 1, max_updates + 1):
        metrics, records = one_update(student, teacher, reference, sindex, tindex, sampler,
                                     statistics, config, optimizer, step, seen)
        seen += metrics['rollout_associated_input_tokens']
        metrics['rollout_associated_input_tokens_seen'] = seen
        (directory / f'rollouts-{step:06d}.json').write_text(json.dumps(records))
        with history.open('a') as stream:
            stream.write(json.dumps(metrics) + '\n')
        save_checkpoint(path, student.model, optimizer, sampler, seen, step, identity, directory.name)
        if step % 5 == 0 or step == max_updates:
            (directory / f'diagnostics-{step:06d}.json').write_text(json.dumps(prefix_diagnostics(student, probes)))
        commit()
        print(json.dumps(metrics), flush=True)
    (directory / 'generation-final.json').write_text(json.dumps(generation_probe(student, sindex, probes, config.max_new_tokens)))
    commit()
    return dict(checkpoint=str(path), source_input_tokens=seen, updates=max_updates)
