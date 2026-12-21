"""Continue the reviewed 25-update KL pilot without modifying its files."""
import json
import math
from types import SimpleNamespace

import torch

from SFT.distillation.off_policy_kd.checkpoint import restore, save_checkpoint, trim_history
from SFT.distillation.sequence_level.train import generation_probe
from training.optimizers import build_optimizer
from .trainer import one_update, prefix_diagnostics

MILESTONES = (60_000, 100_000, 150_000, 200_000, 250_000)


def crossed(before, after):
    """Return token milestones crossed by one indivisible eight-response update."""
    return [n for n in MILESTONES if before < n <= after]


def collapsed(rows):
    """Pause after three consecutive updates with no EOS in any of 24 paths."""
    return len(rows) >= 3 and all(r['truncated'] == 8 for r in rows[-3:])


def continue_pilot(pilot, directory, identity, config, statistics, student, teacher,
                   reference, sindex, tindex, sampler, commit):
    """Restore pilot or screen state and return final counters and checkpoint path.

    pilot is read-only. directory owns new history and snapshots. identity pins
    the pilot and continuation code. Pass the same config, calibration statistics,
    scorers, vocabulary indices, sampler and volume commit callback as train_loop.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path, history = directory / 'latest.pt', directory / 'history.jsonl'
    optimizer = build_optimizer(student.model, SimpleNamespace(
        optimizer='adamw', peak_lr=config.learning_rate, weight_decay=config.weight_decay))
    fresh = not path.exists()
    state = torch.load(pilot / 'latest.pt' if fresh else path, map_location='cpu', weights_only=True)
    if fresh and (state['update'], state['tokens']) != (25, 39_907):
        raise ValueError('Expected the reviewed KL pilot at update 25')
    seen, step = restore(state, student.model, optimizer, sampler,
                         identity['pilot'] if fresh else identity)
    del state
    probes = json.loads((pilot / 'probe-rows.json').read_text())
    trim_history(history, step)
    rows = [json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
    if collapsed(rows):
        raise RuntimeError('Previous termination collapse requires review')
    while seen < MILESTONES[-1]:
        step += 1
        metrics, records = one_update(student, teacher, reference, sindex, tindex, sampler,
                                      statistics, config, optimizer, step, seen)
        if not all(math.isfinite(metrics[k]) for k in
                   ('loss_total', 'raw_gradient_norm', 'reference_kl_per_token', 'weighted_kl_gradient_norm')):
            raise FloatingPointError('Nonfinite update, retaining previous checkpoint')
        before = seen
        seen += metrics['rollout_associated_input_tokens']
        metrics['rollout_associated_input_tokens_seen'] = seen
        rows.append(metrics)
        (directory / f'rollouts-{step:06d}.json').write_text(json.dumps(records))
        with history.open('a') as stream:
            stream.write(json.dumps(metrics) + '\n')
        # Keep the 2M LR horizon. The 250K boundary only controls when we stop.
        milestones = crossed(before, seen)
        if step % 5 == 0 or milestones:
            (directory / f'diagnostics-{step:06d}.json').write_text(json.dumps(prefix_diagnostics(student, probes)))
        for target in [*(directory / f'tokens-{n}.pt' for n in milestones), path]:
            save_checkpoint(target, student.model, optimizer, sampler, seen, step, identity, directory.name)
        commit()
        print(json.dumps(metrics), flush=True)
        if collapsed(rows):
            raise RuntimeError('All 24 responses truncated across three updates')
    (directory / 'generation-final.json').write_text(json.dumps(
        generation_probe(student, sindex, probes, config.max_new_tokens)))
    commit()
    return dict(checkpoint=str(path), source_input_tokens=seen, updates=step)
