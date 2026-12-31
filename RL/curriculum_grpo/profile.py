"""Persist the SFT-1 difficulty probe and the four analysis checkpoints."""

import json
import shutil

from RL.baseline_goldilocks.common import volume, write_json
from RL.full_cycle.plan import CAPS, INITIAL, collect_adaptive
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.stream import generate


def collect_profile(rows, path, llm, score, check):
    """Score Low training prompts in bounded shards before the first gradient.

    The caller provides SFT-1's sampler, the training judge and a deadline
    check. The saved records contain eight rewards each, never stale gradients.
    """
    records = []
    for start in range(0, len(rows), 64):
        check()
        shard = path.parent / 'profile-shards' / f'{start:04}.json'
        if shard.exists():
            result = json.loads(shard.read_text())
        else:
            # Distinct seeds avoid training on the same draws used for ranking.
            panel = [dict(r, seed=r['seed'] + 50000) for r in rows[start:start+64]]
            def sample(groups, n, wave):
                return generate(llm, groups, 0, score, limit=CAPS, samples=n, wave=wave)
            groups, waves = collect_adaptive(panel, sample, check, maximum=INITIAL)
            result = dict(waves=waves, questions=[
                dict(example=r['example'], budget=r['budget'], seed=r['seed'],
                     answers=[dict(reward=a['reward']) for a in r['answers']]) for r in groups])
            write_json(shard, result)
            volume.commit()
        records.extend(result['questions'])
        print('PROFILE', len(records), flush=True)
    if llm.llm_engine.reset_prefix_cache() is False:
        raise ValueError('Stale profile prefix cache')
    write_json(path, records)
    volume.commit()


def preserve(checkpoint, step):
    """Copy a fully written rolling snapshot before another update can replace it."""
    target = checkpoint.parent / 'checkpoints' / f'update-{step:03}.pt'
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    temporary = target.with_suffix('.tmp')
    shutil.copyfile(checkpoint, temporary)
    if temporary.stat().st_size != checkpoint.stat().st_size:
        raise IOError('Incomplete pass checkpoint')
    temporary.replace(target)
    print('CHECKPOINT', step, target.stat().st_size, flush=True)
