"""Estimate how much of the recorded 1F workload two GPUs could overlap."""
import json
from pathlib import Path
from statistics import mean
import sys


def replay(rows):
    """Replay consecutive warm updates with one pending rollout batch at most.

    Each history row contains seconds spent generating, waiting for remaining
    rewards, training, refreshing weights, saving and logging. Hold durations
    fixed and assume zero extra transfer time. Return a finite schedule that
    includes filling and draining the pipeline. These are estimates only.
    """
    if not rows:
        raise ValueError('Need at least one recorded update')
    schedule = []
    start = 0.
    first = rows[0]['optimizer_update']
    for i, row in enumerate(rows):
        step = row['optimizer_update']
        if step != first + i or row['policy_version'] != step - 1:
            raise ValueError('Expected contiguous on-policy source measurements')
        # Verification already overlaps generation. Only its final wait belongs here.
        sampling = row['generation_s'] + row['wait_s']
        elapsed = row['step_s'] + row['logging_s']
        if sampling < 0 or elapsed < sampling:
            raise ValueError('Inconsistent stage times')
        # Start sampling i+1 as training i begins. Before training i+1 we
        # need both that batch's rewards and the previous learner update.
        ready = start + sampling
        train = max(ready, schedule[-1]['finished_s'] if i else 0.)
        schedule.append(dict(update=step, start_s=start, train_s=train,
                             finished_s=train + (elapsed - sampling),
                             sampler_version=step-1 if i == 0 else step-2,
                             learner_version=step-1))
        start = train
    single = mean(r['step_s'] + r['logging_s'] for r in rows)
    split = schedule[-1]['finished_s'] / len(rows)
    return dict(observed_s=single, estimated_async_s=split,
                estimated_speedup=single/split, gpu_seconds_ratio=2*split/single,
                schedule=schedule)


if __name__ == '__main__':
    history = json.loads(Path(sys.argv[1]).read_text())['history']
    if len(history) != 10 or history[0]['optimizer_update'] != 1:
        raise ValueError('Expected the ten-update 1F profile including the cold first step')
    print(json.dumps(replay(history[1:]), indent=2))
