"""Replay saved SFT-1 training responses through the existing SQL reward path."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import random
import time
from unittest.mock import patch

import modal

from RL.external_source_profile.final_business.settings import BUDGETS, ROOT
from RL.verifier.launch import image, volume

app = modal.App('sqlgen-1d-reward-replay')


def select(groups):
    """Choose 64 unique training questions without looking at their rewards.

    Each archived question has four budget variants. Assign just one, keeping
    the 13 Gretel / 3 Shop mix per budget used for the A10 benchmark.
    """
    rng = random.Random(42)
    training = {(g['example_id'], g['budget']): g for g in groups if g['split'] == 'train'}
    chosen = []
    for source, count in [('unused_filtered_gretel', 13), ('shop_sql', 3)]:
        ids = sorted({eid for (eid, _), g in training.items() if g['source'] == source})
        for i, eid in enumerate(rng.sample(ids, 4*count)):
            chosen.append(training[eid, BUDGETS[i % 4]])
    rng.shuffle(chosen)
    if len({g['example_id'] for g in chosen}) != 64 or any(len(g['samples']) != 8 for g in chosen):
        raise ValueError('Expected 64 distinct K=8 groups')
    return chosen


def timed(fn, durations):
    """Collect per-call elapsed seconds including rejected queries in worker threads."""
    def measure(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            durations.append(time.perf_counter()-start)
    return measure


def score(engine, groups, size, submit):
    """Submit serial chunks to one warm engine, preserving unavailable rewards."""
    items, expected = [], []
    for group in groups:
        for response in group['samples']:
            items.append(dict(example_id=group['example_id'], rollout_id=str(len(items)),
                              response=response['response']))
            expected.append(response['reward'])
    batches, results = [], []
    start = time.perf_counter()
    for i in range(0, len(items), size):
        before = time.perf_counter()
        results.extend(submit(engine, items[i:i+size], 'train'))
        batches.append(time.perf_counter()-before)
    elapsed = time.perf_counter()-start
    for item, result in zip(items, results, strict=True):
        if any(item[k] != result[k] for k in ('rollout_id', 'example_id')):
            raise ValueError('Reward alignment changed')
    actual = [r['reward'] for r in results]
    return dict(size=size, elapsed=elapsed, batches=batches, rewards=actual,
                mismatches=sum(a != b for a, b in zip(actual, expected, strict=True)),
                statuses=Counter(r['execution_status'] for r in results),
                unavailable=Counter(r['failure_reason'] for r in results if r['reward'] is None))


@app.function(image=image, volumes={'/vol': volume}, cpu=4, memory=8192, timeout=300,
              max_containers=1, retries=0, scaledown_window=2, block_network=True)
def replay():
    """Load only selected fixtures and return timing records without SQL text."""
    from tempfile import TemporaryDirectory
    from RL.external_source_profile.final_business.export import frozen_rows
    from RL.external_source_profile.final_business.profile import guarded_batch
    from RL.verifier import service

    start = time.perf_counter()
    groups = select(g for path in sorted((ROOT/'scored').glob('*.json'))
                    for g in json.loads(path.read_text()))
    ids = {g['example_id'] for g in groups}
    rows = [r for r in frozen_rows(ids) if r['verifier_split'] == 'train']
    if {r['example_id'] for r in rows} != ids:
        raise ValueError('Missing fixtures')
    with TemporaryDirectory() as cache, ExitStack() as stack:
        # Recompute references in scratch space. Never modify the frozen release.
        engine = service.Verifier(rows, cache, service.Limits(workers=4, max_rows=20000))
        stack.callback(engine.close)
        startup = time.perf_counter()-start
        stages = {}
        for owner, key in [(service, 'extract_sql'), (service, 'guard'),
                           (engine, '_retry_execute'), (service, 'equal')]:
            stages[key] = []
            stack.enter_context(patch.object(owner, key, timed(getattr(owner, key), stages[key])))
        runs = [score(engine, groups, size, guarded_batch) for size in (128, 32, 32, 128)]
        return dict(startup=startup, fixtures=len(engine.fixtures), runs=runs,
                    manifest=[(g['example_id'], g['budget']) for g in groups],
                    stages={k: dict(calls=len(v), seconds=sum(v)) for k, v in stages.items()})


@app.local_entrypoint()
def main():
    """Save CPU measurements locally, then print aggregate counters only."""
    result = replay.remote()
    path = Path('artifacts/rl/1d') / f'{time.time_ns()}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    print(path, result['startup'], result['fixtures'], result['stages'])
    for r in result['runs']:
        print(r['size'], r['elapsed'], r['mismatches'], r['statuses'], r['unavailable'])
