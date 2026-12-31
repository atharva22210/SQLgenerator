"""Compare one frozen SFT-1 inference arm with the archived Gretel baseline."""

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import modal

from RL.curriculum_grpo.compare import BASE
from RL.full_cycle.diagnostics import rollout_evidence
from RL.full_cycle.plan import CAPS, INITIAL, cycle_plan, reward_state
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import (
    POOL, initialize, refresh, runtime, volume, write_json,
)
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.stream import generate

APP = modal.App('sqlgen-gretel-temperature-probe')
SOURCE = 'unused_filtered_gretel'
TEMPERATURE = 1.15
BASELINE = Path('artifacts/rl/curriculum_grpo/20261230-215828-curriculum')
OUT = Path('/vol/rl_experiments/gretel-temperature-probe')

if modal.is_local():
    from RL.hyperparameter_search.verifier import Judge, app as judge_app

    APP.include(judge_app)


def pair(row):
    return row['example'], row['budget']


def batches(plan):
    """Return archive-aligned batches grouped by their cache-reset boundary.

    The original 128-pair slice already contains the +25,000 seed offset.
    The rest received that offset when full-panel inference filled the missing
    pairs. Form the original 32-prompt batches before removing Shop questions.
    """
    first = plan['probe']
    seen = {pair(row) for row in first}
    remaining = [dict(row, seed=row['seed'] + 25000)
                 for row in plan['held'] if pair(row) not in seen]
    shards = [first] + [remaining[i:i + 64] for i in range(0, len(remaining), 64)]
    for shard in shards:
        chunks = [shard[i:i + 32] for i in range(0, len(shard), 32)]
        gretel = [[row for row in chunk if row['source'] == SOURCE] for chunk in chunks]
        if any(gretel):
            yield [chunk for chunk in gretel if chunk]


@APP.function(image=runtime, gpu='A10', volumes={'/vol': volume}, timeout=720,
              cpu=(2, 4), memory=16384, retries=0, single_use_containers=True)
def infer(score, run_id, verifier_digest):
    """Generate eight SQL answers per held-out Gretel prompt using frozen weights."""
    started = time.monotonic()
    baseline_dir = Path('/vol' + BASE)
    manifest = json.loads((baseline_dir/'manifest.json').read_text())
    plan = cycle_plan(*(list(map(json.loads, path.read_text().splitlines()))
                        for path in (POOL, POOL.with_name('validation.jsonl'))))
    if plan['first_digest'] != manifest['first_pass'] or verifier_digest != manifest['first_pass']:
        raise ValueError('Frozen prompts differ from the archived baseline or verifier')
    shards = list(batches(plan))
    prompts = [row for shard in shards for batch in shard for row in batch]
    baseline_rows = json.loads((baseline_dir/'probe-000-full.json').read_text())['records']
    expected = {pair(row) for row in baseline_rows if row['source'] == SOURCE}
    if len(prompts) != 668 or {pair(row) for row in prompts} != expected:
        raise ValueError('Higher-temperature panel differs from the 668 archived pairs')

    dest = OUT/run_id
    llm, model = initialize()
    if refresh(llm, model) != 123:
        raise ValueError('Incomplete frozen weight refresh')
    del model
    records = []
    for shard in shards:
        for batch in shard:
            generate(llm, batch, 0, score, limit=CAPS, samples=INITIAL,
                     split='validation', temperature=TEMPERATURE)
            for row in batch:
                row['initial_state'] = reward_state(row['answers'])
            records.extend(rollout_evidence(batch, retain_tokens=True))
        if llm.llm_engine.reset_prefix_cache() is False:
            raise ValueError('Incomplete validation cache reset')
        print('SCORED', len(records), 'of', len(prompts), 'pairs', flush=True)
    receipt = dict(run_id=run_id, pairs=len(records), temperature=TEMPERATURE,
                   draws=INITIAL, first_pass=verifier_digest, elapsed_s=time.monotonic()-started)
    write_json(dest/'rollouts.json', dict(receipt=receipt, records=records))
    volume.commit()
    return receipt


def compare(baseline, candidate):
    """Compare fully judged pairs and resample questions, keeping budgets together."""
    import numpy as np

    def indexed(rows, scores):
        selected = [row for row in rows if row['source'] == SOURCE]
        result = {pair(row): scores(row) for row in selected}
        if len(result) != len(selected) or any(len(rewards) != INITIAL for rewards in result.values()):
            raise ValueError('Expected exactly eight rewards per unique Gretel pair')
        return result

    old = indexed(baseline, lambda row: row['rewards'])
    new = indexed(candidate, lambda row: [answer['reward'] for answer in row['answers']])
    if old.keys() != new.keys():
        raise ValueError('Baseline and candidate pairs differ')
    by_question = defaultdict(lambda: [0, 0])
    summary = dict(pairs=len(old), matched=0, excluded=0, baseline_correct=0,
                   candidate_correct=0, baseline_solved=0, candidate_solved=0, gains=0, losses=0)
    for key, before in old.items():
        after = new[key]
        if None in before or None in after:
            summary['excluded'] += 1
            continue
        before_solved, after_solved = int(any(before)), int(any(after))
        summary['matched'] += 1
        summary['baseline_correct'] += sum(before)
        summary['candidate_correct'] += sum(after)
        summary['baseline_solved'] += before_solved
        summary['candidate_solved'] += after_solved
        summary['gains'] += after_solved > before_solved
        summary['losses'] += before_solved > after_solved
        by_question[key[0]][0] += after_solved - before_solved
        by_question[key[0]][1] += 1
    if not by_question:
        raise ValueError('No matched, fully scored groups')
    question_counts = np.array(list(by_question.values()))
    draws = np.random.default_rng(42).integers(len(question_counts), size=(10000, len(question_counts)))
    sampled_totals = question_counts[draws].sum(axis=1)
    delta = 100*sampled_totals[:, 0]/sampled_totals[:, 1]
    summary['pass8_delta_95_pp'] = np.percentile(delta, [2.5, 97.5]).tolist()
    return summary


@APP.local_entrypoint()
def main(run_id: str = ''):
    """Run one inference job and archive its paired comparison locally."""
    run_id = run_id or datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-sft1'
    if not all(ch.isalnum() or ch == '-' for ch in run_id):
        raise ValueError('Invalid run ID')
    baseline = json.loads((BASELINE/'rechecked/baseline/probe-000-full.json').read_text())
    judge = Judge()
    digest, seconds, _ = judge.ready.remote()
    print('RUN_ID', run_id, 'VERIFIER_READY_SECONDS', round(seconds, 2), flush=True)
    job = infer.spawn(judge.score, run_id, digest)
    print('GPU_CALL', job.object_id, flush=True)
    receipt = job.get()
    remote = str(OUT/run_id/'rollouts.json').removeprefix('/vol')
    payload = b''.join(volume.read_file(remote))
    result = json.loads(payload)
    if result['receipt'] != receipt:
        raise ValueError('Saved rollout receipt differs from the completed job')
    metrics = dict(receipt=receipt, verifier_s=seconds, comparison=compare(baseline, result['records']))
    dest = Path('artifacts/rl/gretel_temperature_probe')/run_id
    dest.mkdir(parents=True, exist_ok=True)
    (dest/'rollouts.json').write_bytes(payload)
    write_json(dest/'comparison.json', metrics)
    print('RESULT', json.dumps(metrics), flush=True)
