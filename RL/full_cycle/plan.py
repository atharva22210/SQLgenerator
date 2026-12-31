"""Freeze all four passes before sampling the first dynamic GRPO group."""

from collections import Counter
from hashlib import sha256
import json
import random

from RL.hyperparameter_search.plan import CAPS, manifests

BUDGETS = tuple(CAPS)
INITIAL = 8
TOP_UP = 2
MAXIMUM = 16
SEED = 42


def cycle_plan(train, validation, *, gretel_only=False):
    """Preserve the sweep's first pass and rotate each example's budget thereafter.

    The inputs are the original frozen train and validation rows. Every
    selected question has one visit per thinking budget, using independent
    rollout seeds each pass. The Gretel-only mode keeps the historical
    relative question order, budget assignments and validation seeds.
    """
    first, held, first_digest = manifests(train, validation, seed=SEED)
    source = 'unused_filtered_gretel'
    lookup = {row['example_id']: row for row in train}
    if gretel_only:
        # Refill batches using the remaining order so a 64-question update
        # still carries the same prompt weight as in the mixed run.
        selected = [row for batch in first for row in batch if row['source'] == source]
        first = [selected[start:start+64] for start in range(0, len(selected), 64)]
    batches = []
    pair_counts = Counter()
    for pass_index in range(len(BUDGETS)):
        for batch in first:
            rotated = []
            for row in batch:
                budget = BUDGETS[(BUDGETS.index(row['budget'])+pass_index)%len(BUDGETS)]
                ids = lookup[row['example']]['prompt_variants'][budget]['prompt_ids']
                if not ids or len(ids)+CAPS[budget]>4096:
                    raise ValueError('Check available generation context')
                pair_counts[row['example'],budget] += 1
                rotated.append(dict(row, ids=ids, budget=budget, seed=row['seed']+pass_index*len(train)))
            batches.append(rotated)
    selected_count = sum(map(len, first))
    if len(pair_counts)!=selected_count*len(BUDGETS) or set(pair_counts.values())!={1}:
        raise ValueError('A training prompt was not visited once under each budget')
    # Balanced, fixed validation slice for the before/after sampled diagnostic.
    rng = random.Random(SEED)
    probe_ids = set()
    for source in sorted({r['source'] for r in validation}):
        ids = sorted(r['example_id'] for r in validation if r['source']==source)
        probe_ids.update(rng.sample(ids,16))
    probe = [dict(row, seed=row['seed']+25000) for row in held if row['example'] in probe_ids]
    if gretel_only:
        held = [row for row in held if row['source'] == source]
        probe = [row for row in probe if row['source'] == source]
    plan_digest = sha256(json.dumps([batches,held,probe,INITIAL,TOP_UP,MAXIMUM], sort_keys=True).encode()).hexdigest()
    return dict(batches=batches, held=held, probe=probe, digest=plan_digest,
                first_digest=first_digest, updates_per_pass=len(first))


def reward_state(answers):
    """Classify complete binary rewards, keeping verifier outages separate."""
    values = {answer['reward'] for answer in answers}
    if None in values:
        return 'unresolved'
    if values == {0,1}:
        return 'mixed'
    if values == {0}:
        return 'all_wrong'
    if values == {1}:
        return 'all_correct'
    raise ValueError('Expected nonempty binary rewards')


def collect_adaptive(batch, sample, check_deadline, *, maximum=MAXIMUM):
    """Add fresh pairs only to fully scored constant groups.

    The sample callable fills the specified wave's answer slots using the
    same model version and returns timings. Once a group is mixed or
    unavailable it takes no more attempts.
    """
    # A cap of eight keeps the same scoring path with no top-up waves.
    if maximum not in (INITIAL, MAXIMUM):
        raise ValueError('Expected fixed-eight or adaptive-sixteen collection')
    groups = [dict(row) for row in batch]
    check_deadline()
    first = sample(groups, INITIAL, 0)
    for group in groups:
        if len(group['answers'])!=INITIAL:
            raise ValueError('Incomplete first rollout wave')
        group['initial_state'] = reward_state(group['answers'])
    waves = [dict(first, wave=0, groups=len(groups), responses=INITIAL*len(groups))]
    for wave in range(1,1+(maximum-INITIAL)//TOP_UP):
        pending = [group for group in groups if reward_state(group['answers']) in ('all_wrong','all_correct')]
        if not pending:
            break
        check_deadline()
        extra = [dict(group, seed=group['seed']+wave*100000) for group in pending]
        stats = sample(extra, TOP_UP, wave)
        for group, generated in zip(pending,extra,strict=True):
            if len(generated['answers']) != TOP_UP or len(group['answers'])+TOP_UP > maximum:
                raise ValueError('Invalid top-up count')
            group['answers'].extend(generated['answers'])
        waves.append(dict(stats, wave=wave, groups=len(extra), responses=TOP_UP*len(extra)))
    return groups,waves
