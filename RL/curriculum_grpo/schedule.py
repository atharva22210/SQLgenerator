"""Rank remaining training visits, using only evidence available before a pass."""

from collections import defaultdict
import json
import random
from statistics import mean, median

from RL.full_cycle.plan import BUDGETS, INITIAL, SEED

# Rounded per-budget counts. Rows and columns sum to 370. Each budget has
# one extra visit (1,481 = 4*370 + 1), rotated across the four passes.
COUNTS = ((185, 185, 0, 0), (111, 111, 111, 37),
          (55, 55, 130, 130), (19, 19, 129, 203))


def pair(row):
    """Identify one training visit independently of its position or rollout seed."""
    return row['example'], row['budget']


def scores_after(previous, records):
    """Return correct answers per eight by question from the latest pass.

    Each record contains an example ID and eight answer rewards. Multiple
    budgets share a question score. Never convert verifier outages into zeros.
    """
    counts = defaultdict(list)
    for row in records:
        rewards = [a['reward'] for a in row['answers']]
        if len(rewards) != INITIAL or any(r not in (0, 1, None) for r in rewards):
            raise ValueError('Expected eight binary or unresolved judgments')
        if None not in rewards:
            counts[row['example']].append(sum(rewards))
    return {**previous, **{key: mean(values) for key, values in counts.items()}}


def rank_pass(remaining, scores, index):
    """Select one pass from unvisited prompts at zero-based pass index.

    Rebuild bands on the remaining inventory for each budget. A band that
    had 185 of 370 slots used in pass one has only 185 left in pass two.
    This keeps difficulty and thinking budget from moving together.
    """
    rng = random.Random(SEED + index)
    selected = []
    for b, budget in enumerate(BUDGETS):
        pool = [r for r in remaining if r['budget'] == budget]
        rng.shuffle(pool)
        pool.sort(key=lambda r: scores[r['example']], reverse=True)
        start = 0
        for band in range(4):
            # The extra visit goes in an active band, keeping pass one easy.
            extra = b
            size = sum(row[band] for row in COUNTS[index:]) + int(b >= index and band == extra)
            take = COUNTS[index][band] + int(b == index and band == extra)
            chosen = rng.sample(pool[start:start+size], take)
            selected.extend(dict(r, band=band, score=scores[r['example']]) for r in chosen)
            start += size
        if start != len(pool):
            raise ValueError('Unexpected remaining budget inventory')
    rng.shuffle(selected)
    if len(set(map(pair, selected))) != 1481:
        raise ValueError('Expected 1,481 distinct question-budget pairs')
    return selected


def batches(plan, dest, cursor, profile, write):
    """Yield the remaining batches, replaying pass decisions after a restart.

    plan holds the frozen 96 batches. dest stores the profile and completed
    rollout evidence. cursor counts committed optimizer steps. profile runs
    once on SFT-1, and write atomically saves each JSON pass schedule.
    """
    remaining = [r for batch in plan['batches'] for r in batch]
    path = dest / 'profile.json'
    if not path.exists():
        if cursor:
            raise ValueError('Cannot profile with trained weights')
        profile([r for r in remaining if r['budget'] == 'low'], path)
    records = json.loads(path.read_text())
    if sorted(map(pair, records)) != sorted(pair(r) for r in remaining if r['budget'] == 'low'):
        raise ValueError('Profile does not match the Low training panel')
    scores = scores_after({}, records)
    fallback = median(scores.values())
    for row in records:
        scores.setdefault(row['example'], fallback)

    for index in range(4):
        selected = rank_pass(remaining, scores, index)
        used = set(map(pair, selected))
        remaining = [r for r in remaining if pair(r) not in used]
        schedule = [{k: r[k] for k in ('example', 'budget', 'seed', 'score', 'band')} for r in selected]
        path = dest / f'pass-{index+1}.json'
        if path.exists() and json.loads(path.read_text()) != schedule:
            raise ValueError('Saved schedule disagrees with recovered evidence')
        write(path, schedule)
        for offset in range(0, len(selected), 64):
            if index * 24 + offset // 64 >= cursor:
                yield selected[offset:offset+64]
        # The generator resumes here only after the caller has saved the pass.
        if index < 3:
            def completed():
                for step in range(index*24+1, index*24+25):
                    path = dest / 'rollouts' / f'{step:03}.json'
                    rows = json.loads(path.read_text())['questions']
                    start = ((step-1) % 24) * 64
                    if list(map(pair, rows)) != list(map(pair, selected[start:start+64])):
                        raise ValueError('Wrong rollout order during CPU score update')
                    yield from rows
            scores = scores_after(scores, completed())
    if remaining:
        raise ValueError('Incomplete cycle')
