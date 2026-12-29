"""Disjoint, balanced training panels for a bounded ten-update profile."""
import random

from RL.infrastructure_selection.part_a_inference.baseline import BUDGETS


def panels(rows):
    """Yield ten shuffled groups of 64 from train.jsonl with fresh sampling seeds."""
    rng = random.Random(42)
    batches = [[] for _ in range(10)]
    for source, count in [('unused_filtered_gretel', 13), ('shop_sql', 3)]:
        pool = [r for r in rows if r['source'] == source]
        for i, row in enumerate(rng.sample(pool, 40*count)):
            budget = BUDGETS[i%4]
            batch = batches[i//(4*count)]
            batch.append(dict(example=row['example_id'], budget=budget,
                              seed=42+64*(i//(4*count))+len(batch),
                              ids=row['prompt_variants'][budget]['prompt_ids']))
    if len({g['example'] for batch in batches for g in batch}) != 640:
        raise ValueError('Repeated training question')
    for batch in batches:
        rng.shuffle(batch)
    return batches


# The SQL and formatting allowance is shared. The reasoning allowance varies
# by prompt. These are total limits, including tags and EOS.
CAPS = dict(zero=256, low=311, medium=335, high=768)


def verified_groups(groups):
    """Keep intact GRPO groups. Never compare an unknown reward to a real zero."""
    kept = [g for g in groups if all(a['reward'] is not None for a in g['answers'])]
    if not kept:
        raise ValueError('No fully verified questions')
    return kept
