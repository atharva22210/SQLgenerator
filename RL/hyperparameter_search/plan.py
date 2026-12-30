"""Freeze one train pass and one exhaustive validation manifest for all arms."""
import hashlib
import json
import random
from collections import Counter
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.plan import CAPS

RATES = {'LR1':1e-6, 'LR2':3e-6, 'LR3':1e-5}


def manifests(train, validation, seed=42):
    """Return 24 lists of train prompts, 1,000 evaluation prompts and a digest.

    Train questions get one budget each. Every validation question appears at
    all four budgets. The digest includes prompt tokens, order and seeds.
    """
    rng = random.Random(seed)
    budgets = list(CAPS)
    seen = set()
    for split, rows, counts in [('train',train,(1200,281)),('validation',validation,(167,83))]:
        if Counter(r['source'] for r in rows) != dict(zip(('unused_filtered_gretel','shop_sql'), counts)):
            raise ValueError('Wrong source composition')
        for r in rows:
            if r['verifier_split'] != split or r['example_id'] in seen:
                raise ValueError('Duplicate or cross-split question')
            seen.add(r['example_id'])

    def prompt(row, budget, i):
        ids = row['prompt_variants'][budget]['prompt_ids']
        if not ids or len(ids)+CAPS[budget]>4096:
            raise ValueError('Check available generation context')
        return dict(example=row['example_id'],source=row['source'],budget=budget,ids=ids,seed=seed+i)

    order = rng.sample(train,len(train))
    batches = []
    for start in range(0,len(order),64):
        # Assign 16 of each budget before shuffling within a full batch.
        batch = [prompt(r,budgets[i%4],start+i) for i,r in enumerate(order[start:start+64])]
        rng.shuffle(batch)
        batches.append(batch)
    held = [prompt(r,b,i) for i,r in enumerate(validation) for b in budgets]
    digest = hashlib.sha256(json.dumps([batches,held],sort_keys=True).encode()).hexdigest()
    return batches,held,digest
