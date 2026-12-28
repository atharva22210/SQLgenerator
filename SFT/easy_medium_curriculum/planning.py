"""Deterministic example sampling and a token-based, resumable learning rate."""
from collections import Counter
import math
import random
from SFT.target_domain_adaptation.planning import keys, plan_hash

SHARES = {'easy': 56, 'medium': 24, 'replay': 20}
BUDGETS = ('zero', 'low', 'medium', 'high')


def learning_rate(tokens, peak=2e-5, total=6_000_000, warmup=180_000):
    """Linear warmup then cosine by additional nonpadding input tokens.

    `tokens` is the planned post-update counter. It includes prompt + completion
    + true EOS, once per presentation across both ranks, and excludes padding.
    Loading a new process at a checkpoint cannot restart the warmup.
    """
    if not 0 < warmup < total:
        raise ValueError('Warmup must be inside the token budget')
    if tokens <= warmup:
        return peak * max(tokens, 0) / warmup
    fraction = min(1., (tokens-warmup)/(total-warmup))
    return peak*.5*(1+math.cos(math.pi*fraction))


def assert_disjoint(splits):
    """A filter preserves original boundaries; independently reject leakage."""
    seen=set()
    for name,rows in splits.items():
        if any(r['difficulty'] not in ('easy','medium') for r in rows):
            raise ValueError('Hard/unknown difficulty in '+name)
        identities={key for r in rows for key in keys(r)}
        if seen & identities:
            raise ValueError('Database/schema/question leakage in '+name)
        seen |= identities


def make_plan(pools, total=6_000_000, interval=500_000, batch_size=16, seed=42):
    """Freeze replacement draws, grouped by token checkpoint boundaries.

    Each shuffled 100-draw block contains exactly 56/24/20 source draws. Replay
    budgets cycle in shuffled four-budget blocks, then sample their own pool.
    Thus every budget survives without claiming 20% replay *tokens*. Whole
    examples and whole optimizer updates are retained; the final update never
    exceeds `total`, and never leaves an empty DDP rank.

    Returns stage -> list of global updates -> (source, row-index) draws, plus
    exact counts. Rank r takes update[r::world_size], without duplicated draws.
    """
    if batch_size < 2 or not all(pools.get(s) for s in SHARES):
        raise ValueError('Empty pool or invalid two-rank global batch')
    by_budget={b:[i for i,r in enumerate(pools['replay']) if r['budget']==b] for b in BUDGETS}
    if not all(by_budget.values()):
        raise ValueError('Replay must retain all four thinking budgets')
    rng=random.Random(seed); sources=[]; budgets=[]; tokens=0; stage=1
    plan={}; source_counts=Counter(); source_tokens=Counter(); repeats=Counter(); budget_counts=Counter()
    while tokens < total:
        update=[]; used=0
        for _ in range(batch_size):
            if not sources:
                sources=[s for s,n in SHARES.items() for _ in range(n)];rng.shuffle(sources)
            source=sources.pop()
            if source=='replay':
                if not budgets:budgets=list(BUDGETS);rng.shuffle(budgets)
                budget=budgets.pop(); index=rng.choice(by_budget[budget])
            else:index=rng.randrange(len(pools[source]))
            length=pools[source][index]['sequence_length']
            if tokens+used+length>total:break
            update.append((source,index));used+=length
        if len(update)<2:break
        plan.setdefault(str(stage),[]).append(update);tokens+=used
        for source,index in update:
            row=pools[source][index];source_counts[source]+=1
            source_tokens[source]+=row['sequence_length'];repeats[source+':'+row['example_id']]+=1
            if source=='replay':budget_counts[row['budget']]+=1
        if tokens>=stage*interval:stage+=1
        if len(update)<batch_size:break
    return plan,dict(input_tokens=tokens,unused_token_allowance=total-tokens,
        source_examples=dict(source_counts),source_input_tokens=dict(source_tokens),
        replay_budget_presentations=dict(budget_counts),presentations=dict(repeats),
        total_updates=sum(len(v) for v in plan.values()))
