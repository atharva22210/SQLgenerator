"""Prompt-weighted pass@k estimates and Goldilocks group summaries.

Each group has eight independent samples. pass@k uses the unbiased subset
estimator 1-C(8-c,k)/C(8,k), not a best-of-eight number mislabeled pass@1.
"""
from collections import Counter, defaultdict
import math
import random
import statistics


def sample_panel(records, available, mixture, count=256, seed=42):
    """Stratify the requested target shares; draw uniformly with replacement.

    Return new panel dictionaries, leaving dataset rows unchanged. Largest
    remainder rounding makes 256 groups have 141/77/38 difficulty counts for
    the stored 55/30/15 plan. Repeated IDs are independent sampling groups.
    """
    bins = defaultdict(list)
    for row in records:
        if row['example_id'] in available and row.get('context_eligible', True):
            bins[row['difficulty']].append(row)
    if not math.isclose(sum(mixture.values()), 1.):
        raise ValueError('Difficulty probabilities must sum to one')
    counts = {d: int(count*p) for d, p in mixture.items()}
    remaining = count-sum(counts.values())
    for d in sorted(mixture, key=lambda d: (-(count*mixture[d]-counts[d]), d))[:remaining]:
        counts[d] += 1
    rng = random.Random(seed)
    selected = []
    for difficulty, n in counts.items():
        pool = sorted(bins[difficulty], key=lambda r: r['example_id'])
        if n and not pool:
            raise ValueError('No eligible examples for '+difficulty)
        selected.extend(rng.choice(pool) for _ in range(n))
    rng.shuffle(selected)
    return selected


def pass_at_k(correct, n, k):
    """Probability a uniformly selected k-subset includes a correct rollout."""
    if not 0 <= correct <= n or not 1 <= k <= n:
        raise ValueError('Invalid sample counts')
    return 1. if n-correct < k else 1-math.comb(n-correct, k)/math.comb(n, k)


def describe(values):
    values = sorted(values)
    if not values:
        return {'count': 0}
    def quantile(p):
        x = p*(len(values)-1); lo = int(x); hi = math.ceil(x)
        return values[lo]+(x-lo)*(values[hi]-values[lo])
    return dict(count=len(values), mean=statistics.mean(values), median=quantile(.5),
                p90=quantile(.9), p95=quantile(.95), maximum=values[-1])


def group_metrics(groups):
    """Exclude unavailable groups explicitly; unavailable is never reward zero."""
    valid = [g for g in groups if len(g['rollouts']) == 8
             and all(r['reward'] in (0, 1) for r in g['rollouts'])]
    counts = [sum(r['reward'] for r in g['rollouts']) for g in valid]
    histogram = {str(c): counts.count(c) for c in range(9)}
    flat = [r for g in groups for r in g['rollouts']]
    return dict(groups=len(groups), scored_groups=len(valid), unavailable_groups=len(groups)-len(valid),
        unique_prompts=len({g['example_id'] for g in groups}), correct_histogram=histogram,
        mixed_reward_percent=100*sum(0 < c < 8 for c in counts)/len(counts) if counts else None,
        pass_at_k={str(k): statistics.mean(pass_at_k(c, 8, k) for c in counts)
                   if counts else None for k in (1, 4, 8)},
        reasoning_tokens=describe([r['reasoning_tokens'] for r in flat]),
        response_tokens=describe([len(r['token_ids']) for r in flat]),
        truncation_rate=sum(r['truncated'] for r in flat)/len(flat) if flat else None,
        format_compliance_rate=sum(r['format_compliant'] for r in flat)/len(flat) if flat else None,
        execution_status_counts=dict(Counter(r['execution_status'] for r in flat)))


def summarize(groups):
    """Return train/validation totals plus difficulty-specific profiles."""
    result = {}
    for split in ('train', 'validation'):
        selected = [g for g in groups if g['split'] == split]
        result[split] = group_metrics(selected)
        result[split]['by_difficulty'] = {
            d: group_metrics([g for g in selected if g['difficulty'] == d])
            for d in ('easy', 'medium', 'hard')}
    return result
