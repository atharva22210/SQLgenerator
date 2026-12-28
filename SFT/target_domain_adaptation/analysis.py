"""Analysis of saved outcomes only: paired changes and explicit missing rewards."""
import math
import statistics


def pass_probability(correct,n,k):
    return 1. if n-correct<k else 1-math.comb(n-correct,k)/math.comb(n,k)


def full_population_bounds(groups):
    """Bound pass@k over ALL eight-sample groups without fabricating rewards.

    Unavailable is not converted to zero. Lower/upper endpoints assign every
    unknown sample incorrect/correct purely to bound its possible contribution.
    These are missing-outcome bounds, not statistical confidence intervals.
    """
    groups=[g for g in groups if len(g['rollouts'])==8]
    if not groups:return dict(groups=0,pass_at_k_bounds={})
    counts=[(sum(r.get('reward')==1 for r in g['rollouts']),
             sum(r.get('reward') not in (0,1) for r in g['rollouts'])) for g in groups]
    return dict(groups=len(groups),unknown_rollouts=sum(u for _,u in counts),
        pass_at_k_bounds={str(k):[statistics.mean(pass_probability(c,8,k) for c,u in counts),
                                statistics.mean(pass_probability(c+u,8,k) for c,u in counts)] for k in (1,4,8)})


def paired_changes(before,after):
    """Compare greedy predictions on identical group IDs, never net score alone."""
    old={g['group_id']:g for g in before if len(g['rollouts'])==1}
    pairs=[(old[g['group_id']]['rollouts'][0].get('reward'),g['rollouts'][0].get('reward'))
           for g in after if g['group_id'] in old and len(g['rollouts'])==1]
    valid=[(a,b) for a,b in pairs if a in (0,1) and b in (0,1)]
    return dict(groups=len(pairs),scored_pairs=len(valid),unavailable_pairs=len(pairs)-len(valid),
                correct_to_wrong=sum(a==1 and b==0 for a,b in valid),
                wrong_to_correct=sum(a==0 and b==1 for a,b in valid),
                both_correct=sum(a==b==1 for a,b in valid),both_wrong=sum(a==b==0 for a,b in valid))


def matched_sampled(before,after):
    """Report baseline/after pass@k on the same completely scored prompt subset."""
    def valid(g):return len(g['rollouts'])==8 and all(r.get('reward') in (0,1) for r in g['rollouts'])
    left={g['group_id']:g for g in before if valid(g)};right={g['group_id']:g for g in after if valid(g)}
    ids=sorted(set(left)&set(right))
    result=dict(groups=len(ids),pass_at_k={})
    for k in (1,4,8):
        result['pass_at_k'][str(k)]={name:statistics.mean(pass_probability(sum(r['reward'] for r in rows[i]['rollouts']),8,k) for i in ids)
                                    if ids else None for name,rows in [('baseline',left),('sft2',right)]}
    return result
