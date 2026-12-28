"""Combine independently seeded eight-sample groups without inventing rewards."""
from collections import Counter
from RL.baseline_goldilocks.metrics import pass_at_k


def combine(original, additional):
    """Join the same prompts, preserving raw records and sampling provenance.

    Matching response strings are allowed: independent sampling can produce the
    same SQL. Independence instead requires distinct request seeds/rollout IDs.
    Input lists are not modified; output trajectories retain their original IDs.
    """
    old={g['example_id']:g for g in original};new={g['example_id']:g for g in additional}
    if len(old)!=len(original) or len(new)!=len(additional) or set(old)!=set(new):
        raise ValueError('Prompt membership is duplicated or mismatched')
    joined=[]
    for identity,a in old.items():
        b=new[identity]
        if a['prompt_ids']!=b['prompt_ids'] or a['budget']!=b['budget'] or a['temperature']!=b['temperature']:
            raise ValueError('Prompt or material sampling settings changed')
        if a['seed']==b['seed'] or a['temperature']!=1. or a['budget']!='zero':
            raise ValueError('Need independently seeded temperature-one zero-budget samples')
        if len(a['rollouts'])!=8 or len(b['rollouts'])!=8:
            raise ValueError('Each arm must contain exactly eight trajectories')
        samples=[dict(r,sample_origin=origin) for group,origin in [(a,'cached-eight'),(b,'additional-eight')]
                 for r in group['rollouts']]
        if len({r['rollout_id'] for r in samples})!=16:raise ValueError('Repeated rollout IDs')
        joined.append(dict(a,n=16,original_seed=a['seed'],additional_seed=b['seed'],rollouts=samples))
    return joined


def summarize(groups):
    """Unbiased pass@k plus full-population bounds for unavailable native rewards.

    With16 samples, pass@16 is simply the fraction of questions with at least
    one correct query. A known success determines that outcome even if another
    sample is unavailable; an all-wrong-known group with unknowns stays bounded.
    """
    if not groups or any(len(g['rollouts'])!=16 for g in groups):raise ValueError('Need16 samples per prompt')
    counts=[(sum(r.get('reward')==1 for r in g['rollouts']),
             sum(r.get('reward') not in (0,1) for r in g['rollouts'])) for g in groups]
    complete=[c for c,u in counts if not u];total=len(groups)
    bounds={str(k):dict(lower=sum(pass_at_k(c,16,k) for c,u in counts)/total,
                       upper=sum(pass_at_k(c+u,16,k) for c,u in counts)/total) for k in (1,4,8,16)}
    return dict(groups=total,rollouts=16*total,fully_scored_groups=len(complete),
        unavailable_rollouts=sum(u for c,u in counts),known_success_groups=sum(c>0 for c,u in counts),
        unresolved_pass16_groups=sum(c==0 and u>0 for c,u in counts),
        full_population_pass_at_k_bounds=bounds,
        complete_group_pass_at_k={str(k):sum(pass_at_k(c,16,k) for c in complete)/len(complete)
                                 if complete else None for k in (1,4,8,16)},
        complete_group_correct_histogram={str(i):Counter(complete)[i] for i in range(17)})
