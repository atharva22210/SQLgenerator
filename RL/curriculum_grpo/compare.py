"""Compare a finished curriculum run with SFT-1 and the adaptive cycle."""

from collections import Counter

import numpy as np


BASE = '/rl_experiments/grpo-full-cycle/20261230-115445-dynamic16'


def compare(initial, baseline, current):
    """Compare matched counts, keeping a question's four budgets together.

    The primary interval resamples questions. Its denominator changes with
    the number of initially unsolved pairs drawn in each bootstrap sample.
    """
    if initial.keys() != baseline.keys() or initial.keys() != current.keys():
        raise ValueError('Validation panels differ')
    keys = sorted(initial)
    if any(n != 4 for n in Counter(k[0] for k in keys).values()):
        raise ValueError('Expected four budgets per question')
    values = np.array([[p[k] for k in keys] for p in (initial, baseline, current)], dtype=float)
    ok = np.isfinite(values).all(axis=0)
    start, old, new = values
    hard = ok & (start == 0)
    if not hard.any():
        raise ValueError('No matched unsolved cases')
    delta = (new > 0).astype(int) - (old > 0).astype(int)
    totals = hard.reshape(-1, 4).sum(1)
    wins = (hard * delta).reshape(-1, 4).sum(1)
    draws = np.random.default_rng(42).integers(len(totals), size=(10000, len(totals)))
    denom = totals[draws].sum(1)
    changes = wins[draws].sum(1)[denom > 0] / denom[denom > 0]
    result = dict(excluded=int((~ok).sum()), initial_zero=int(hard.sum()),
                  curriculum_only=int((hard & (delta == 1)).sum()),
                  baseline_only=int((hard & (delta == -1)).sum()),
                  recovery_delta_pp=100 * float(delta[hard].mean()),
                  recovery_interval_pp=np.percentile(100 * changes, [2.5, 97.5]).tolist())
    # Partition by SFT-1 only, so both trained policies face identical cases.
    # Counts, rather than rates alone, show which stratum accounts for the gap.
    result['by_initial_score'] = {}
    for label, mask in [('0/8', hard), ('1–7/8', ok & (start > 0) & (start < 8)),
                        ('8/8', ok & (start == 8))]:
        result['by_initial_score'][label] = dict(cases=int(mask.sum()),
            initial=int(start[mask].sum()), adaptive=int(old[mask].sum()),
            curriculum=int(new[mask].sum()), difference=int((new[mask] - old[mask]).sum()))
    for name, y in [('adaptive', old), ('curriculum', new)]:
        result[name] = dict(recovered=int((y[hard] > 0).sum()), hard_pass1=float(y[hard].mean()/8),
                            lost=int((ok & (start > 0) & (y == 0)).sum()),
                            pass1=float(np.nanmean(y)/8), pass8=float((y[np.isfinite(y)] > 0).mean()),
                            scored=int(np.isfinite(y).sum()))
    return result
