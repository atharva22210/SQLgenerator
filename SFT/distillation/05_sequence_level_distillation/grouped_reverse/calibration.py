"""Frozen original-SFT TRAIN reward calibration, pooled per thinking budget."""
from collections import Counter
import math
import statistics

BUDGETS=('zero','low','medium','high')


def calibration_statistics(records,config):
    """Population moments of completed raw rewards; censored draws remain documented."""
    result={}
    for budget in BUDGETS:
        rows=[r for r in records if r['budget']==budget]
        rewards=[r['raw_reward'] for r in rows if r['completed']]
        if len(rewards)<config.minimum_calibration_completed:
            raise ValueError(f'Insufficient completed original-SFT calibration draws for {budget}')
        if not all(math.isfinite(x) for x in rewards):raise FloatingPointError('Nonfinite calibration reward')
        result[budget]=dict(mean=statistics.mean(rewards),std=statistics.pstdev(rewards),
            n_completed=len(rewards),n_attempted=len(rows),n_truncated=sum(not r['completed'] for r in rows),
            by_kind=dict(Counter(r['kind'] for r in rows)))
    return result
