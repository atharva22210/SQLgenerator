"""Invariants for saved-response profiling without a running database."""
import unittest
from collections import Counter

from RL.infrastructure_selection.part_b_rl_profiling.exp_1d_reward_throughput.replay import BUDGETS, score, select


class RewardReplayTest(unittest.TestCase):
    def test_train_only_one_variant_per_question(self):
        groups = [dict(example_id=str(i), source='shop_sql' if i < 20 else 'unused_filtered_gretel',
                       budget=b, split='train', samples=[{}]*8)
                  for i in range(100) for b in BUDGETS]
        chosen = select(groups + [dict(split='validation')])
        self.assertEqual(chosen, select(reversed(groups)))
        self.assertEqual(len({g['example_id'] for g in chosen}), 64)
        for budget in BUDGETS:
            self.assertEqual(Counter(g['source'] for g in chosen if g['budget'] == budget),
                             dict(shop_sql=3, unused_filtered_gretel=13))

    def test_unavailable_is_distinct_from_zero_and_order_matters(self):
        groups = [dict(example_id='q', samples=[dict(response='x', reward=r) for r in (0, None)])]

        def submit(engine, items, split):
            return [dict(item, reward=None, execution_status='unavailable', failure_reason='test')
                    for item in items]

        result = score(None, groups, 2, submit)
        self.assertEqual(result['mismatches'], 1)
        self.assertEqual(result['rewards'], [None, None])
        with self.assertRaises(ValueError):
            score(None, groups, 2, lambda *args: submit(*args)[::-1])

    def test_overlap_carries_unfinished_work_forward(self):
        from RL.infrastructure_selection.part_b_rl_profiling.exp_1d_reward_throughput.reward_report import remaining
        self.assertEqual(remaining([1, 2, 3, 4], 2, [3, 2]), 3)
        self.assertEqual(remaining([1, 2, 3, 4], 2, [1, 2]), 2)
