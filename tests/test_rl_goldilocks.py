"""Metric correctness matters before interpreting mixed-reward RL potential."""
import unittest
from RL.baseline_goldilocks.metrics import pass_at_k, sample_panel, group_metrics


class GoldilocksTests(unittest.TestCase):
    def test_pass_estimators(self):
        self.assertEqual(pass_at_k(0, 8, 8), 0)
        self.assertEqual(pass_at_k(8, 8, 1), 1)
        self.assertEqual(pass_at_k(1, 8, 1), .125)
        self.assertEqual(pass_at_k(1, 8, 4), .5)
        self.assertEqual(pass_at_k(1, 8, 8), 1)

    def test_sampling_respects_eligibility_and_replacement(self):
        rows = [dict(example_id=d, difficulty=d) for d in ('easy', 'medium', 'hard')]
        panel = sample_panel(rows, {'easy', 'medium', 'hard'}, dict(easy=.55, medium=.30, hard=.15))
        self.assertEqual([sum(r['difficulty'] == d for r in panel) for d in ('easy', 'medium', 'hard')], [141, 77, 38])
        self.assertEqual(len(rows), 3)
        self.assertEqual(panel, sample_panel(rows, {'easy', 'medium', 'hard'}, dict(easy=.55, medium=.30, hard=.15)))

    def test_unavailable_is_not_zero(self):
        def group(rewards, name):
            return dict(example_id=name, rollouts=[dict(reward=r, reasoning_tokens=0, token_ids=[1],
                truncated=False, format_compliant=True, execution_status='unavailable' if r is None else 'matched') for r in rewards])
        result = group_metrics([group([1]*8, 'a'), group([0]*4+[1]*4, 'b'), group([None]*8, 'c')])
        self.assertEqual(result['scored_groups'], 2)
        self.assertEqual(result['unavailable_groups'], 1)
        self.assertEqual(result['mixed_reward_percent'], 50)
        self.assertEqual(result['pass_at_k']['1'], .75)


if __name__ == '__main__':
    unittest.main()
