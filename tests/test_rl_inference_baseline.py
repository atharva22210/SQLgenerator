"""Protect the finite-batch sampling and completion-curve invariants."""
import unittest
from collections import Counter

from RL.infrastructure_selection.part_a_inference.baseline import BUDGETS, panel
from RL.infrastructure_selection.part_a_inference.report import completion


class BaselineTest(unittest.TestCase):
    def test_panel(self):
        rows = [dict(example_id=i, source='shop_sql' if i < 20 else 'unused_filtered_gretel',
                     prompt_variants={b: dict(prompt_ids=[i]) for b in BUDGETS})
                for i in range(100)]
        prompts, warm = panel(rows)
        self.assertEqual(panel(rows), (prompts, warm))
        self.assertEqual(len({p['example'] for p in prompts + warm}), 68)
        for budget in BUDGETS:
            self.assertEqual(Counter(p['source'] for p in prompts if p['budget'] == budget),
                             {'shop_sql': 3, 'unused_filtered_gretel': 13})

    def test_simultaneous_finishes_and_missing_tail(self):
        events = [(1, 100, 99), (5, 1, 1)]
        _, ranks = completion(events, 100)
        self.assertEqual((ranks[99], ranks[100]), (1, 5))
        with self.assertRaises(ValueError):
            completion(events[:1], 100)

    def test_scores_change_only_output_request(self):
        from RL.infrastructure_selection.part_a_inference.tuning import settings
        self.assertEqual(settings('scores'), {'scores': [5, 0, 0, 5]})
        self.assertEqual(settings('eager128'), {'scores': [0, 0], 'seqs': 128})

    def test_ordering_is_paired_after_full_warmup(self):
        from RL.infrastructure_selection.part_a_inference.tuning import settings
        eager = settings('final_eager')
        self.assertEqual(settings('final_graph'), eager | {'eager': False})
        for seed in (142, 242, 342):
            orders = [i in eager['long_first'] for i, s in enumerate(eager['panels']) if s == seed]
            self.assertCountEqual(orders, [True, False])

    def test_dashboard_separates_first_batch_and_order(self):
        from RL.infrastructure_selection.part_a_inference.dashboard import VIEWS, groups
        rows = [dict(trial='final_graph', seed=seed, long=order)
                for seed, order in [(42, False), (142, False), (142, True)]]
        self.assertEqual(groups(rows, VIEWS[0]), {'CUDA graphs': [rows[1]]})
        self.assertEqual(groups(rows, VIEWS[2]), {'CUDA graphs': [rows[0]]})
        self.assertEqual(len(groups(rows, VIEWS[1])), 2)

    def test_matched_baseline_excludes_first_use_and_reordering(self):
        from RL.infrastructure_selection.part_a_inference.dashboard import MATCHED, groups
        from RL.infrastructure_selection.part_a_inference.tuning import settings
        rows = []
        for trial in ('matched_baseline', 'final_graph'):
            config = settings(trial)
            for i, seed in enumerate(config['panels']):
                rows.append(dict(trial=trial, seed=seed, long=i in config.get('long_first', [])))
        arms = groups(rows, MATCHED)
        for name in ('Baseline', 'Tuned'):
            self.assertEqual([r['seed'] for r in arms[name]], [142, 242, 342])
            self.assertFalse(any(r['long'] for r in arms[name]))

    def test_hardware_comparison_requires_identical_submission_order(self):
        from RL.infrastructure_selection.part_a_inference.hardware import validate
        from RL.infrastructure_selection.part_a_inference.tuning import settings
        config = settings('matched_baseline')
        runs = [dict(panel_seed=seed, config=config, device='NVIDIA L40S',
                     prompts=[1, 2], scores=5, long_first=False, answers=[None]*512)
                for seed in config['panels']]
        validate('L40S', runs, runs)
        with self.assertRaises(ValueError):
            validate('L4', runs, runs)
        with self.assertRaises(ValueError):
            validate('L40S', runs, runs[:-1]+[dict(runs[-1], prompts=[2, 1])])

    def test_l40s_followup_changes_only_sequence_cap(self):
        from RL.infrastructure_selection.part_a_inference.tuning import settings
        self.assertEqual(settings('matched_128'), settings('matched_baseline') | {'seqs': 128})
