"""Guard against treating relative advantage as absolute SQL correctness."""
import unittest

from SFT.distillation.grouped_reverse_kl.reward_audit import summarize
from SFT.distillation.grouped_reverse_kl.sql_pairs import _category


class AuditTests(unittest.TestCase):
    def test_mixed_and_unsolved_groups(self):
        rows = [dict(group=name, draw=i, correct=name == 'mixed' and i == 0, advantage=value)
                for name in ('mixed', 'unsolved') for i, value in enumerate([.7, .15, -1., .15])]
        stats = summarize(rows)
        self.assertEqual(stats['all_wrong_positive'], 1)
        self.assertEqual(stats['correct_mean_higher'], 1)
        self.assertEqual(stats['mixed_wrong_positive'], 1)
        self.assertEqual(stats['wrong_positive'], 5)
        self.assertEqual(stats['correct_wins'], 3)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

    def test_grouping_with_filter_change_is_multiclause(self):
        self.assertEqual(_category({'group', 'select'}), 'grouping and/or its output')
        self.assertEqual(_category({'group', 'select', 'where'}), 'multiple clauses')
