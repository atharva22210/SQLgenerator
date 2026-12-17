"""Focused invariants for the audit's denominators and hypothetical filtering."""
import unittest

from pretraining_experiments.qwen_sql_teacher.high_budget_audit.run import summarize


class SummaryTests(unittest.TestCase):
    def test_errors_are_separate_and_lengths_follow_matching_ids(self):
        records = [dict(original_group='high', reasoning_tokens=n, comparison=c) for n, c in [
            (80, dict(status='compared', equal=True, both_empty=True)),
            (120, dict(status='compared', equal=False)),
            (200, dict(status='teacher_execution_error', equal=False)),
        ]]
        result = summarize(records)
        self.assertEqual((result['matches'], result['mismatches'], result['errors']), (1, 1, 1))
        self.assertEqual(result['mismatch_percent_of_compared'], 50)
        self.assertAlmostEqual(result['mismatch_percent_of_all'], 100/3)
        self.assertEqual(result['both_empty_matches'], 1)
        self.assertEqual(result['reasoning_tokens']['matches_only']['total'], 80)

    def test_empty_summary_has_no_invented_rate(self):
        result = summarize([])
        self.assertIsNone(result['mismatch_percent_of_compared'])
        self.assertEqual(result['reasoning_tokens']['matches_only'], {'count': 0})
