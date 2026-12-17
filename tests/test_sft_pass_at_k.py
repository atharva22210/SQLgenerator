"""Distinguish greedy accuracy, sampled pass@1 and oracle pass@4."""
import unittest
from SFT.sql_finetuning.token_share.evaluate import pass_metrics, compare_attempt
from SFT.sql_finetuning.token_share.decode import sampled_panel_indices


class PassAtKTests(unittest.TestCase):
    def test_four_samples_and_greedy_use_distinct_denominators(self):
        def verdict(correct):
            return dict(correct=correct,status='compared' if correct else 'teacher_execution_error',length_adherent=True)
        rows = [dict(budget='high',greedy=verdict(False),samples=[verdict(c) for c in (True,False,False,False)]),
                dict(budget='high',greedy=verdict(True),samples=[verdict(False) for _ in range(4)])]
        metrics = pass_metrics(rows)['high']
        self.assertEqual(metrics['greedy_accuracy'],.5)
        self.assertEqual(metrics['sampled_pass_at_1'],1/8)
        self.assertEqual(metrics['sampled_pass_at_4'],.5)
        self.assertEqual(metrics['sampled_prompts'],2)

    def test_partial_sample_set_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'exactly four'):
            pass_metrics([dict(budget='low',samples=[{}])])

    def test_sample_panel_requires_complete_frozen_question_pairs(self):
        fixtures = [dict(source_id=str(i),budget=('low','medium','high')[i%3]) for i in range(576)]
        fixtures += [dict(source_id=i,budget='zero') for i in range(576)]
        self.assertEqual(sampled_panel_indices(fixtures),list(range(1152)))
        with self.assertRaisesRegex(ValueError,'complete original/zero'):
            sampled_panel_indices(fixtures[:-1])

    def test_malformed_sample_cannot_abort_remaining_fixture_scores(self):
        from pretraining_experiments.qwen_sql_teacher.execution import execute_pair
        # A real saved sampled answer triggered SQLGlot's internal AttributeError
        # while parsing DATE_SUB. Guarding happens before any database access.
        sql = "SELECT COUNT(*) FROM Cesearch WHERE Department = 'marketing' AND InterviewDate BETWEEN DATE_SUB(C keen-hours, INTERVAL 3 MONTH) AND CURDATE();"
        result = compare_attempt(lambda context,reference,query: execute_pair(None,None,context,reference,query),
            'CREATE TABLE Cesearch (Department VARCHAR(50), InterviewDate DATE);',
            'SELECT COUNT(*) FROM Cesearch;',sql)
        self.assertFalse(result['equal'])
        self.assertTrue(result['status'].startswith('teacher_'))

    def test_unrelated_programming_errors_still_propagate(self):
        def broken(context,reference,query):
            raise AttributeError('unrelated application error')
        with self.assertRaisesRegex(AttributeError,'unrelated application'):
            compare_attempt(broken,'','','')
