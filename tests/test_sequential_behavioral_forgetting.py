"""Check paired forgetting denominators, finalized ceilings and prompt identity."""
import unittest
from unittest.mock import Mock, patch
from SFT.sequential_behavioral_forgetting.parity import matched_reference

from SFT.sequential_behavioral_forgetting.protocol import (
    STAGE1, STAGE2, change_budget, stage_probabilities, summarize, forgetting, explicit_abstention)
from SFT.sql_finetuning.qwen_sft.completion import score_completion
from SFT.sql_finetuning.qwen_sft.train import rate, TOTAL


class Words:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class ForgettingTests(unittest.TestCase):
    def test_exact_precision_reference_does_not_waive_unexplained_mismatch(self):
        self.assertEqual(matched_reference([[1,2]],[[1,2]],[[1,3]]),'native_fp32')
        self.assertEqual(matched_reference([[1,3]],[[1,2]],[[1,3]]),'native_bf16_parameters')
        with self.assertRaises(ValueError): matched_reference([[1,4]],[[1,2]],[[1,3]])

    def row(self, key, correct, adherence=True):
        return dict(id=key, kind='sql', budget='zero', correct=correct,
                    joint_success=correct and adherence, length_adherent=adherence,
                    format_adherent=True, thinking_tokens=0)

    def test_paired_losses_are_not_hidden_by_gains(self):
        before = [self.row('a',True), self.row('b',True), self.row('c',False), self.row('d',False)]
        after = [self.row('a',False), self.row('b',True), self.row('c',True), self.row('d',False)]
        result = forgetting(before, after)['sql/zero']
        self.assertEqual(result['drop_pp']['correct'], 0)
        self.assertEqual(result['correct_to_wrong'], 1)
        self.assertEqual(result['wrong_to_correct'], 1)
        self.assertEqual(result['previously_correct_lost_fraction'], .5)

    def test_mismatched_or_duplicate_panels_fail(self):
        with self.assertRaises(ValueError):
            forgetting([self.row('a',True)], [self.row('b',True)])
        with self.assertRaises(ValueError):
            forgetting([self.row('a',True)]*2, [self.row('a',True)]*2)

    def test_zero_baseline_correct_has_no_invented_ratio(self):
        result = forgetting([self.row('a',False)], [self.row('a',False)])
        self.assertIsNone(result['sql/zero']['previously_correct_lost_fraction'])

    def test_joint_success_penalizes_unwanted_reasoning(self):
        result = summarize([self.row('a',True,False)])['sql/zero']
        self.assertEqual(result['correct'], 1)
        self.assertEqual(result['joint_success'], 0)

    def test_only_budget_instruction_changes(self):
        user = 'Thinking budget: low (at most 55 reasoning tokens).\n\nSchema:\nCREATE TABLE t (x INT);\n\nQuestion:\nCount rows.'
        changed = change_budget(user,'high',dict(high=512))
        self.assertEqual(user.split('\n\n',1)[1], changed.split('\n\n',1)[1])
        self.assertTrue(changed.startswith('Thinking budget: high (at most 512'))

    def test_stage_two_never_replays_old_budgets(self):
        self.assertEqual(stage_probabilities(STAGE1), (.95,.05,.5))
        self.assertEqual(stage_probabilities(STAGE2), (1.,0.,0.))

    def test_score_uses_actual_source_ceiling_and_requires_completion(self):
        text = '<budget>low</budget>\n<think>'+'word '*56+'</think>\n<sql>SELECT 1</sql>'
        old = score_completion(text,'low','sql','eos',Words())
        new = score_completion(text,'low','sql','eos',Words(),budget_caps=dict(low=55))
        self.assertTrue(old['length_adherent'])
        self.assertFalse(new['length_adherent'])
        self.assertEqual(new['generated_sql'], 'SELECT 1')
        cut = score_completion(text,'low','sql','length',Words())
        self.assertFalse(cut['length_adherent'])

    def test_abstention_proxy_does_not_accept_arbitrary_prose_or_sql(self):
        self.assertTrue(explicit_abstention('<budget>zero</budget>\nPlease provide the missing schema.'))
        self.assertFalse(explicit_abstention('<budget>zero</budget>\nThe answer is 42.'))
        self.assertFalse(explicit_abstention('<budget>zero</budget>\n<sql>SELECT missing FROM t</sql>'))

    def test_schedule_boundaries_and_continuation(self):
        self.assertEqual(rate(0,1.),0.)
        self.assertAlmostEqual(rate(TOTAL*.03,1.),1.)
        self.assertAlmostEqual(rate(TOTAL,1.),0.)
        self.assertEqual(rate(TOTAL+100,1.),0.)
        self.assertGreater(rate(2_000_000,1.),rate(4_000_000,1.))

    def test_deeply_malformed_prediction_does_not_abort_panel(self):
        from pretraining_experiments.mysql_sft_pilot import judge
        worker = Mock()
        worker.one.return_value = dict(status='accepted')
        fixture = dict(index=0, context='CREATE TABLE t (x INT);', reference='SELECT 1', group='heldout')
        with patch.object(judge, 'Worker', return_value=worker), \
             patch.object(judge, 'execute', return_value=[(1,)]), \
             patch.object(judge, 'validate_sql', side_effect=RecursionError):
            rows = judge.judge_rows([fixture], [dict(index=0, generated_sql='SELECT ((((')])
        self.assertFalse(rows[0]['correct'])
        self.assertEqual(rows[0]['error'], 'prediction_parser_recursion_limit')
        worker.close.assert_called_once()

    def test_parser_internal_error_counts_as_failed_candidate_and_continues(self):
        from pretraining_experiments.mysql_sft_pilot import judge
        worker = Mock()
        worker.one.return_value = dict(status='accepted')
        fixture = dict(index=0, context='CREATE TABLE t (x INT);', reference='SELECT 1', group='heldout')
        with patch.object(judge, 'Worker', return_value=worker), \
             patch.object(judge, 'execute', return_value=[(1,)]), \
             patch.object(judge, 'validate_sql', side_effect=[AttributeError('error_messages'), None]):
            rows = judge.judge_rows([fixture], [dict(index=0, generated_sql='SELECT broken('),
                                                  dict(index=0, generated_sql='SELECT 1')])
        self.assertFalse(rows[0]['correct'])
        self.assertEqual(rows[0]['error'], 'prediction_parser_attribute_error')
        self.assertTrue(rows[1]['correct'])
        worker.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
