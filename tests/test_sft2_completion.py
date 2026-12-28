"""Real collator/loss adapter invariants and evaluation aggregation checks."""
from pathlib import Path
import unittest
import torch
from SFT.target_domain_adaptation.worker import CompletionBatch
from SFT.target_domain_adaptation.evaluate import parseable,summarize_groups
from SFT.target_domain_adaptation.analysis import full_population_bounds,paired_changes,matched_sampled


class CompletionTests(unittest.TestCase):
    def test_prompt_padding_and_actual_eos_masks(self):
        a=dict(input_ids=[7,8,9,0],labels=[-100,-100,9,0])
        b=dict(input_ids=[6,5,4,3,0],labels=[-100,-100,-100,3,0])
        batch=CompletionBatch([a,b]);values=batch.model_inputs('sft',torch.device('cpu'))
        self.assertEqual(values['input_ids'].tolist(),[[7,8,9,0,1],[6,5,4,3,0]])
        self.assertEqual(values['labels'].tolist(),[[-100,-100,9,0,-100],[-100,-100,-100,3,0]])
        self.assertEqual(batch.predicted_tokens,4)
        self.assertEqual(batch.non_pad_tokens,9)
        self.assertEqual(values['valid_target_count'],4)

    def test_parseability_requires_one_query_and_ignores_reasoning_sql(self):
        self.assertTrue(parseable('<budget>zero</budget><sql>SELECT 1</sql>'))
        self.assertFalse(parseable('<sql>SELECT 1; SELECT 2</sql>'))
        self.assertFalse(parseable('<sql>DELETE FROM t</sql>'))
        self.assertFalse(parseable('<think>SELECT 1</think>unfinished'))

    def rollout(self,reward):
        return dict(reward=reward,parseable=True,format_adherent=True,length_adherent=True,
                    token_ids=[2,0],thinking_tokens=0,truncated=False,failure_reason='test')

    def test_unavailable_is_not_wrong_and_pass1_is_sample_mean(self):
        groups=[dict(rollouts=[self.rollout(1)]+[self.rollout(0) for _ in range(7)]),
                dict(rollouts=[self.rollout(None) for _ in range(8)])]
        result=summarize_groups(groups)
        self.assertEqual(result['unavailable'],8)
        self.assertEqual(result['eight_sample_groups'],1)
        self.assertEqual(result['pass_at_k'],{'1':.125,'4':.5,'8':1.})
        self.assertEqual(result['mixed_reward_percent'],100)

    def test_evaluation_epoch_is_two_parents_above_metrics(self):
        path=Path('/run/evaluation-2/eval/metrics.json')
        self.assertEqual(int(path.parents[1].name.split('-')[-1]),2)

    def test_missing_reward_bounds_do_not_fabricate_a_binary_outcome(self):
        group=dict(group_id='x',rollouts=[self.rollout(1),self.rollout(None)]+[self.rollout(0) for _ in range(6)])
        result=full_population_bounds([group])
        self.assertEqual(result['unknown_rollouts'],1)
        self.assertEqual(result['pass_at_k_bounds']['1'],[.125,.25])
        self.assertEqual(result['pass_at_k_bounds']['8'],[1.,1.])
        self.assertIsNone(group['rollouts'][1]['reward'])

    def test_paired_changes_expose_forgetting_hidden_by_net_accuracy(self):
        before=[dict(group_id='a',rollouts=[self.rollout(1)]),dict(group_id='b',rollouts=[self.rollout(0)])]
        after=[dict(group_id='a',rollouts=[self.rollout(0)]),dict(group_id='b',rollouts=[self.rollout(1)])]
        result=paired_changes(before,after)
        self.assertEqual(result['correct_to_wrong'],1);self.assertEqual(result['wrong_to_correct'],1)

    def test_sampled_comparison_uses_the_same_fully_scored_prompt_cohort(self):
        complete=dict(group_id='a',rollouts=[self.rollout(1)]+[self.rollout(0) for _ in range(7)])
        missing=dict(group_id='b',rollouts=[self.rollout(None)]+[self.rollout(0) for _ in range(7)])
        other=dict(group_id='b',rollouts=[self.rollout(0) for _ in range(8)])
        result=matched_sampled([complete,other],[complete,missing])
        self.assertEqual(result['groups'],1)
        self.assertEqual(result['pass_at_k']['1'],{'baseline':.125,'sft2':.125})
