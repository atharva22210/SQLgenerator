import unittest

import torch

from RL.full_cycle.diagnostics import sampled_summary
from RL.full_cycle.gpu import is_oom
from RL.full_cycle.plan import collect_adaptive, reward_state
from RL.infrastructure_selection.part_b_rl_profiling.exp_1e2_grpo_correctness.trainer import _group_credit


class FullCycleTests(unittest.TestCase):
    def test_topups_stop_for_mixed_and_unavailable_groups(self):
        batch = [dict(example=key, seed=seed) for seed, key in enumerate(('mixed','rescued','constant','unresolved'))]
        calls = []

        def sample(groups, n, wave):
            calls.append((n, [r['example'] for r in groups], [r['seed'] for r in groups]))
            for row in groups:
                key = row['example']
                rewards = [0]*n
                if key=='mixed' or (key=='rescued' and wave==2):
                    rewards[-1] = 1
                elif key=='unresolved' and wave==1:
                    rewards[-1] = None
                row['answers'] = [dict(reward=value) for value in rewards]
            return dict(generation_s=1., wait_s=0., verifier_s=0.)

        groups, waves = collect_adaptive(batch, sample, lambda: None)
        self.assertEqual([len(g['answers']) for g in groups], [8,12,16,10])
        self.assertEqual([reward_state(g['answers']) for g in groups],
                         ['mixed','mixed','all_wrong','unresolved'])
        self.assertEqual([w['responses'] for w in waves],[32,6,4,2,2])
        self.assertEqual(len({seed for _,_,seeds in calls for seed in seeds}), sum(len(seeds) for _,_,seeds in calls))

    def test_variable_groups_have_equal_prompt_weight(self):
        scores = torch.tensor([1.,0.]+[0.]*6+[0.]*16)
        advantages, weights, group_means = _group_credit(scores, [8,16], None)
        self.assertAlmostEqual(float(weights[:8].sum()),.5)
        self.assertAlmostEqual(float(weights[8:].sum()),.5)
        self.assertAlmostEqual(float(advantages[:8].mean()),0.,places=6)
        self.assertTrue(torch.equal(advantages[8:],torch.zeros(16)))
        self.assertEqual(group_means.tolist(),[.125,0.])

    def test_sampled_summary_uses_only_complete_reward_vectors(self):
        complete = dict(final_state='mixed',answers=[dict(reward=i==0) for i in range(8)])
        summary = sampled_summary([complete,dict(final_state='unresolved',answers=[])])
        self.assertEqual((summary['groups'],summary['scored'],summary['mixed']),(2,1,1))
        self.assertEqual(summary['pass_rates'],{'1':.125,'4':.5,'8':1.})

    def test_cuda_exhaustion_and_generic_failure_are_distinct(self):
        self.assertTrue(is_oom(RuntimeError('CUDA out of memory'),torch.cuda.OutOfMemoryError))
        self.assertFalse(is_oom(RuntimeError('mysql failed'),torch.cuda.OutOfMemoryError))
