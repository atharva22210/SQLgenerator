"""Grouped objective oracles: truncations stay in the batch with no synthetic EOS."""
from types import SimpleNamespace
from unittest.mock import patch
import math
import unittest
import torch
from model.transformer_35m import Transformer,TransformerConfig
from SFT.distillation.sequence_level.models import CausalScorer
from SFT.distillation.sequence_level.objectives import Rollout,sample_rollout
from SFT.distillation.grouped_reverse.config import Config
from SFT.distillation.grouped_reverse.objective import calibrate,group_advantages,trajectory_log_probability,losses
from SFT.distillation.grouped_reverse.rollouts import collect_group,select_prompts
from SFT.distillation.grouped_reverse.calibration import calibration_statistics

class GroupedTests(unittest.TestCase):
    def setUp(self):self.cfg=Config()

    def test_calibration_frozen_per_budget_and_completed_clipping(self):
        stats={'low':dict(mean=-10.,std=2.)};before=repr(stats)
        self.assertEqual(calibrate(-6.,'low',stats,True,self.cfg),2.)
        self.assertEqual(calibrate(100.,'low',stats,True,self.cfg),5.)
        self.assertEqual(calibrate(-100.,'low',stats,True,self.cfg),-5.)
        self.assertEqual(calibrate(None,'low',stats,False,self.cfg),-6.)
        self.assertEqual(repr(stats),before)
        with self.assertRaises(FloatingPointError):calibrate(float('nan'),'low',stats,True,self.cfg)

    def test_population_std_group_isolation_and_detachment(self):
        rewards=torch.tensor([[0.,1.,2.,3.],[-6.,-6.,-6.,-6.]],requires_grad=True)
        a,mean,std=group_advantages(rewards,self.cfg)
        self.assertFalse(a.requires_grad);self.assertFalse(mean.requires_grad)
        torch.testing.assert_close(mean,torch.tensor([1.5,-6.]))
        self.assertAlmostEqual(float(std[0]),math.sqrt(1.25),places=6)
        altered=rewards.detach().clone();altered[1]=torch.tensor([1.,-4.,-6.,2.])
        torch.testing.assert_close(a[0],group_advantages(altered,self.cfg)[0][0])
        torch.testing.assert_close(a[1],torch.zeros(4))

    def test_near_zero_variance_uses_quarter_floor(self):
        r=torch.tensor([[1.,1.,1.,1.],[1.,1.0001,1.,1.0001]],dtype=torch.float64)
        a,means,std=group_advantages(r,self.cfg)
        torch.testing.assert_close(a[0],torch.zeros(4,dtype=torch.float64))
        torch.testing.assert_close(a[1],(r[1]-r[1].mean())/.25)
        self.assertTrue(torch.isfinite(a).all())

    def test_mixed_groups_include_failure_and_equal_trajectory_weight(self):
        rewards=torch.tensor([[2.,-6.,-1.,-6.],[1.,3.,0.,-2.]])
        a,_,_=group_advantages(rewards,self.cfg)
        logp=torch.tensor([[-1.,-100.,-4.,-200.],[-2.,-5.,-3.,-6.]],requires_grad=True)
        f=torch.tensor([[0.,1.,0.,1.],[0.,0.,0.,0.]],requires_grad=True)
        total,pg,failure=losses(logp,a,f,self.cfg);total.backward()
        torch.testing.assert_close(logp.grad,(-a+.5*f.detach())/8)
        self.assertIsNone(f.grad)
        self.assertAlmostEqual(float(failure.detach()),-300/8)
        self.assertAlmostEqual(float(total.detach()),float(pg.detach()+.5*failure.detach()))

    def test_all_truncated_group_has_failure_gradient_even_when_pg_zero(self):
        rewards=torch.full((2,4),-6.,requires_grad=True);a,_,_=group_advantages(rewards,self.cfg)
        logp=torch.full((2,4),-10.,requires_grad=True)
        total,pg,failure=losses(logp,a,torch.ones(2,4),self.cfg);total.backward()
        self.assertEqual(float(pg.detach()),0.)
        torch.testing.assert_close(logp.grad,torch.full((2,4),.5/8))
        self.assertIsNone(rewards.grad)
        # Gradient descent decreases log P(failed paths), never rewards them.
        self.assertTrue(torch.all(logp.detach()-.1*logp.grad<logp.detach()))

    def model(self):
        return Transformer(TransformerConfig(vocab_size=8,d_model=8,n_layers=1,n_heads=2,n_kv_heads=1,ffn_dim=16,max_seq_len=32))

    def test_response_only_probability_no_fabricated_eos_for_truncation(self):
        model=self.model();scorer=CausalScorer(model,native=True,context=32)
        prompt=(1,2);response=(3,4)
        lp=trajectory_log_probability(scorer,prompt,response,False,0)
        logits,_=model(torch.tensor([[1,2,3]]))
        expected=logits[0,1:].log_softmax(-1).gather(-1,torch.tensor([[3],[4]])).sum()
        torch.testing.assert_close(lp,expected)
        completed=trajectory_log_probability(scorer,prompt,response+(0,),True,0)
        torch.testing.assert_close(completed,scorer.path_log_prob(prompt,response,0))
        lp.backward();self.assertIsNotNone(model.token_embedding.weight.grad)
        with self.assertRaises(ValueError):trajectory_log_probability(scorer,prompt,response,True,0)
        with self.assertRaises(ValueError):trajectory_log_probability(scorer,prompt,(3,0),False,0)

    def test_independent_four_draws_share_prompt_not_rng_reseed(self):
        class Source:
            context=32
            def clear(self):pass
            def next_log_probs(self,histories):return [torch.tensor([.3,.35,.35]).log() for _ in histories]
        source=Source();index=SimpleNamespace(eos_id=0)
        prompt=dict(student_prompt=[7],teacher_prompt=[9],row=dict(example_id='one',budget='low',kind='sql'))
        states=[]
        def draw(*args):
            states.append(args[-1].get_state().clone())
            return sample_rollout(*args)
        cfg=Config()
        # Use the normal 1536 cap but small source context via a wrapper that
        # accepts the cap; draws themselves terminate quickly with EOS.
        source.context=4096
        with patch('SFT.distillation.grouped_reverse.rollouts.sample_rollout',side_effect=draw),patch('SFT.distillation.grouped_reverse.rollouts.completed_reward',return_value=(-2.,-5.,-3.)):
            group=collect_group(source,source,index,index,prompt,{'low':dict(mean=0.,std=1.)},cfg,torch.Generator().manual_seed(7))
        self.assertEqual(len(group),4);self.assertEqual({r['prompt_id'] for r in group},{'one'})
        self.assertTrue(all(not torch.equal(states[i],states[i+1]) for i in range(3)))

    def test_context_ineligible_prompts_not_assigned_truncation_reward(self):
        rows=[dict(example_id='same'),dict(example_id='same'),dict(example_id='bad'),dict(example_id='other')]
        class Sampler:
            def next(self):return rows.pop(0)
        def eligible(row,*args):return None if row['example_id']=='bad' else dict(row=row)
        with patch('SFT.distillation.grouped_reverse.rollouts.eligible_prompt',side_effect=eligible):
            prompts,excluded=select_prompts(Sampler(),None,None,None,None,self.cfg)
        self.assertEqual([p['row']['example_id'] for p in prompts],['same','other'])
        self.assertEqual(excluded,dict(duplicate_prompt=1,context_ineligible=1))

    def test_infrastructure_failure_propagates_not_minus_six(self):
        source=SimpleNamespace(clear=lambda:None);index=SimpleNamespace(eos_id=0)
        prompt=dict(student_prompt=[1],teacher_prompt=[1],row=dict(example_id='p',budget='low',kind='sql'))
        with patch('SFT.distillation.grouped_reverse.rollouts.sample_rollout',side_effect=RuntimeError('GPU failed')):
            with self.assertRaisesRegex(RuntimeError,'GPU failed'):
                collect_group(source,source,index,index,prompt,{},self.cfg,torch.Generator())

    def test_calibration_population_statistics_require_original_draw_count(self):
        rows=[]
        for budget in ('zero','low','medium','high'):
            rows.extend(dict(budget=budget,kind='sql',completed=True,raw_reward=float(i)) for i in range(16))
            rows.append(dict(budget=budget,kind='sql',completed=False,raw_reward=None))
        result=calibration_statistics(rows,self.cfg)
        self.assertEqual(result['low']['n_completed'],16);self.assertEqual(result['low']['n_truncated'],1)
        self.assertEqual(result['low']['mean'],7.5)
        self.assertAlmostEqual(result['low']['std'],math.sqrt(21.25))
        with self.assertRaises(ValueError):calibration_statistics(rows[:10],self.cfg)

    def test_actual_accumulation_includes_eight_paths_and_separate_counters(self):
        from SFT.distillation.grouped_reverse.trainer import one_update
        model=self.model();teacher_model=self.model();teacher_model.requires_grad_(False)
        student=CausalScorer(model,native=True,context=32);teacher=CausalScorer(teacher_model,native=True,context=32)
        index=SimpleNamespace(eos_id=0)
        prompts=[dict(student_prompt=[1,2],teacher_prompt=[1],row={}),dict(student_prompt=[1,3],teacher_prompt=[1],row={})]
        reward_values=[[2.,-6.,-1.,-6.],[-6.,-6.,-6.,-6.]]
        groups=[]
        for g in range(2):
            group=[]
            for i,r in enumerate(reward_values[g]):
                failed=r==-6.
                group.append(dict(prompt_id=str(g),budget='low',kind='sql',response_ids=[3,4] if failed else [3,0],
                    completed=not failed,truncated=failed,calibrated_reward=r,raw_reward=None if failed else r,
                    student_prompt_length=2,response_tokens=2,repetition_rate=0.))
            groups.append(group)
        a,_,_=group_advantages(torch.tensor(reward_values),self.cfg)
        lps=[];failures=[]
        for g in range(2):
            for row in groups[g]:
                lps.append(trajectory_log_probability(student,prompts[g]['student_prompt'],row['response_ids'],row['completed'],0))
                failures.append(float(row['truncated']))
        expected=losses(torch.stack(lps).reshape(2,4),a,torch.tensor(failures).reshape(2,4),self.cfg)
        expected_values=[float(x.detach()) for x in expected]
        optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5)
        with patch('SFT.distillation.grouped_reverse.trainer.select_prompts',return_value=(prompts,{})), \
             patch('SFT.distillation.grouped_reverse.trainer.collect_group',side_effect=groups):
            metrics,records=one_update(student,teacher,index,index,None,{},self.cfg,optimizer,1,0)
        self.assertEqual((metrics['unique_prompt_tokens'],metrics['generated_tokens'],metrics['rollout_associated_input_tokens']),(4,16,32))
        self.assertEqual((metrics['completed'],metrics['truncated'],len(records)),(2,6,8))
        self.assertEqual(metrics['all_truncated_groups'],1)
        for key,value in zip(('loss_total','loss_pg','loss_failure'),expected_values):self.assertAlmostEqual(metrics[key],value,places=5)
        self.assertTrue(all(p.grad is None for p in teacher_model.parameters()))

    def test_completed_invalid_utf8_uses_standard_text_without_changing_student_ids(self):
        from SFT.distillation.grouped_reverse.rollouts import completed_reward
        index=SimpleNamespace(eos_id=0,tokenizer=SimpleNamespace(decode=lambda ids,**kwargs:'bad \ufffd text'))
        teacher_index=SimpleNamespace(eos_id=99,canonical=lambda raw:(11,12))
        teacher=SimpleNamespace(path_log_prob=lambda prompt,ids,eos:torch.tensor(-5.))
        prompt=dict(student_prompt=[1],teacher_prompt=[2])
        with patch('SFT.distillation.grouped_reverse.rollouts.trajectory_log_probability',return_value=torch.tensor(-3.)) as student_score:
            reward,tlp,slp=completed_reward(None,teacher,index,teacher_index,prompt,Rollout((7,8,0),False))
        self.assertEqual((reward,tlp,slp),(-2.,-5.,-3.))
        self.assertEqual(student_score.call_args.args[2],(7,8,0))
        self.assertTrue(student_score.call_args.args[3])

    def test_token_schedule_uses_associated_counter_and_fixed_horizon(self):
        self.assertEqual(self.cfg.lr_at(0),0.)
        self.assertAlmostEqual(self.cfg.lr_at(60_000),2e-5)
        self.assertAlmostEqual(self.cfg.lr_at(2_000_000),2e-6)
        with self.assertRaises(ValueError):Config(max_new_tokens=3072)

if __name__=='__main__':unittest.main()
