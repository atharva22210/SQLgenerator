"""Numerical checks of the actual update path, using a tiny native transformer."""
import copy
import math
import random
import tempfile
import unittest
from pathlib import Path

import torch
from model.transformer_35m import Transformer, TransformerConfig
from training.checkpointing import save_checkpoint, restore_checkpoint
from training.schedules import learning_rate
from RL.infrastructure_selection.part_b_rl_profiling.exp_1e2_grpo_correctness.trainer import (
    GRPOConfig, advantages, objective, update, _inputs, _score)


class GRPOTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = Transformer(TransformerConfig(vocab_size=16, d_model=16, n_heads=2,
                                 n_kv_heads=1, n_layers=1, ffn_dim=32, max_seq_len=16))
        self.ref = copy.deepcopy(self.model).requires_grad_(False)
        self.groups = [dict(ids=[1, 2], answers=[
            dict(ids=[3, 0], old=[-3., -2.], reward=1),
            dict(ids=[4], old=[-3.], reward=0)])]
        self.cfg = GRPOConfig(group_size=2, micro_batch_size=1, grad_accum_steps=2)

    def test_advantages_and_warmup(self):
        a = advantages(torch.tensor([[1.,0.],[1.,1.],[0.,0.]]))
        torch.testing.assert_close(a, torch.tensor([[1.,-1.],[0.,0.],[0.,0.]]))
        self.assertEqual([learning_rate(i,self.cfg) for i in (1,2,3)], [5e-7,1e-6,1e-6])

    def test_directional_clipping_and_reference(self):
        x = torch.tensor([1.5, .5, 1.5, .5]).log().requires_grad_()
        loss, _, mask, kl = objective(x, torch.zeros(4), x.detach()+math.log(2),
                                     torch.tensor([1.,-1.,-1.,1.]), self.cfg)
        self.assertEqual(mask.tolist(), [True,True,False,False])
        torch.testing.assert_close(kl, torch.full((4,), 1-math.log(2)))
        torch.testing.assert_close(loss, torch.tensor([-1.2,.8,1.5,-.5])+.01*kl)

    def test_mask_head_and_accumulation(self):
        rows = [([1,2], a) for a in self.groups[0]['answers']]
        inputs = _inputs(rows, 'cpu')
        self.assertEqual(inputs[1].tolist(), [3,0,4])
        self.assertEqual(inputs[2].tolist(), [[False,True,True],[False,True,False]])
        full = self.model(inputs[0])[0].log_softmax(-1)
        expected = torch.stack([full[0,1,3],full[0,2,0],full[1,1,4]])
        torch.testing.assert_close(_score(self.model, inputs, 1)[0], expected)
        gradients = []
        for size in (1,2):
            model = copy.deepcopy(self.model)
            cfg = GRPOConfig(group_size=2, micro_batch_size=size, grad_accum_steps=2//size)
            metrics = update(model, self.ref, torch.optim.AdamW(model.parameters()), self.groups, cfg, 1)
            gradients.append([p.grad.clone() for p in model.parameters()])
            # Independent length weighting with two different-sized answers.
            ratios = (expected.detach()-torch.tensor([-3.,-2.,-3.])).exp()
            target = (-ratios[:2].clamp(max=1.2).mean()+ratios[2].clamp(min=.8))/2
            self.assertAlmostEqual(metrics['loss'], float(target), places=5)
            self.assertGreater(metrics['raw_gradient_norm'], 0)
        for a,b in zip(*gradients):
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)

    def test_unavailable_stops_before_step(self):
        self.groups[0]['answers'][0]['reward'] = None
        with self.assertRaises(ValueError):
            update(self.model,self.ref,torch.optim.AdamW(self.model.parameters()),self.groups,self.cfg,1)

    def test_checkpoint_next_update(self):
        opt = torch.optim.AdamW(self.model.parameters())
        row = update(self.model,self.ref,opt,self.groups,self.cfg,1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'test.pt'
            save_checkpoint(path,self.model,opt,self.cfg,1,random.Random(42),3,'',Path(d),history=[row])
            state = torch.load(path,weights_only=True)
        restored = copy.deepcopy(self.ref).requires_grad_(True)
        resumed = torch.optim.AdamW(restored.parameters())
        restore_checkpoint(state,restored,resumed,self.cfg,random.Random())
        # Synthetic repeated input isolates optimizer state, independent of sampling.
        for model, optimizer in [(self.model,opt),(restored,resumed)]:
            update(model,self.ref,optimizer,self.groups,self.cfg,2)
        for a,b in zip(self.model.parameters(),restored.parameters()):
            torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_full_accumulation_and_dashboard(self):
        import json
        from RL.infrastructure_selection.part_b_rl_profiling.exp_1e2_grpo_correctness.report import render

        # Repeating the toy groups tests real batch dimensions without a GPU.
        groups = [dict(ids=[1,2], answers=self.groups[0]['answers']*4) for _ in range(64)]
        optimizer = torch.optim.AdamW(self.model.parameters(), weight_decay=0)
        row = update(self.model,self.ref,optimizer,groups,GRPOConfig(),1)
        self.assertEqual((row['generated_tokens'],row['mean_reward'],row['mixed_fraction']), (768,.5,1.))
        self.assertEqual(row['reference_kl'],0.)
        row['input_tokens_per_second'] = 123.
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'history.jsonl').write_text(json.dumps(row))
            render(Path(d))
            self.assertTrue('mean reward' in (Path(d)/'dashboard.html').read_text())

    def test_snapshot_requires_matching_batch_and_keeps_sql_private(self):
        from RL.infrastructure_selection.part_b_rl_profiling.exp_1e2_grpo_correctness.snapshot import BUDGETS, write_snapshot
        groups = [dict(budget=b, answers=[dict(ids=[3, 0], reward=i%2, response='private SQL')
                                          for i in range(8)]) for b in BUDGETS for _ in range(16)]
        row = dict(responses=512, generated_tokens=1024, mean_reward=.5,
                   mixed_fraction=1., all_wrong=0., all_correct=0.)
        row.update({'reward_'+b: .5 for b in BUDGETS})
        with tempfile.TemporaryDirectory() as d:
            page = Path(d)/'dashboard.html'
            write_snapshot(row, groups, page)
            self.assertNotIn('private SQL', page.read_text())
            self.assertNotIn('/*DATA*/', page.read_text())
            groups[0]['answers'][0]['reward'] = 1
            with self.assertRaises(ValueError):
                write_snapshot(row, groups, page)

    def test_length_sort_keeps_advantages_attached_across_questions(self):
        groups = copy.deepcopy(self.groups) + [dict(ids=[2,3], answers=[
            dict(ids=[5], old=[-3.], reward=1),
            dict(ids=[6,7,0], old=[-3.]*3, reward=0)])]
        grads = []
        for bucket in (False, True):
            model = copy.deepcopy(self.model)
            stages = []
            cfg = GRPOConfig(group_size=2, micro_batch_size=2, grad_accum_steps=2, bucket=bucket)
            result = update(model,self.ref,torch.optim.AdamW(model.parameters()),groups,cfg,1,stages.append)
            self.assertEqual(stages.count('Backward'), 2)
            self.assertEqual(stages.count('AdamW'), 1)
            grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
        torch.testing.assert_close(*grads, atol=1e-6, rtol=1e-5)

    def test_skipping_rescore_keeps_optimizer_step_identical(self):
        policies = []
        for monitor in (False, True):
            model = copy.deepcopy(self.model)
            stages = []
            row = update(model,self.ref,torch.optim.AdamW(model.parameters()),self.groups,
                         self.cfg,1,stages.append,monitor=monitor)
            self.assertEqual('Post-update score' in stages, monitor)
            self.assertEqual('update_kl' in row, monitor)
            policies.append(model)
        for a,b in zip(*(m.parameters() for m in policies)):
            torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_unavailable_group_has_no_gradient_or_denominator_weight(self):
        states = []
        for size, excluded in [(2,0),(4,1)]:
            model = copy.deepcopy(self.model)
            cfg = GRPOConfig(micro_batch_size=size, grad_accum_steps=1, group_size=2)
            update(model,self.ref,torch.optim.AdamW(model.parameters()),self.groups,
                   cfg,1,excluded_groups=excluded)
            states.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
        torch.testing.assert_close(*states,atol=0,rtol=0)
