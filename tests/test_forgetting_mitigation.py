"""Protect adapter identity/merge/resume, replay token shares and probe semantics."""
import copy
import random
import unittest
from types import SimpleNamespace
import torch
from torch import nn

from SFT.catastrophic_forgetting_mitigation import adapters
from SFT.catastrophic_forgetting_mitigation.config import experiments
from SFT.catastrophic_forgetting_mitigation.sampling import ReplaySampler, upgrade_first_epoch_state
from SFT.catastrophic_forgetting_mitigation.probes import segment_labels
from SFT.catastrophic_forgetting_mitigation.diagnostics import relative_probabilities, js_divergence
from SFT.catastrophic_forgetting_mitigation.merging import weighted_weights
from SFT.sequential_behavioral_forgetting.protocol import summarize


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].attention = nn.Module()
        self.blocks[0].attention.q_proj = nn.Linear(8,8,bias=False)
        self.blocks[0].attention.v_proj = nn.Linear(8,8,bias=False)
        self.embedding = nn.Embedding(16,8)

    def forward(self,x):
        a = self.blocks[0].attention
        return a.q_proj(x)+a.v_proj(x)


class MitigationTests(unittest.TestCase):
    def spec(self):
        return dict(targets='qv', rank=2, alpha=4, stabilized=False)

    def test_zero_initialization_preserves_backbone_and_only_factors_train(self):
        model = Toy()
        x = torch.randn(2,3,8)
        before = model(x).detach()
        adapters.attach(model,self.spec())
        torch.testing.assert_close(model(x),before,rtol=0,atol=0)
        self.assertTrue(all(name.endswith(('.A','.B')) for name,p in model.named_parameters() if p.requires_grad))

    def test_dense_merge_and_resume_do_not_double_apply_adapter(self):
        torch.manual_seed(7)
        original = Toy()
        base = copy.deepcopy(original.state_dict())
        model = copy.deepcopy(original)
        adapters.attach(model,self.spec())
        opt = adapters.optimizer(model,1e-3,8.)
        x = torch.randn(2,3,8)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            model(x).square().mean().backward()
            opt.step()
        merged = Toy()
        merged.load_state_dict(adapters.dense_state(model))
        torch.testing.assert_close(merged(x),model(x),rtol=1e-5,atol=1e-6)
        resumed = Toy()
        resumed.load_state_dict(base)
        adapters.attach(resumed,self.spec())
        adapters.restore_adapters(resumed,adapters.adapter_state(model))
        resumed_opt = adapters.optimizer(resumed,1e-3,8.)
        # Disk resume owns independent momentum tensors; state_dict alone
        # exposes live tensors and would make these two optimizers alias.
        resumed_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
        for current,optimizer in [(model,opt),(resumed,resumed_opt)]:
            optimizer.zero_grad(set_to_none=True)
            current(x).square().mean().backward()
            optimizer.step()
        torch.testing.assert_close(model(x),resumed(x),rtol=0,atol=0)
        self.assertEqual(resumed_opt.param_groups[1]['lr_scale'],8.)

    def sampler(self):
        def row(name,length,budget):
            return dict(example_id=name,source_id=name,sequence_length=length,budget=budget,kind='sql')
        high = [row(f'h{i}',1000,'high') for i in range(5)]
        low = [row('l',100,'low')]
        direct = dict(z=row('z',50,'zero'))
        abstention = {('abstention',b):dict(a=row('a'+b,80,b)) for b in ('zero','low')}
        # All variants share the anchor identity used by the real abstention pool.
        return ReplaySampler(dict(high=.85,old=.15,pretrain=0.),high,low,direct,abstention)

    def test_replay_shares_are_tokens_and_resume_is_exact(self):
        sampler = self.sampler()
        for _ in range(1500): sampler.next()
        self.assertAlmostEqual(sampler.tokens['old']/sum(sampler.tokens.values()),.15,delta=.003)
        state = copy.deepcopy(sampler.state_dict())
        expected = [sampler.next()['example_id'] for _ in range(100)]
        resumed = self.sampler()
        resumed.load_state_dict(state)
        self.assertEqual(expected,[resumed.next()['example_id'] for _ in range(100)])

    def test_high_order_matches_naive_trainer_across_epoch_reshuffles(self):
        sampler=self.sampler()
        sampler.spec=dict(high=1.,old=0.,pretrain=0.)
        rng=random.Random(42)
        order=list(range(5))
        rng.shuffle(order)
        cursor=0
        expected=[]
        for _ in range(100):
            rng.random()
            rng.random()
            if cursor==len(order):
                rng.shuffle(order)
                cursor=0
            expected.append('h'+str(order[cursor]))
            cursor+=1
        self.assertEqual(expected,[sampler.next()['example_id'] for _ in range(100)])

    def test_first_epoch_rng_migration_preserves_weights_example_history(self):
        reference=self.sampler()
        reference.spec=dict(high=1.,old=0.,pretrain=0.)
        for _ in range(3): reference.next()
        legacy=copy.deepcopy(reference.state_dict())
        legacy.pop('recipe')
        rng=random.Random(42)
        order=list(range(5))
        rng.shuffle(order)
        legacy['rngs']['high']=rng.getstate()
        migrated=self.sampler()
        migrated.spec=dict(high=1.,old=0.,pretrain=0.)
        migrated.load_state_dict(legacy)
        self.assertEqual([reference.next()['example_id'] for _ in range(100)],
                         [migrated.next()['example_id'] for _ in range(100)])
        legacy['order']=list(reversed(legacy['order']))
        with self.assertRaises(ValueError): upgrade_first_epoch_state(legacy)

    def test_probe_token_crossing_boundary_counts_as_format(self):
        text='<sql>SELECT</sql>'
        self.assertEqual(segment_labels(text,[(0,5),(5,11),(10,13)]),['format','sql','format'])

    def test_marker_sensitivity_is_zero_for_identical_distributions(self):
        a=relative_probabilities(dict(zero=-1000.,low=-1001.,high=-999.))
        self.assertAlmostEqual(sum(a.values()),1.)
        self.assertAlmostEqual(js_divergence([a,a,a]),0.)
        self.assertGreater(js_divergence([dict(zero=1.,low=0.,high=0.),dict(zero=0.,low=1.,high=0.)]),0.)

    def test_run_matrix_and_rs_scaling_are_explicit(self):
        runs=experiments()
        self.assertEqual(len(runs),9)
        self.assertTrue(all(abs(r['high']+r['old']+r['pretrain']-1)<1e-12 for r in runs))
        standard=adapters.LoRALinear(nn.Linear(64,64),64,32,False)
        stabilized=adapters.LoRALinear(nn.Linear(64,64),64,32,True)
        self.assertEqual(standard.scale,.5)
        self.assertEqual(stabilized.scale,4.)

    def test_weight_merging_is_dense_and_checks_compatibility(self):
        left=dict(model_config=dict(width=2),model=dict(w=torch.tensor([[1.,2.]])))
        right=dict(model_config=dict(width=2),model=dict(w=torch.tensor([[5.,6.]])))
        torch.testing.assert_close(weighted_weights([left,right],[.75,.25])['w'],torch.tensor([[2.,3.]]))
        with self.assertRaises(ValueError):
            weighted_weights([left,dict(right,model_config=dict(width=3))],[.5,.5])

    def test_strict_success_rescores_historical_wrong_budget_marker(self):
        row=dict(id='x',kind='sql',budget='high',correct=True,length_adherent=True,
                 format_adherent=False,joint_success=True,thinking_tokens=20)
        result=summarize([row])['sql/high']
        self.assertEqual(result['joint_success'],1.)
        self.assertEqual(result['strict_success'],0.)


if __name__=='__main__': unittest.main()
