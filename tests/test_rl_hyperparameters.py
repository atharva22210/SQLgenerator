"""Check that a pass covers each question once and the final update has full weight."""
import copy
import unittest
import torch
from RL.hyperparameter_search.plan import CAPS, manifests
from RL.infrastructure_selection.part_b_rl_profiling.exp_1e2_grpo_correctness.trainer import GRPOConfig, update
from model.transformer_35m import Transformer, TransformerConfig


class SearchTests(unittest.TestCase):
    def test_manifest(self):
        def rows(split,n,gretel):
            return [dict(example_id=f'{split}-{i}',verifier_split=split,
                         source='unused_filtered_gretel' if i<gretel else 'shop_sql',
                         prompt_variants={b:dict(prompt_ids=[1]) for b in CAPS}) for i in range(n)]
        train,valid = rows('train',1481,1200),rows('validation',250,167)
        batches,held,key = manifests(train,valid)
        self.assertEqual(key,manifests(train,valid)[2])
        self.assertEqual(list(map(len,batches)),[64]*23+[9])
        self.assertEqual(len({g['example'] for batch in batches for g in batch}),1481)
        self.assertEqual(len({(g['example'],g['budget']) for g in held}),1000)
        valid[0]['example_id'] = train[0]['example_id']
        with self.assertRaises(ValueError):
            manifests(train,valid)

    def test_partial_gradient(self):
        # Make the final group different so overweighting the last eight is visible.
        torch.manual_seed(42)
        ref = Transformer(TransformerConfig(vocab_size=16,d_model=16,n_heads=2,
                          n_kv_heads=1,n_layers=1,ffn_dim=32,max_seq_len=16))
        groups = [dict(ids=[1,2],answers=[dict(ids=[3+i%2],old=[-3.],reward=(i+j//8)%2)
                                           for i in range(8)]) for j in range(9)]
        gradients = []
        for size,steps in [(16,32),(72,1)]:
            model = copy.deepcopy(ref).requires_grad_(True)
            ref.requires_grad_(False)
            cfg = GRPOConfig(micro_batch_size=size,grad_accum_steps=steps)
            metrics = update(model,ref,torch.optim.AdamW(model.parameters()),groups,cfg,24,expected_groups=9)
            self.assertEqual(metrics['generated_tokens'],72)
            gradients.append([p.grad for p in model.parameters()])
        torch.testing.assert_close(*gradients,atol=1e-6,rtol=1e-4)
