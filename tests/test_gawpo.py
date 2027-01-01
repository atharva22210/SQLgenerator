import unittest

import torch

from model.transformer_35m import Transformer,TransformerConfig
from RL.preference_sql.gawpo.coverage import classify,length_distance
from RL.preference_sql.gawpo.settings import CONFIG
from RL.preference_sql.gawpo.train import common_context,rate
from RL.preference_sql.gawpo.weights import compute_weights,make_weights,preference_loss


class GAWPOTests(unittest.TestCase):
    def test_clause_insertion_is_one_inclusion_decision(self):
        kind,edits=classify('SELECT COUNT(*) FROM sales',"SELECT COUNT(*) FROM sales WHERE status = 'paid'")
        self.assertEqual(kind,'clause_keywords')
        self.assertEqual([r[1] for r in edits],['WHERE.add'])

    def test_structural_edit_and_identifier_are_different(self):
        for old,new,expected in (
            ('SELECT a FROM t WHERE company = 4','SELECT a FROM t WHERE region = 4','identifiers'),
            ('SELECT a FROM t WHERE company = 4','SELECT a FROM t WHERE company >= 4','comparison_operators'),
            ('SELECT a FROM t WHERE company = 4','SELECT a FROM t WHERE company = 5','predicate_values')):
            self.assertEqual(classify(old,new)[0],expected)
        self.assertEqual(length_distance([1,2,3],[1,4,3,5]),2)

    def test_monotone_weights_and_reference_agreement(self):
        pair=torch.tensor([2.,-2.,0.])
        weights=make_weights(pair,torch.tensor([1.,-3.,0.]))
        self.assertLess(weights[0],weights[2])
        self.assertLess(weights[2],weights[1])
        torch.testing.assert_close(make_weights(pair*0,pair*0),torch.full((3,),.5))
        positive=torch.tensor([-.4,-.7],requires_grad=True)
        negative=torch.tensor([-1.,-.5,-.02],requires_grad=True)
        loss,margin,*_=preference_loss(positive,negative,positive.detach(),negative.detach(),weights,.1)
        self.assertEqual(margin.item(),0)
        loss.backward()
        torch.testing.assert_close(negative.grad,weights*.05)
        torch.testing.assert_close(positive.grad,torch.full((2,),-.05))
        self.assertFalse(weights.requires_grad)

    def test_full_parameter_jvp_matches_explicit_projection(self):
        config=TransformerConfig(vocab_size=16,d_model=16,n_layers=1,n_heads=2,n_kv_heads=1,ffn_dim=32,max_seq_len=20)
        m=Transformer(config)
        rows=[dict(prompt_ids=[1,2,3],chosen_ids=[4,5,0],rejected_ids=[4,7,0])]
        weights,profile=compute_weights(m,rows,verify=True)
        self.assertEqual(len(weights[0]),3)
        self.assertEqual(len(profile['explicit_checks']),2)

    def test_global_lr_and_shared_kl_boundary(self):
        self.assertEqual(rate(4),CONFIG['peak_lr'])
        self.assertAlmostEqual(rate(80),CONFIG['min_lr'])
        self.assertGreater(rate(20),rate(21))
        row=dict(prompt_ids=[99],chosen_ids=[1,2,3,4,5],rejected_ids=[1,2,3,8,5],
                 chosen_start=2,rejected_start=2)
        self.assertEqual(common_context(row),dict(prompt_ids=[99,1,2],context_ids=[3]))


if __name__=='__main__':
    unittest.main()
