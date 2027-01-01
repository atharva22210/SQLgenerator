"""Regression checks for supervised SQL spans and preference gradients."""
import math
import unittest

import torch
from torch import nn

from RL.preference_sql.loss import answer_scores,preference_loss


class NextTokenModel(nn.Module):
    """Make one predictable token follow each input token on CPU."""
    def __init__(self):
        super().__init__()
        self.offset=nn.Parameter(torch.zeros(()))

    def forward_hidden(self, ids):
        return ids.unsqueeze(-1)

    def _vocabulary_logits(self, hidden):
        favored=(hidden[:,0]+1)%8
        return 4.0*torch.nn.functional.one_hot(favored,num_classes=8)+self.offset


class SQLPreferenceTest(unittest.TestCase):
    def test_answer_spans_predict_next_token_and_ignore_preceding_reasoning(self):
        rows=[dict(prompt_ids=[7,6],chosen_ids=[2,3,4],rejected_ids=[2,3,7],
                   chosen_start=1,rejected_start=1)]
        scores,lengths=answer_scores(NextTokenModel(),rows)
        self.assertEqual(lengths.tolist(),[[2],[2]])
        favored=4-math.log(math.exp(4)+7)
        self.assertAlmostEqual(scores[0,0].item(),2*favored,places=6)
        self.assertAlmostEqual(scores[1,0].item(),2*favored-4,places=6)

    def test_supervised_term_supplies_additional_chosen_gradient(self):
        c=torch.tensor([-5.],requires_grad=True)
        r=torch.tensor([-8.],requires_grad=True)
        base_c=torch.tensor([-5.])
        base_r=torch.tensor([-8.])
        args=(c,r,base_c,base_r,torch.tensor([4]),.1)
        unanchored=preference_loss(*args,0.)[0]
        anchored,dpo,nll,margin=preference_loss(*args,.5)
        before=torch.autograd.grad(unanchored.sum(),[c,r],retain_graph=True)
        after=torch.autograd.grad(anchored.sum(),[c,r])
        self.assertEqual(margin.item(),0.)
        self.assertAlmostEqual(dpo.item(),math.log(2),places=6)
        self.assertEqual(nll.item(),1.25)
        self.assertAlmostEqual((after[0]-before[0]).item(),-.125,places=6)
        torch.testing.assert_close(after[1],before[1])


if __name__=='__main__':
    unittest.main()
