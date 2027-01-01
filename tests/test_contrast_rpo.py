"""Verify fixture discrimination and the replay loss on shared token contexts."""
from collections import defaultdict
import unittest

import torch
from torch import nn
from sqlglot import parse_one

from RL.preference_sql.contrast.build import check_families
from RL.preference_sql.contrast.cases import build_families
from RL.preference_sql.contrast.select import compatible
from RL.preference_sql.contrast.train import replay_kl


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits=nn.Embedding(5,5)
    def forward_hidden(self,tokens):
        return self.logits(tokens)
    def _vocabulary_logits(self,hidden):
        return hidden


class ContrastRpoTests(unittest.TestCase):
    def test_two_fixtures_distinguish_each_sibling_and_keep_holdout_families(self):
        pairs=list(build_families())
        self.assertGreater(check_families([row for pair in pairs for row in pair]),2000)
        splits=defaultdict(set)
        for primary,twin in pairs:
            splits[primary['family_id']].add(primary['split'])
            self.assertEqual(primary['mysql_schema'],twin['mysql_schema'])
            self.assertNotEqual(primary['fixture_inserts'],twin['fixture_inserts'])
        self.assertTrue(all(len(split)==1 for split in splits.values()))

    def test_thinking_blocks_do_not_reinforce_a_wrong_specific_operation(self):
        positive=parse_one('SELECT COUNT(*) FROM sales')
        negative=parse_one('SELECT COUNT(DISTINCT client_id) FROM sales')
        q='How many sales were recorded?'
        self.assertTrue(compatible('Need a count of sales.',q,positive,negative))
        self.assertFalse(compatible('Use DISTINCT client_id.',q,positive,negative))

    def test_replay_kl_is_zero_at_the_reference_and_ignores_padding(self):
        torch.manual_seed(3)
        old=TinyPolicy().requires_grad_(False)
        new=TinyPolicy()
        new.load_state_dict(old.state_dict())
        rows=[dict(prompt_ids=[4,1],context_ids=[2,3,0]),dict(prompt_ids=[4],context_ids=[2,0])]
        self.assertTrue(torch.allclose(replay_kl(new,old,rows),torch.zeros(2),atol=1e-7))
        with torch.no_grad():
            new.logits.weight[0,0]+=1.0
        # EOS is a target context token at the last position and never a
        # predictor in these two rows. Neither does padding provide a loss.
        self.assertTrue(torch.allclose(replay_kl(new,old,rows),torch.zeros(2),atol=1e-7))
        with torch.no_grad():
            new.logits.weight[2,0]+=1.0
        loss=replay_kl(new,old,rows)
        self.assertTrue(bool((loss>0).all()))
        self.assertTrue(torch.allclose(loss[:1],replay_kl(new,old,rows[:1]),atol=1e-7))
        loss.mean().backward()
        self.assertIsNotNone(new.logits.weight.grad)
        self.assertIsNone(old.logits.weight.grad)
