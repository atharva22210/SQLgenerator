"""Tiny CPU fixtures for the same shift and ratio used on the GPU."""
import unittest

import torch

from RL.vllm_rollout_correctness.metrics import compare, example, summarize


class RolloutTests(unittest.TestCase):
    def test_eos_is_not_padding(self):
        x, y, mask = example([8, 9], [4, 0], 2)
        self.assertEqual(x[mask].tolist(), [9, 4])
        self.assertEqual(y[mask].tolist(), [4, 0])
        self.assertEqual(mask.tolist(), [False, True, True, False, False])

    def test_length_stop_preserves_last_token(self):
        _, y, mask = example([9], [2, 3])
        self.assertEqual(y[mask].tolist(), [2, 3])

    def test_chosen_token_outside_top_five_and_ratio_direction(self):
        logits = torch.arange(6.).reshape(1, 6)
        lp = logits.log_softmax(-1)[0, 0].item()
        row = dict(top=[[5, 4, 3, 2, 1]], lp=[lp-0.3])
        result, ratios = summarize([compare(logits, logits, torch.tensor([0]), row)])
        self.assertAlmostEqual(ratios[0], 1.349859, places=5)
        self.assertEqual(result['outside'], [1, 1])
        self.assertEqual(result['native_sampler_overlap'], 1)
        self.assertEqual(result['kl'], 0)
