"""Teacher and student offsets select the same saved response positions."""
import unittest

import torch

from SFT.distillation.self_distillation.fixed_run import predictors


class FixedSelfDistillationTest(unittest.TestCase):
    def test_different_prompt_lengths_preserve_answer_positions(self):
        rows = [
            {"prompt_ids": [3, 4], "teacher_ids": [5, 6, 3, 4], "response_ids": [7, 0]},
            {"prompt_ids": [2], "teacher_ids": [8, 2], "response_ids": [9, 4, 0]},
        ]
        hidden = torch.arange(12).reshape(2, 6, 1)
        self.assertEqual(predictors(hidden, rows, "prompt_ids", torch).flatten().tolist(),
                         [1, 2, 6, 7, 8])
        self.assertEqual(predictors(hidden, rows, "teacher_ids", torch).flatten().tolist(),
                         [3, 4, 7, 8, 9])
