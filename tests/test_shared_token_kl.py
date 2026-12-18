"""Check the KL direction, assistant mask, and frozen teacher boundary."""

import math
import unittest

import torch

from SFT.distillation.shared_token_kl import shared_token_kl


class SharedTokenKLTest(unittest.TestCase):
    def test_directions_mask_and_gradients(self):
        student = torch.tensor([[[0.0, 0.0], [0.0, 0.0]]], requires_grad=True)
        teacher = torch.tensor(
            [[[0.0, 0.0], [math.log(3), 0.0]]], requires_grad=True
        )
        mask = torch.tensor([[False, True]])
        forward = shared_token_kl(student, teacher, mask, "forward")
        reverse = shared_token_kl(student, teacher, mask, "reverse")

        self.assertAlmostEqual(
            forward.item(), 0.75 * math.log(1.5) + 0.25 * math.log(0.5), places=6
        )
        self.assertAlmostEqual(
            reverse.item(), 0.5 * math.log(2 / 3) + 0.5 * math.log(2), places=6
        )
        reverse.backward()
        self.assertTrue(torch.equal(student.grad[0, 0], torch.zeros(2)))
        self.assertLess(student.grad[0, 1, 0].item(), 0)
        self.assertIsNone(teacher.grad)
