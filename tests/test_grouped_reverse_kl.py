"""Conditional reference KL and eight-trajectory accumulation invariants."""
from types import SimpleNamespace
from unittest.mock import patch
import copy
import unittest
import torch
from model.transformer_35m import Transformer, TransformerConfig
from SFT.distillation.sequence_level.models import CausalScorer
from SFT.distillation.grouped_reverse_kl.config import Config
from SFT.distillation.grouped_reverse_kl.objective import response_terms
from SFT.distillation.grouped_reverse_kl.trainer import one_update


class ReferenceKLTests(unittest.TestCase):
    def models(self):
        model = Transformer(TransformerConfig(vocab_size=8, d_model=8, n_layers=1,
                    n_heads=2, n_kv_heads=1, ffn_dim=16, max_seq_len=32))
        reference = copy.deepcopy(model).eval().requires_grad_(False)
        teacher = copy.deepcopy(reference)
        return tuple(CausalScorer(m, native=True, context=32) for m in (model, teacher, reference))

    def test_identical_initializer_has_zero_kl_and_reference_has_no_grad(self):
        student, _, reference = self.models()
        logp, kl = response_terms(student, reference, [1, 2], [3, 0], True, 0)
        self.assertAlmostEqual(float(kl.detach()), 0., places=6)
        (-logp + .02 * kl).backward()
        self.assertTrue(any(p.grad is not None for p in student.model.parameters()))
        self.assertTrue(all(p.grad is None for p in reference.model.parameters()))
        with self.assertRaises(ValueError):
            response_terms(student, reference, [1], [3, 0], False, 0)
        with self.assertRaises(ValueError):
            response_terms(student, reference, [1], [3], True, 0)

    def test_full_vocab_response_position_kl_matches_oracle_and_has_correct_direction(self):
        student, _, reference = self.models()
        with torch.no_grad():
            student.model.token_embedding.weight.add_(torch.randn_like(student.model.token_embedding.weight) * .03)
        prompt, response = [1, 2], [3, 4]
        logp, kl = response_terms(student, reference, prompt, response, False, 0)
        logits, _ = student.model(torch.tensor([[1, 2, 3]]))
        with torch.no_grad():
            ref_logits, _ = reference.model(torch.tensor([[1, 2, 3]]))
        p = logits[0, 1:].float().log_softmax(-1)
        q = ref_logits[0, 1:].float().log_softmax(-1)
        expected_kl = (p.exp() * (p-q)).sum()
        expected_lp = p.gather(-1, torch.tensor([[3], [4]])).sum()
        torch.testing.assert_close(kl, expected_kl)
        torch.testing.assert_close(logp, expected_lp)
        before = float(kl.detach())
        kl.backward()
        with torch.no_grad():
            for parameter in student.model.parameters():
                if parameter.grad is not None:
                    parameter.add_(parameter.grad, alpha=-1e-3)
        after = response_terms(student, reference, prompt, response, False, 0)[1]
        self.assertLess(float(after.detach()), before)

    def test_eight_path_loss_and_gradients_include_unmodified_failure_term(self):
        student, teacher, reference = self.models()
        index = SimpleNamespace(eos_id=0)
        prompts = [dict(student_prompt=[1, 2]), dict(student_prompt=[1, 3])]
        groups = []
        for g in range(2):
            groups.append([dict(prompt_id=str(g), budget='low', kind='sql', response_ids=[3, 4],
                  completed=False, truncated=True, calibrated_reward=-6., raw_reward=None,
                  student_prompt_length=2, response_tokens=2, repetition_rate=0.) for _ in range(4)])
        before = [p.detach().clone() for p in reference.model.parameters()]
        optimizer = torch.optim.SGD(student.model.parameters(), lr=1.)
        with patch('SFT.distillation.grouped_reverse_kl.trainer.select_prompts', return_value=(prompts, {})), \
             patch('SFT.distillation.grouped_reverse_kl.trainer.collect_group', side_effect=groups):
            metrics, records = one_update(student, teacher, reference, index, index,
                                          None, {}, Config(), optimizer, 1, 0)
        self.assertEqual(metrics['loss_pg'], 0.)
        self.assertLess(metrics['loss_failure'], 0.)
        self.assertEqual(metrics['all_truncated_groups'], 2)
        self.assertAlmostEqual(metrics['loss_reference_kl'], 0., places=6)
        self.assertAlmostEqual(metrics['weighted_kl_gradient_norm'], 0., places=5)
        self.assertGreater(metrics['policy_and_failure_gradient_norm'], 0.)
        self.assertEqual(metrics['rollout_associated_input_tokens'], 32)
        self.assertEqual(len(records), 8)
        self.assertAlmostEqual(metrics['loss_total'], .5 * metrics['loss_failure'], places=5)
        for old, current in zip(before, reference.model.parameters(), strict=True):
            torch.testing.assert_close(old, current)
            self.assertIsNone(current.grad)

    def test_protocol_locks_beta_and_original_schedule(self):
        cfg = Config()
        self.assertEqual(cfg.reference_kl_coefficient, .02)
        self.assertEqual(cfg.lr_at(60_000), 2e-5)
        with self.assertRaises(ValueError):
            Config(reference_kl_coefficient=.1)


class ScreenTests(unittest.TestCase):
    def test_whole_update_crossing_and_resume(self):
        from SFT.distillation.grouped_reverse_kl.screen import crossed
        self.assertEqual(crossed(59_999, 60_000), [60_000])
        self.assertEqual(crossed(60_000, 61_500), [])
        self.assertEqual(crossed(249_900, 251_200), [250_000])

    def test_collapse_requires_three_consecutive_failed_updates(self):
        from SFT.distillation.grouped_reverse_kl.screen import collapsed
        failed = {'truncated': 8}
        self.assertFalse(collapsed([failed, failed]))
        self.assertFalse(collapsed([failed, {'truncated': 7}, failed]))
        self.assertTrue(collapsed([failed] * 3))


if __name__ == '__main__':
    unittest.main()
