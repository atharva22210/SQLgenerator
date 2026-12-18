"""Score actual sampled responses, including their stopping boundary."""
import unittest

from SFT.distillation.qwen_on_policy.rollouts import MAX_NEW_TOKENS, response_tokens


class RolloutBoundaryTest(unittest.TestCase):
    def test_generated_eos_is_kept_and_padding_is_dropped(self):
        self.assertEqual(response_tokens([5, 6, 0, 8, 8], 0), ([5, 6, 0], False))

    def test_capped_response_keeps_every_token_without_inventing_eos(self):
        tokens = [6] * MAX_NEW_TOKENS
        self.assertEqual(response_tokens(tokens, 0), (tokens, True))
        with self.assertRaises(ValueError):
            response_tokens([6], 0)
