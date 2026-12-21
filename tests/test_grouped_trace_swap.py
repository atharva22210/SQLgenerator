"""The trace intervention may supply reasoning but must never leak the SQL."""
import unittest

from SFT.distillation.grouped_reverse_kl.trace_swap import _cohort, _prefix


class TraceSwapTests(unittest.TestCase):
    def test_boundary_and_malformed_prefixes(self):
        self.assertEqual(_prefix([8, 9, 3, 10, 4, 22], 3, 4), [8, 9, 3])
        for invalid in ([4, 3], [3, 3, 4], [8, 4], [3, 4, 4]):
            with self.assertRaises(ValueError):
                _prefix(invalid, 3, 4)

    def test_only_one_mode_lost_after_both_initially_correct(self):
        self.assertEqual(_cohort(True, True, True, False), 'thinking_loss')
        self.assertEqual(_cohort(True, False, True, True), 'zero_loss')
        self.assertIsNone(_cohort(False, True, True, False))
        self.assertIsNone(_cohort(True, False, True, False))

    def test_reward_cross_keeps_sql_and_one_eos_boundary(self):
        from SFT.distillation.grouped_reverse_kl.trace_reward import _parts
        # The scorer adds EOS when computing log probability, even if the
        # archived vLLM response omitted it. Never supply a second EOS.
        for ids in ([8, 3, 10, 4, 22, 0], [8, 3, 10, 4, 22]):
            self.assertEqual(_parts(ids, 0), ([8, 3], [10, 4, 22]))
