import unittest

from SFT.sql_finetuning.initial_sft.search import SCREEN, TOTAL, rate


class ScreenScheduleTests(unittest.TestCase):
    def test_screen_preserves_full_run_schedule(self):
        peak = 2e-5
        self.assertEqual(rate(0, peak), 0)
        self.assertEqual(rate(.03 * TOTAL, peak), peak)
        self.assertGreater(rate(SCREEN, peak), 0)
        self.assertLess(rate(SCREEN, peak), peak)
        self.assertEqual(rate(TOTAL + 1, peak), 0)
