"""Checks for paired evaluation across models and budgets."""
import unittest

from RL.gretel_qwen_benchmark.report import compare, counts


class GretelComparisonTest(unittest.TestCase):
    def test_pair_alignment_and_denominators(self):
        first = dict(example='a', budget='low', rewards=[1]+[0]*7)
        second = dict(example='a', budget='high', rewards=[0]*8)
        models = dict(a=counts([first, second]), b=counts([second, first]))
        result = compare(models, [('a', 'low'), ('a', 'high')])['models']
        self.assertEqual(result['a'], result['b'])
        self.assertEqual(result['a']['pass1'], 1/16)
        self.assertEqual(result['a']['pass8'], 1/2)
        self.assertEqual(compare(models, [('a', 'low')])['models']['b']['pass1'], 1/8)

    def test_missing_draw_never_becomes_failure(self):
        row = dict(example='a', budget='zero', rewards=[None]+[0]*7)
        self.assertIsNone(counts([row], historical=True)['a', 'zero'])
        for rows in ([row], [dict(row, rewards=[0]*7)], [dict(row, rewards=[1]*8)]*2):
            with self.assertRaises(ValueError):
                counts(rows)
