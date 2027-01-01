import unittest

import torch

from RL.preference_sql.localized.pairs import decision_spans, minimal_sql
from RL.preference_sql.loss import decision_scores, preference_term


class LocalizedDPOTest(unittest.TestCase):
    def test_minimal_having_keeps_existing_alias_and_line_break(self):
        rejected = 'SELECT district, SUM(amount) AS total_amount\nFROM sales GROUP BY district;'
        reference = ('SELECT district, SUM(amount) FROM sales GROUP BY district '
                     'HAVING SUM(amount) > 45')
        chosen, component = minimal_sql(rejected, reference)
        self.assertEqual(component, 'having')
        self.assertEqual(chosen, rejected[:-1] + ' HAVING SUM(amount) > 45;')

    def test_sort_correction_leaves_the_limit_and_formatting_intact(self):
        rejected = 'SELECT price FROM sales ORDER BY price ASC\nLIMIT 5;'
        reference = 'SELECT price FROM sales ORDER BY price DESC LIMIT 5'
        chosen, component = minimal_sql(rejected, reference)
        self.assertEqual(component, 'order')
        self.assertEqual(chosen, rejected.replace('ASC', 'DESC'))

    def test_multiple_clause_changes_are_excluded(self):
        self.assertIsNone(minimal_sql('SELECT amount FROM sales WHERE id = 1',
                                      'SELECT SUM(amount) FROM sales WHERE id = 2'))

    def test_insertion_and_deletion_use_the_actual_next_token(self):
        # 5 is an inserted decision token. 3 is the real continuation of the
        # shorter branch, whether it is LIMIT, WHERE, or the SQL closing tag.
        longer, shorter = [1, 2, 5, 3, 4], [1, 2, 3, 4]
        expected = {'chosen': [2, 3], 'rejected': [2, 3]}
        self.assertEqual(decision_spans(longer, shorter), expected)
        self.assertEqual(decision_spans(shorter, longer), expected)
        self.assertEqual(shorter[expected['rejected'][0]], 3)
        with self.assertRaises(ValueError):
            decision_spans([1, 2, 3], [1, 2])

    def test_local_preference_has_no_direct_gradient_on_the_suffix(self):
        chosen = torch.tensor([-0.1, -1.0, -0.2, -0.3], requires_grad=True)
        rejected = torch.tensor([-0.1, -2.0, -0.2, -0.3], requires_grad=True)
        spans = decision_spans([5, 6, 9, 10], [5, 7, 9, 10])
        local = decision_scores([chosen, rejected], [{'decision_spans': spans}])
        pref, margin = preference_term(*local, torch.tensor([-1.0]), torch.tensor([-2.0]), .1)
        self.assertEqual(margin.item(), 0)
        pref.sum().backward()
        for grad in (chosen.grad, rejected.grad):
            torch.testing.assert_close(grad[[0, 2, 3]], torch.zeros(3))
        self.assertLess(chosen.grad[1].item(), 0)
        self.assertGreater(rejected.grad[1].item(), 0)


if __name__ == '__main__':
    unittest.main()
