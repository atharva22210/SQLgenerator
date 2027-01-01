"""Checks for retention provenance and the direction-balanced selection gate."""
import unittest

from RL.preference_sql.mined.evaluate import gate
from RL.preference_sql.mined.select import choose,classify


class MinedPreferenceTest(unittest.TestCase):
    def test_correction_directions_follow_the_observed_sql(self):
        chosen="SELECT COUNT(*) FROM events WHERE state = 'open'"
        samples=[('SELECT COUNT(*) FROM events','add_filter'),
                 (chosen+" AND channel = 'store'",'remove_filter'),
                 (chosen.replace('open','done'),'replace_filter')]
        for rejected,label in samples:
            with self.subTest(label=label):
                status,edits=classify(dict(chosen_sql=chosen,rejected_sql=rejected,wrong_reason='execution_result_mismatch'))
                self.assertEqual(status,label)
                self.assertEqual(edits,[label])

    def test_selection_uses_each_question_at_most_once(self):
        row=dict(example_id='question',family='filter',domain='shop',shape='count',budget='zero',random_order=.5)
        pool=[dict(row,primary=direction,observed_edits=[direction]) for direction in ('add_filter','remove_filter','replace_filter')]
        self.assertEqual(len(choose(pool,3,(4,4))),1)

    def test_retention_regression_blocks_promotion(self):
        good=dict(scored=16,planned=16,delta={'1':.02,'8':.02})
        bad=dict(scored=16,planned=16,delta={'1':-.07,'8':0.})
        self.assertEqual(gate({'repair/all':good,'retention/all':good}),[])
        self.assertTrue(gate({'repair/all':good,'retention/all':bad}))


if __name__=='__main__':
    unittest.main()
