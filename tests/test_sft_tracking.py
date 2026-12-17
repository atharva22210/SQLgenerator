import unittest

from SFT.sql_finetuning.tracking import evaluation_metrics, series_from_history


class SFTTrackingTests(unittest.TestCase):
    def test_accuracy_only_counts_judged_rows(self):
        rows = [dict(kind='sql', budget='low', correct=False, length_adherent=True),
                dict(kind='sql', budget='low', length_adherent=False)]
        metrics = evaluation_metrics(rows)
        self.assertEqual(metrics['val/sql/low/mysql_accuracy'], 0)
        self.assertEqual(metrics['val/sql/low/length_adherence'], 0.5)

    def test_validation_uses_actual_checkpoint_tokens(self):
        rows = [{'non_padding_tokens': 31, 'train/loss': 2.0, 'train/lr': 0.001},
                {'non_padding_tokens': 67, 'train/loss': 1.5, 'train/lr': 0.0005, 'val/loss': 1.8}]
        self.assertEqual(series_from_history(rows)['val/loss'], [[67, 1.8]])
        with self.assertRaises(ValueError):
            series_from_history(rows[::-1])
