"""The data-only ablation must remove high targets without touching other rows."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from SFT.sql_finetuning.token_share.data import filter_high_traces


class OriginalFilterTests(unittest.TestCase):
    def test_only_disagreeing_high_rows_are_removed(self):
        rows = {key:dict(source_id=key,budget=budget) for key,budget in
                [('l','low'),('m','medium'),('accepted','high'),('rejected','high')]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'summary.json'
            path.write_text(json.dumps(dict(test_fixture=True)))
            with patch('SFT.sql_finetuning.token_share.data.verified_high_selection',
                       return_value=({'accepted'},dict(total=2))):
                retained,evidence = filter_high_traces(folder,rows,path)
        self.assertEqual(list(retained),['l','m','accepted'])
        self.assertEqual(evidence['counts'],dict(low=1,medium=1,high=1))
        self.assertIs(retained['l'],rows['l'])
        self.assertIs(retained['m'],rows['m'])
        self.assertIn('rejected',rows)

    def test_mask_cannot_be_applied_to_another_high_pool(self):
        with patch('SFT.sql_finetuning.token_share.data.verified_high_selection',
                   return_value=({'missing'},dict(total=1))):
            with self.assertRaisesRegex(ValueError,'do not match'):
                filter_high_traces('.',{'h':dict(source_id='h',budget='high')},'unused')
