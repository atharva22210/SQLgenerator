"""Token-count boundaries and preservation of trusted SFT source text."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from pretraining_experiments.sft_data_analysis import analyze
from pretraining_experiments.sft_data_analysis.chat import analyze_chat, render_conversation


class CharacterTokenizer:
    eos_token_id = 1

    def __len__(self):
        return 32768

    def __call__(self, texts, **kwargs):
        assert kwargs['padding'] is False and kwargs['truncation'] is False
        return {'input_ids': [[ord(c) for c in text] for text in texts]}


class SFTDataAnalysisTests(unittest.TestCase):
    def test_trace_rendering_preserves_steps_and_never_uses_short_explanation(self):
        self.assertEqual(analyze.reasoning_text(json.dumps({'reasoning_steps': ['1. A  B', '2. C']})),
                         '1. A  B\n2. C')
        self.assertIsNone(analyze.reasoning_text(None))
        for value in ({}, {'reasoning_steps': []}, {'reasoning_steps': ['']}, {'reasoning_steps': [1]}):
            with self.assertRaises(ValueError):
                analyze.reasoning_text(value)

    def test_schema_input_excludes_fixture_inserts(self):
        result = analyze.schema_only("CREATE TABLE t (id INT); INSERT INTO t VALUES (987654);")
        self.assertIn('CREATE TABLE t', result)
        self.assertNotIn('INSERT', result)
        self.assertNotIn('987654', result)

    def test_tier_boundaries_zero_is_a_separate_mode(self):
        report = analyze.proposed_tiers([1, 400, 401, 450, 451, 932], 400, 450)
        self.assertEqual(report['counts'], {'low': 2, 'medium': 2, 'high': 2})
        self.assertAlmostEqual(sum(report['percentages'].values()), 100)
        with self.assertRaises(ValueError):
            analyze.proposed_tiers([0, 10], 400, 450)
        with self.assertRaises(ValueError):
            analyze.proposed_tiers([], 400, 450)

    def test_chat_role_order_and_contents_are_preserved(self):
        messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'hello'},
                    {'role': 'user', 'content': 'help'}]
        self.assertEqual(render_conversation(messages), 'User:\nhi\n\nAssistant:\nhello\n\nUser:\nhelp')
        for invalid in ([], {}, ['hi'], [{'role': 'user', 'content': None}]):
            with self.assertRaises(ValueError):
                render_conversation(invalid)

    def test_chat_counts_and_test_split_stay_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            manifest = {'files': []}
            for split in ('train', 'test'):
                record = dict(source='fixture', messages=[dict(role='user', content='hi'),
                                                         dict(role='assistant', content='hello')])
                pq.write_table(pa.Table.from_pylist([record]), bundle / (split + '.parquet'))
                manifest['files'].append(dict(split=split, path=split + '.parquet'))
            with patch('pretraining_experiments.sft_data_analysis.chat.load_tokenizer', return_value=CharacterTokenizer()), \
                    patch('pretraining_experiments.sft_data_analysis.chat.CHAT_COUNTS', {'train': 1, 'test': 1}):
                result = analyze_chat(bundle, manifest)
            for split in ('train', 'test'):
                self.assertEqual(result['splits'][split]['assistant_content']['total'], 5)
                self.assertEqual(result['splits'][split]['rows'], 1)
                saved = pq.read_table(bundle / f'analysis/chat/{split}-lengths.parquet').to_pylist()
                self.assertEqual(saved[0]['conversation_tokens'], len('User:\nhi\n\nAssistant:\nhello') + 1)

    def test_measured_quantiles(self):
        result = analyze.describe([10, 20, 30])
        self.assertEqual((result['count'], result['min'], result['max'], result['p50'], result['total']),
                         (3, 10, 30, 20, 60))

    def test_full_accounting_preserves_long_targets_and_flags_missing_or_malformed(self):
        rows = [dict(id=i, context_sha256=str(i), sql_prompt='Count t',
                     sql_context='CREATE TABLE t (id INT); INSERT INTO t VALUES (999);',
                     sql='SELECT COUNT(*) FROM t;', reasoning_trace=trace,
                     sql_explanation='EXCLUDED_TEXT')
                for i, trace in enumerate((json.dumps({'reasoning_steps': ['X' * 4200]}), None, '{}'))]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source.parquet'
            pq.write_table(pa.Table.from_pylist(rows), source)
            with patch.object(analyze, 'load_tokenizer', return_value=CharacterTokenizer()):
                result = analyze.analyze_sql(source, 'unused', root / 'analysis')
            self.assertEqual(result['counters']['missing_traces'], 1)
            self.assertEqual(result['counters']['malformed_traces'], 1)
            self.assertEqual(result['counters']['reasoning_fits_4096'], 0)
            self.assertEqual(result['lengths']['reasoning']['max'], 4200)
            saved = pq.read_table(root / 'analysis/sql-tokenized.parquet').to_pylist()
            self.assertEqual(saved[0]['reasoning_ids'], [ord('X')] * 4200)
            self.assertEqual(saved[0]['reasoning_target_ids'][-1], 1)
            self.assertEqual(saved[0]['direct_target_ids'][-1], 1)
            self.assertNotIn('EXCLUDED_TEXT', ''.join(map(chr, saved[0]['reasoning_target_ids'])))
            self.assertNotIn('999', ''.join(map(chr, saved[0]['prompt_ids'])))


if __name__ == '__main__':
    unittest.main()
