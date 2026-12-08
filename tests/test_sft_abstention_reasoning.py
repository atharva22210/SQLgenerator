"""Preserve abstention evidence and splits while expanding thinking budgets."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from pretraining_experiments.sft_abstention import build, reasoning
from pretraining_experiments.sft_data_analysis.examples import assistant_preview, write_sql_previews


class WordTokenizer:
    """Small deterministic tokenizer for format/integrity tests, not measurements."""
    def __call__(self, texts, **kwargs):
        assert kwargs['truncation'] is False and kwargs['padding'] is False
        return {'input_ids': [list(range(len(text.split()))) for text in texts]}


class AbstentionReasoningTests(unittest.TestCase):
    def fixture(self, root):
        output = root / 'abstention-v1'
        output.mkdir()
        records, files = {}, {}
        for split, source, domain, other in (('train', 1, 'finance', 'medicine'), ('val', 10, 'arctic', 'maritime')):
            row = dict(id=source, domain=domain, _family=f'family-{source}',
                       sql_prompt=f'Count rows in the orders_{source} table',
                       sql=f'SELECT COUNT(*) FROM orders_{source}',
                       _schema=build.table_schema(f'CREATE TABLE orders_{source} (id INT)'))
            donor = dict(id=source + 1, domain=other, _family=f'family-{source + 1}')
            schema = build.table_schema(f'CREATE TABLE patients_{source} (id INT, name TEXT)')
            records[split] = build.make_records(row, donor, schema, 'different_domain_schema', {f'orders_{source}'}, split)
            path = output / (split + '.parquet')
            pq.write_table(pa.Table.from_pylist(records[split]), path)
            files[path.name] = dict(rows=1, bytes=path.stat().st_size, sha256=build.digest(path))
        manifest = dict(workspace='ansh251', tokenizer_sha256=build.TOKENIZER_SHA256,
                        parent_split='splits-domain-v2', limitations=[], files=files, **build.audit_records(records))
        (output / 'manifest.json').write_text(json.dumps(manifest))
        (output / 'examples.json').write_text(json.dumps(records))
        return records

    def generate(self, root):
        with patch.object(reasoning, 'load_tokenizer', return_value=WordTokenizer()):
            return reasoning.build_reasoning_dataset(root)

    def test_in_place_update_preserves_anchors_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = self.fixture(root)
            output = root / 'abstention-v1'
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            result = self.generate(root)
            self.assertEqual(result, self.generate(root))
            self.assertFalse((root / 'abstention-v2').exists())
            self.assertFalse(any(result['overlaps'].values()))
            for name, contents in before.items():
                self.assertEqual((output / result['historical_backup'] / name).read_bytes(), contents)
            for split in ('train', 'val'):
                rows = pq.read_table(output / (split + '.parquet')).to_pylist()
                self.assertEqual(len(rows), 3)
                self.assertEqual({r['budget'] for r in rows}, set(reasoning.CAPS))
                for row in rows:
                    self.assertEqual({k: row[k] for k in reasoning.ANCHOR_FIELDS},
                                     {k: original[split][0][k] for k in reasoning.ANCHOR_FIELDS})
                    self.assertEqual([m['role'] for m in row['messages']], ['user', 'assistant'])
                    self.assertIn(f"<budget>{row['budget']}</budget>", row['messages'][-1]['content'])
                    self.assertEqual(bool(row['reasoning']), row['budget'] != 'zero')
                    self.assertLessEqual(row['reasoning_tokens'], reasoning.CAPS[row['budget']])
                    self.assertNotIn('<sql>', row['messages'][-1]['content'])
                    self.assertEqual(pq.read_table(output / split / (row['budget'] + '.parquet')).to_pylist(), [row])
                    examples = json.loads((output / 'examples' / row['budget'] / 'examples.json').read_text())
                    self.assertEqual(examples[split], [row])

    def test_audit_rejects_stale_counts_changed_explanations_and_missing_variants(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            self.generate(root)
            rows = {s: pq.read_table(root / 'abstention-v1' / (s + '.parquet')).to_pylist() for s in ('train', 'val')}
            for mutation in ('counts', 'reasoning', 'variants', 'context'):
                with self.subTest(mutation=mutation):
                    changed = deepcopy(rows)
                    if mutation == 'counts':
                        changed['train'][1]['reasoning_tokens'] += 1
                    elif mutation == 'reasoning':
                        changed['train'][1]['reasoning'] += ' Invented evidence.'
                        changed['train'][1]['messages'] = reasoning.variant_messages(changed['train'][1])
                    elif mutation == 'variants':
                        changed['train'].pop()
                    else:
                        changed['train'][1]['question'] = 'Changed question'
                        changed['train'][1]['messages'] = reasoning.variant_messages(changed['train'][1])
                    with self.assertRaises(ValueError):
                        reasoning.audit_variants(changed, WordTokenizer())

    def test_input_checksum_failure_keeps_existing_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            output = root / 'abstention-v1'
            old_manifest = (output / 'manifest.json').read_bytes()
            with (output / 'train.parquet').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                self.generate(root)
            self.assertEqual((output / 'manifest.json').read_bytes(), old_manifest)
            self.assertFalse((output / 'history').exists())

    def test_final_wording_varies_and_medium_explanations_use_visible_columns(self):
        with tempfile.TemporaryDirectory() as temporary:
            original = self.fixture(Path(temporary))['train'][0]
            finals = set()
            for source in range(16):
                row = dict(original, source_id=source)
                low, final, _ = reasoning.explanation_parts(row, 'low')
                medium, _, _ = reasoning.explanation_parts(row, 'medium')
                finals.add(final)
                self.assertGreater(len(medium), len(low))
                self.assertIn('`patients_1`', medium)
                self.assertIn('`id`', medium)
                self.assertIn('`name`', medium)
            self.assertGreater(len(finals), 1)

    def test_normal_preview_places_sql_directly_after_thinking(self):
        row = dict(budget='low', schema='CREATE TABLE orders (id INT)', question='Use the orders table',
                   reasoning='Use the supplied table.', sql='SELECT 1', sql_explanation='Not included')
        text = assistant_preview(row)
        self.assertIn('</think>\n<sql>', text)
        self.assertNotIn('Not included', text)
        self.assertNotIn('<think>', assistant_preview(dict(row, budget='zero', reasoning='')))

    def test_normal_previews_preserve_all_training_parquets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = {}
            for budget in ('zero', 'low', 'medium', 'high'):
                for split in ('train', 'val'):
                    key = (f'sql_optional_zero/{split}.parquet' if budget == 'zero' else f'sql/{split}/{budget}.parquet')
                    path = root / 'splits-domain-v2' / key
                    path.parent.mkdir(parents=True, exist_ok=True)
                    row = dict(question='Count rows', schema='CREATE TABLE orders (id INT)',
                               reasoning='' if budget == 'zero' else 'Use the orders table.',
                               sql='SELECT COUNT(*) FROM orders', budget=budget, sql_complexity='basic SQL')
                    pq.write_table(pa.Table.from_pylist([row]), path)
                    files[key] = dict(path=str(path.relative_to(root)), bytes=path.stat().st_size, sha256=build.digest(path))
            (root / 'splits-domain-v2/manifest.json').write_text(json.dumps(dict(files=files)))
            written = write_sql_previews(root)
            for budget, meta in written.items():
                preview = json.loads((root / meta['path']).read_text())
                self.assertTrue(preview['preview_only'])
                self.assertEqual(preview['train'][0]['budget'], budget)
                example = preview['train'][0]
                self.assertEqual([m['role'] for m in example['messages']], ['user', 'assistant'])
                self.assertIn(example['schema'], example['messages'][0]['content'])
                self.assertIn(example['question'], example['messages'][0]['content'])
                target = example['messages'][1]['content']
                self.assertTrue(target.startswith(f'<budget>{budget}</budget>'))
                self.assertEqual('<think>' in target, budget != 'zero')
                self.assertTrue(target.endswith('<sql>\n' + example['sql'] + '\n</sql>'))
            for meta in files.values():
                self.assertEqual(build.digest(root / meta['path']), meta['sha256'])


if __name__ == '__main__':
    unittest.main()
