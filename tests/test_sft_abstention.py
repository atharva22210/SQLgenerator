"""Negative-label proof, control removal and inherited split boundaries."""
from collections import defaultdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from pretraining_experiments.sft_abstention import build


class CharacterTokenizer:
    def __call__(self, texts, **kwargs):
        assert kwargs['truncation'] is False and kwargs['padding'] is False
        return {'input_ids': [list(range(len(t))) for t in texts]}


class AbstentionTests(unittest.TestCase):
    def test_literal_intent_does_not_infer_business_synonyms(self):
        for q in ('Use the customers table', 'Use table customers', 'Use table named customers',
                  'Use the `customers` data', 'Use the "customers" relation'):
            self.assertTrue(build.explicitly_named(q, 'customers'))
        self.assertTrue(build.explicitly_named('Total from equipment_maintenance', 'equipment_maintenance'))
        self.assertFalse(build.explicitly_named('How many customers do we have?', 'customers'))
        self.assertFalse(build.explicitly_named('Use the customers_archive table', 'customers'))

    def test_schema_excludes_rows_and_cte_aliases_are_not_physical_requirements(self):
        schema = build.table_schema('CREATE TABLE customers (id INT); INSERT INTO customers VALUES (9123);')
        self.assertNotIn('9123', schema.text)
        row = dict(sql_prompt='Use the customers table', sql='SELECT COUNT(*) FROM customers')
        self.assertEqual(build.explicit_requirements(row, schema), {'customers'})
        row['sql'] = 'WITH customers AS (SELECT 1 AS id) SELECT id FROM customers'
        self.assertFalse(build.explicit_requirements(row, schema))

    def test_generated_record_is_abstention_only_without_system_messages(self):
        row = dict(id=1, domain='finance', _family='f1', sql_prompt='Count rows in the orders table',
                   sql='SELECT COUNT(*) FROM orders', _schema=build.table_schema('CREATE TABLE orders (id INT)'))
        donor = dict(id=2, domain='healthcare', _family='f2')
        other = build.table_schema('CREATE TABLE patients (id INT)')
        negative, = build.make_records(row, donor, other, 'different_domain_schema', {'orders'}, 'train')
        self.assertFalse(negative['answerable'])
        self.assertEqual(negative['question'], row['sql_prompt'])
        self.assertEqual([m['role'] for m in negative['messages']], ['user', 'assistant'])
        self.assertTrue(negative['messages'][0]['content'].endswith(row['sql_prompt']))
        self.assertEqual(negative['missing_tables'], ['orders'])
        self.assertNotIn('SELECT', negative['messages'][-1]['content'])
        with self.assertRaises(ValueError):
            build.make_records(row, donor, row['_schema'], 'wrong', {'orders'}, 'train')

    def test_partial_context_never_becomes_empty(self):
        one = build.table_schema('CREATE TABLE orders (id INT)')
        row = dict(id=1, domain='finance', _family='f', _schema=one)
        domains = defaultdict(list, finance=[row])
        self.assertIsNone(build.choose_negative(row, one, {'orders'}, 'missing_required_table', [row], domains))
        two = build.table_schema('CREATE TABLE orders (id INT); CREATE TABLE sellers (id INT)')
        row['_schema'] = two
        kind, donor, changed = build.choose_negative(row, two, {'orders'}, 'missing_required_table', [row], domains)
        self.assertEqual(kind, 'missing_required_table')
        self.assertEqual(changed.names, {'sellers'})

    def fixture(self, root):
        """Eight distinct table families, in four disjoint source domain labels."""
        rows, assignments = [], []
        for i in range(8):
            domain = ('finance', 'healthcare', 'justice', 'maritime')[i // 2]
            split = 'train' if i < 4 else 'val'
            rows.append(dict(id=i, domain=domain, sql_prompt=f'How many rows are in the orders_{i} table?',
                             sql_context=f'CREATE TABLE orders_{i} (id INT); CREATE TABLE extras_{i} (name TEXT);',
                             sql=f'SELECT COUNT(*) FROM orders_{i}'))
            assignments.append(dict(source_id=i, domain=domain, split=split, schema_group=f'family-{i}'))
        (root / 'prepared').mkdir()
        (root / 'splits-domain-v2/sql').mkdir(parents=True)
        source = root / 'prepared/mysql-candidates.parquet'
        assignment = root / 'splits-domain-v2/sql/task-assignments.parquet'
        pq.write_table(pa.Table.from_pylist(rows), source)
        pq.write_table(pa.Table.from_pylist(assignments), assignment)
        def record(p):
            return dict(bytes=p.stat().st_size, sha256=build.digest(p))
        (root / 'source-manifest.json').write_text(json.dumps(dict(files={
            'prepared/mysql-candidates.parquet': record(source)})))
        (root / 'splits-domain-v2/manifest.json').write_text(json.dumps(dict(
            workspace='ansh251', tokenizer_sha256=build.TOKENIZER_SHA256, files={
                'sql/task-assignments.parquet': dict(**record(assignment), path=str(assignment.relative_to(root)))})))

    def test_full_build_is_negative_only_and_split_is_reproducible(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            with patch.object(build, 'load_tokenizer', return_value=CharacterTokenizer()):
                result = build.build_dataset(root, train_pairs=3, val_pairs=3)
                again = build.build_dataset(root, 'abstention-copy', train_pairs=3, val_pairs=3)
            self.assertFalse(any(result['overlaps'].values()))
            for split in ('train', 'val'):
                self.assertEqual(result['splits'][split]['rows'], 3)
                self.assertEqual(result['splits'][split]['abstain'], 3)
                self.assertEqual(result['splits'][split]['answerable'], 0)
                self.assertEqual(result['splits'][split]['source_questions'], 3)
                path = root / 'abstention-v1' / (split + '.parquet')
                rows = pq.read_table(path).to_pylist()
                second = pq.read_table(root / 'abstention-copy' / (split + '.parquet')).to_pylist()
                self.assertEqual(rows, second)
                self.assertTrue(all(r['conversation_tokens'] <= 4096 for r in rows))
                self.assertEqual(build.digest(path), result['files'][path.name]['sha256'])
            with self.assertRaises(FileExistsError):
                build.build_dataset(root)

    def test_audit_rejects_cross_split_donor(self):
        row = dict(id=1, domain='finance', _family='f1', sql_prompt='Use the orders table',
                   sql='SELECT id FROM orders', _schema=build.table_schema('CREATE TABLE orders (id INT)'))
        donor = dict(id=99, domain='healthcare', _family='shared-donor')
        schema = build.table_schema('CREATE TABLE patients (id INT)')
        train = build.make_records(row, donor, schema, 'different_domain_schema', {'orders'}, 'train')
        other = dict(row, id=2, _family='f2')
        val = build.make_records(other, donor, schema, 'different_domain_schema', {'orders'}, 'val')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            build.audit_records(dict(train=train, val=val))

    def test_changed_input_is_rejected_before_creating_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            with (root / 'prepared/mysql-candidates.parquet').open('ab') as output:
                output.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                build.build_dataset(root)
            self.assertFalse((root / 'abstention-v1').exists())

    def test_saved_system_messages_are_removed_without_changing_examples_or_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            with patch.object(build, 'load_tokenizer', return_value=CharacterTokenizer()):
                initial = build.build_dataset(root, train_pairs=3, val_pairs=3)
            output = root / 'abstention-v1'
            originals = {}
            for split in ('train', 'val'):
                path = output / (split + '.parquet')
                rows = pq.read_table(path).to_pylist()
                originals[split] = rows
                legacy = [dict(r, messages=[dict(role='system', content='Legacy SQL instruction')] + r['messages'])
                          for r in rows]
                pq.write_table(pa.Table.from_pylist(legacy), path)
                initial['files'][path.name].update(bytes=path.stat().st_size, sha256=build.digest(path))
            initial['system_prompt'] = True
            (output / 'manifest.json').write_text(json.dumps(initial))
            with patch.object(build, 'load_tokenizer', return_value=CharacterTokenizer()):
                result = build.remove_system_messages(root)
                again = build.remove_system_messages(root)
            self.assertEqual(result, again)
            self.assertEqual(result['system_messages_removed_in_revision'], 6)
            self.assertFalse(result['system_prompt'])
            self.assertEqual(result['splits'], initial['splits'])
            for split in ('train', 'val'):
                self.assertEqual(pq.read_table(output / (split + '.parquet')).to_pylist(), originals[split])
                self.assertTrue((output / result['historical_backup'] / (split + '.parquet')).exists())

    def test_mixed_bucket_filters_only_controls_and_retains_recoverable_originals(self):
        """The migration must preserve every negative, its target and its split."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            with patch.object(build, 'load_tokenizer', return_value=CharacterTokenizer()):
                initial = build.build_dataset(root, train_pairs=3, val_pairs=3)
            output = root / 'abstention-v1'
            sources = {r['id']: r for r in pq.read_table(root / 'prepared/mysql-candidates.parquet').to_pylist()}
            negatives, mixed = {}, {}
            for split in ('train', 'val'):
                path = output / (split + '.parquet')
                negatives[split] = pq.read_table(path).to_pylist()
                mixed[split] = []
                for negative in negatives[split]:
                    source = sources[negative['source_id']]
                    schema = build.table_schema(source['sql_context'])
                    messages = build.schema_messages(source['sql_prompt'], schema, '<sql>\n' + source['sql'] + '\n</sql>')
                    control = dict(negative, answerable=True, negative_type='answerable_control', missing_tables=[],
                                   schema=schema.text, schema_hash=schema.identity,
                                   provided_schema_source_id=source['id'], provided_schema_domain=source['domain'],
                                   provided_schema_group=negative['source_schema_group'], messages=messages,
                                   conversation_tokens=len(build.render_conversation(messages)) + 1)
                    mixed[split].extend([negative, control])
                pq.write_table(pa.Table.from_pylist(mixed[split]), path)
                initial['files'][path.name].update(rows=len(mixed[split]), bytes=path.stat().st_size,
                                                 sha256=build.digest(path))
            with self.assertRaisesRegex(ValueError, 'Answerable controls'):
                build.audit_records(mixed)
            initial.update(build.audit_records(mixed, allow_controls=True), abstention_only=False)
            (output / 'manifest.json').write_text(json.dumps(initial))
            (output / 'examples.json').write_text(json.dumps(mixed))
            with patch.object(build, 'load_tokenizer', return_value=CharacterTokenizer()):
                result = build.remove_system_messages(root, abstention_only=True)
                again = build.remove_system_messages(root, abstention_only=True)
            self.assertEqual(result, again)
            self.assertEqual(result['answerable_controls_removed'], 6)
            self.assertTrue(result['abstention_only'])
            for split in ('train', 'val'):
                self.assertEqual(pq.read_table(output / (split + '.parquet')).to_pylist(), negatives[split])
                backup = output / result['historical_backup'] / (split + '.parquet')
                self.assertEqual(pq.read_table(backup).to_pylist(), mixed[split])
                self.assertEqual(result['splits'][split]['answerable'], 0)
                examples = json.loads((output / 'examples.json').read_text())[split]
                self.assertTrue(examples)
                self.assertTrue(all(not r['answerable'] for r in examples))


if __name__ == '__main__':
    unittest.main()
