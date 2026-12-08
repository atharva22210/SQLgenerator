"""Guard split boundaries: schema families, prompt variants, and published test."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from pretraining_experiments.sft_data_analysis.analyze import TOKENIZER_SHA256
from pretraining_experiments.sft_data_analysis.chat import digest
from pretraining_experiments.sft_data_analysis.split import (
    assign_groups, budget_for, build_splits, chat_identity, schema_features, sql_groups,
)


class SFTSplitTests(unittest.TestCase):
    def test_final_budget_boundaries(self):
        self.assertEqual([budget_for(n) for n in (1, 400, 401, 450, 451, 1024)],
                         ['low', 'low', 'medium', 'medium', 'high', 'high'])
        for invalid in (0, -1, 1025):
            with self.assertRaises(ValueError):
                budget_for(invalid)

    def test_schema_key_ignores_fixtures_comments_column_order_and_case(self):
        a = 'CREATE TABLE T (a INT, b TEXT); INSERT INTO T VALUES (1, "x");'
        b = 'create table t (b text, a int); -- different fixture\nINSERT INTO t VALUES ("y", 2);'
        self.assertEqual(schema_features(a), schema_features(b))
        self.assertNotEqual(schema_features(a), schema_features('CREATE TABLE other (a INT, b TEXT)'))

    def test_transitive_table_and_answer_links_stay_together(self):
        a, b, c = ('CREATE TABLE a (id INT);', 'CREATE TABLE b (id INT);', 'CREATE TABLE c (id INT);')
        rows = [dict(id=i, sql_context=context, sql=sql, sql_prompt=f'Question {i}')
                for i, context, sql in ((0, a, 'SELECT 0;'), (1, a+b, 'SELECT 1;'),
                                        (2, b, 'SELECT 2;'), (3, c, 'select 0;'),
                                        (4, 'CREATE TABLE d (id INT);', 'SELECT 4;'))]
        groups = sql_groups(rows)
        self.assertEqual(len({groups[i] for i in range(4)}), 1)
        self.assertNotEqual(groups[0], groups[4])
        self.assertEqual(groups, sql_groups(list(reversed(rows))))

    def test_assignment_is_deterministic_grouped_and_balanced(self):
        groups = {f'g{i}': Counter(low=1, medium=1, high=1) for i in range(100)}
        chosen = assign_groups(groups, 'fixture')
        self.assertEqual(chosen, assign_groups(dict(reversed(list(groups.items()))), 'fixture'))
        self.assertEqual(Counter(chosen.values()), {'train': 90, 'val': 10})

    def test_chat_variants_group_together_without_deleting_case_sensitive_answers(self):
        a = [dict(role='user', content='Write code'), dict(role='assistant', content='X = 1')]
        b = [dict(role='user', content=' WRITE  CODE '), dict(role='assistant', content='x = 1')]
        group_a, hash_a = chat_identity(a)
        group_b, hash_b = chat_identity(b)
        self.assertEqual(group_a, group_b)
        self.assertNotEqual(hash_a, hash_b)

    def fixture(self, root):
        """Small source bundle with all budgets, a missing trace, and chat leakage."""
        rows, measured = [], []
        for i in range(31):
            family, category = (i // 3, i % 3) if i < 30 else (0, None)
            rows.append(dict(id=i, sql_prompt=f'Question {i}',
                             sql_context=f'CREATE TABLE t{family} (id INT); INSERT INTO t{family} VALUES (123);',
                             sql=f'SELECT {i} FROM t{family};',
                             reasoning_trace=json.dumps({'reasoning_steps': [f'Trace {i}']}) if i < 30 else None,
                             dataset_revision='fixture', source_split='train', source_index=i))
            measured.append(dict(source_id=i, reasoning_tokens=(300, 425, 500)[category] if i < 30 else None,
                                 reasoning_parse_status='decoded' if i < 30 else 'missing'))
        (root / 'prepared').mkdir()
        (root / 'analysis/sql').mkdir(parents=True)
        (root / 'analysis/chat').mkdir()
        sql_path = root / 'prepared/mysql-candidates.parquet'
        audit_path = root / 'analysis/sql/sql-tokenized.parquet'
        pq.write_table(pa.Table.from_pylist(rows), sql_path)
        pq.write_table(pa.Table.from_pylist(measured), audit_path)

        def entry(path):
            return dict(bytes=path.stat().st_size, sha256=digest(path))

        (root / 'source-manifest.json').write_text(json.dumps(dict(
            workspace='ansh251', tokenizer_sha256=TOKENIZER_SHA256,
            files={'prepared/mysql-candidates.parquet': entry(sql_path)})))
        (root / 'analysis/sql/analysis-manifest.json').write_text(json.dumps(dict(
            files={'sql-tokenized.parquet': entry(audit_path)})))
        manifests = []

        def conversation(question, answer='Answer'):
            return dict(source='fixture', messages=[dict(role='user', content=question),
                                                   dict(role='assistant', content=answer)])

        for split in ('train', 'test'):
            records = ([conversation(f'Prompt {i}') for i in range(30)] +
                       [conversation('Prompt 0'), conversation('Prompt 0', 'Another answer'),
                        conversation('Published test question'), conversation('Too long')]
                       if split == 'train' else [conversation('Published test question')])
            path = root / (split + '.parquet')
            pq.write_table(pa.Table.from_pylist(records), path)
            manifests.append(dict(path=path.name, split=split, **entry(path)))
            sizes = [dict(row=i, source='fixture', conversation_tokens=5000 if r['messages'][0]['content'] == 'Too long' else 100,
                          assistant_content_tokens=10) for i, r in enumerate(records)]
            pq.write_table(pa.Table.from_pylist(sizes), root / f'analysis/chat/{split}-lengths.parquet')
        (root / 'chat-source-manifest.json').write_text(json.dumps(dict(files=manifests)))

    def test_end_to_end_files_counts_and_no_family_or_prompt_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            report = build_splits(root)
            output = root / 'splits-v1'
            self.assertTrue(report['thresholds_finalized'])
            self.assertEqual(report['sql']['tasks'], 31)
            self.assertEqual(report['sql']['supplied_traces'], 30)
            self.assertEqual(report['sql']['missing_traces'], 1)
            self.assertEqual(report['chat']['excluded'], {
                'train/duplicate': 1, 'train/published_test_prompt': 1, 'train/over_context': 1})
            for family in ('low', 'medium', 'high'):
                self.assertEqual(sum(report['files'][f'sql/{split}/{family}.parquet']['rows']
                                     for split in ('train', 'val')), 10)
            assignments = pq.read_table(output / 'sql/task-assignments.parquet').to_pylist()
            task_split = {r['source_id']: r['split'] for r in assignments}
            for split in ('train', 'val'):
                for row in pq.read_table(output / f'sql_optional_zero/{split}.parquet').to_pylist():
                    self.assertEqual(task_split[row['source_id']], split)
                    self.assertEqual(row['reasoning_tokens'], 0)
            chat_groups = {}
            for split in ('train', 'val', 'test'):
                rows = pq.read_table(output / f'smoltalk/{split}.parquet').to_pylist()
                chat_groups[split] = {r['group_id'] for r in rows}
            self.assertFalse(chat_groups['train'] & chat_groups['val'])
            self.assertFalse(chat_groups['train'] & chat_groups['test'])
            self.assertFalse(chat_groups['val'] & chat_groups['test'])
            for path, meta in report['files'].items():
                self.assertEqual(digest(output / path), meta['sha256'])
            with self.assertRaises(FileExistsError):
                build_splits(root)

    def test_changed_source_is_rejected_before_outputs_are_created(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            with (root / 'prepared/mysql-candidates.parquet').open('ab') as source:
                source.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                build_splits(root)
            self.assertFalse((root / 'splits-v1').exists())


if __name__ == '__main__':
    unittest.main()
