"""Domain holdout must purge cross-domain families, not leak their extra labels."""
import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from tests import test_sft_splits as fixtures
from pretraining_experiments.sft_data_analysis.chat import digest
from pretraining_experiments.sft_data_analysis.domain_split import (
    build_domain_split, heldout_domains, plan_domains,
)
from pretraining_experiments.sft_data_analysis.split import build_splits


class DomainSplitTests(unittest.TestCase):
    def test_domain_selection_is_reproducible_and_disjoint(self):
        domains = [f'domain{i}' for i in range(100)]
        chosen = heldout_domains(domains)
        self.assertEqual(len(chosen), 10)
        self.assertEqual(chosen, heldout_domains(reversed(domains)))
        with self.assertRaises(ValueError):
            heldout_domains(['only-one'])
        with self.assertRaises(ValueError):
            heldout_domains(['', 'valid'])

    def test_cross_domain_family_is_excluded_from_train_not_added_to_val(self):
        rows = [dict(id=i, domain=d, sql_complexity='basic SQL')
                for i, d in enumerate(('healthcare', 'finance', 'finance'))]
        old = [dict(source_id=i, schema_group=g, budget='low')
               for i, g in enumerate(('shared', 'shared', 'unique'))]
        result = plan_domains(rows, old, {'healthcare'})
        self.assertEqual([r['split'] for r in result], ['val', 'excluded', 'train'])
        self.assertEqual(result[1]['exclusion_reason'], 'family_in_validation')
        self.assertEqual({r['domain'] for r in result if r['split'] == 'val'}, {'healthcare'})

    def fixture(self, root):
        """Build a small v1 with one positive and one missing-trace bridge task."""
        fixtures.SFTSplitTests().fixture(root)
        source = root / 'prepared/mysql-candidates.parquet'
        rows = pq.read_table(source).to_pylist()
        labels = [f'domain{i}' for i in range(10)]
        selected = next(iter(heldout_domains(labels)))
        labels.remove(selected)
        labels.insert(0, selected)
        for row in rows:
            row['domain'] = labels[row['id'] // 3] if row['id'] < 30 else labels[1]
            row['sql_complexity'] = 'basic SQL'
        bridge = dict(rows[0], id=31, source_index=31, domain=labels[1],
                      sql_prompt='Bridge question', sql='SELECT 31 FROM t0;')
        rows.append(bridge)
        pq.write_table(pa.Table.from_pylist(rows), source)
        audit = root / 'analysis/sql/sql-tokenized.parquet'
        measured = pq.read_table(audit).to_pylist()
        measured.append(dict(source_id=31, reasoning_tokens=500, reasoning_parse_status='decoded'))
        pq.write_table(pa.Table.from_pylist(measured), audit)
        for path, manifest, key in ((source, root / 'source-manifest.json', 'prepared/mysql-candidates.parquet'),
                                    (audit, root / 'analysis/sql/analysis-manifest.json', 'sql-tokenized.parquet')):
            data = json.loads(manifest.read_text())
            data['files'][key] = dict(bytes=path.stat().st_size, sha256=digest(path))
            manifest.write_text(json.dumps(data))
        build_splits(root)
        return selected

    def test_new_split_separates_domains_and_families_and_references_original_chat(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reserved = self.fixture(root)
            old_manifest = (root / 'splits-v1/manifest.json').read_bytes()
            report = build_domain_split(root)
            output = root / 'splits-domain-v2'
            self.assertEqual(report['sql']['domain_lists']['val'], [reserved])
            self.assertEqual(report['sql']['domain_overlap'], 0)
            self.assertEqual(report['sql']['family_overlap'], 0)
            self.assertEqual(report['sql']['task_counts'], {'train': 27, 'val': 3, 'excluded': 2})
            self.assertEqual(report['sql']['trace_counts'], {'train': 27, 'val': 3, 'excluded': 1})
            self.assertEqual((root / 'splits-v1/manifest.json').read_bytes(), old_manifest)
            self.assertFalse((output / 'smoltalk/train.parquet').exists())
            self.assertEqual(report['files']['smoltalk/train.parquet']['path'], 'splits-v1/smoltalk/train.parquet')
            for logical, meta in report['files'].items():
                self.assertEqual(digest(root / meta['path']), meta['sha256'])
                if logical.startswith('sql/train/'):
                    rows = pq.read_table(root / meta['path']).to_pylist()
                    self.assertTrue(all(r['domain'] != reserved for r in rows))
                if logical.startswith('sql/val/'):
                    rows = pq.read_table(root / meta['path']).to_pylist()
                    self.assertTrue(all(r['domain'] == reserved for r in rows))
            decisions = pq.read_table(output / 'sql/task-assignments.parquet').to_pylist()
            self.assertEqual({r['source_id'] for r in decisions if r['split'] == 'excluded'}, {30, 31})
            with self.assertRaises(FileExistsError):
                build_domain_split(root)

    def test_tampered_base_assignments_are_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            with (root / 'splits-v1/sql/task-assignments.parquet').open('ab') as out:
                out.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                build_domain_split(root)
            self.assertFalse((root / 'splits-domain-v2').exists())

    def test_domain_planning_rejects_incomplete_or_duplicate_task_assignments(self):
        rows = [dict(id=i, domain=str(i), sql_complexity='basic SQL') for i in range(2)]
        old = [dict(source_id=i, schema_group=str(i), budget='low') for i in range(2)]
        with self.assertRaises(ValueError):
            plan_domains(rows, old[:1], {'0'})
        with self.assertRaises(ValueError):
            plan_domains(rows, [old[0], old[0]], {'0'})


if __name__ == '__main__':
    unittest.main()
