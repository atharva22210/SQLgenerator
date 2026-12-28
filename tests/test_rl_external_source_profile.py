import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import sqlglot

from RL.external_source_profile.prepare import training_paths
from RL.external_source_profile.scoring import parseable, reference_matches, summarize_profiles
from RL.external_source_profile.sources import literal, mysql_type, translated


class ExternalSourceProfileTests(unittest.TestCase):
    def test_typed_import_and_translation(self):
        self.assertEqual(mysql_type(pa.decimal128(11, 2)), 'DECIMAL(11,2)')
        self.assertEqual(mysql_type(pa.uint64()), 'BIGINT UNSIGNED')
        self.assertEqual(mysql_type(pa.timestamp('us')), 'DATETIME(6)')
        with self.assertRaises(ValueError):
            mysql_type(pa.timestamp('ns'))
        self.assertEqual(literal(None), 'NULL')
        self.assertEqual(literal(''), "''")
        original = "O'Reilly" + chr(92) + 'n'
        exported = sqlglot.parse_one(literal(original), read='mysql')
        self.assertEqual(exported.this, original)
        sql = translated("""SELECT COUNT(*) FROM "events" WHERE "at" >= TIMESTAMP '2000-01-01 00:00:00'""")
        self.assertIn('CAST(', sql)
        self.assertIn('AS DATETIME', sql)
        self.assertTrue(parseable(sql))

    def test_derived_table_alias_does_not_rewrite_scalar_subquery(self):
        converted = translated('SELECT (SELECT MAX(v) FROM things) FROM (SELECT 1 AS x)')
        self.assertIn('FROM (SELECT 1 AS x) AS derived_0', converted)
        self.assertIn('(SELECT MAX(v) FROM things)', converted)
        self.assertNotIn('(SELECT MAX(v) FROM things) AS', converted)

    def test_manifest_inventory_includes_sft_curriculum_json(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root/'manifest.json'
            manifest.write_text(json.dumps(dict(
                artifacts={'easy-tokenized.json':'hash', 'validation.json':'hash'},
                buckets={'sql/train/zero':{'files':['zero.parquet']}})))
            required, _, inspected = training_paths([root])
            self.assertEqual(required, {root/'easy-tokenized.json', root/'zero.parquet'})
            self.assertEqual(inspected, [str(manifest)])

    def test_cross_engine_parity_requires_duplicate_rows_and_declared_rounding(self):
        wiki = dict(source='wikisql', upstream_rows=[[None], [1], [1]])
        self.assertTrue(reference_matches(wiki, dict(columns=1, rows=[
            [['number', '1']], [['null', '']], [['number', '1']]])))
        self.assertFalse(reference_matches(wiki, dict(columns=1, rows=[
            [['number', '1']], [['null', '']]])))
        verified = dict(source='verified_sql_rewards', answer_type='number',
                        upstream_answer=12.34, round_decimals=2)
        self.assertTrue(reference_matches(verified, dict(columns=1, rows=[[['number', '12.341']]])))
        self.assertFalse(reference_matches(verified, dict(columns=1, rows=[[['number', '12.3451']]])))

    def test_greedy_and_pass_at_k_have_independent_denominators(self):
        def rollout(reward):
            return dict(reward=reward, parseable=True)

        mixed = dict(greedy=rollout(0), samples=[rollout(1)]*4+[rollout(0)]*4)
        unavailable = dict(greedy=rollout(1), samples=[rollout(1)]*7+[rollout(None)])
        result = summarize_profiles([mixed, unavailable])
        self.assertEqual(result['scored_groups'], 1)
        self.assertEqual(result['greedy_accuracy'], .5)
        self.assertEqual(result['pass_at_k']['1'], .5)
        self.assertEqual(result['pass_at_k']['8'], 1)
        self.assertEqual(result['mixed_reward_percentage'], 100)
        self.assertIsNone(summarize_profiles([])['mixed_reward_percentage'])

    def test_only_one_final_mysql_query_counts_as_parseable(self):
        self.assertTrue(parseable('<budget>zero</budget>\n<sql>SELECT 1</sql>'))
        self.assertFalse(parseable('<sql>SELECT 1; SELECT 2</sql>'))
        self.assertFalse(parseable('<sql>CREATE TABLE x (id INT)</sql>'))


if __name__ == '__main__':
    unittest.main()
