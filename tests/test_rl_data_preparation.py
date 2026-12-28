"""Source boundaries, scope resolution, duplicate tasks and schema split checks."""
import unittest
import sqlglot
from RL.data_preparation.sources import record
from RL.data_preparation.validation import validate, Rejected, fingerprint, normalized_question
from RL.data_preparation.dedup import deduplicate, split


class RLDataTests(unittest.TestCase):
    def example(self, idx='1', question='What is the total value for all the recorded sales?',
                query='SELECT SUM(x) FROM t', schema='CREATE TABLE t (x INT);', source='spiderman'):
        return validate(record(source, idx, 'db', question, schema, query, 'train'))

    def test_readonly_and_unknown_or_ambiguous_names(self):
        for query in ['DELETE FROM t', 'SELECT missing FROM t', 'SELECT x FROM missing',
                      'SELECT x FROM t a JOIN t b ON a.x=b.x', 'SELECT x INTO OUTFILE \'/tmp/a\' FROM t',
                      'SELECT x FROM t; SELECT x FROM t', 'SELECT SLEEP(5)']:
            with self.subTest(query=query), self.assertRaises((ValueError, sqlglot.errors.SqlglotError)):
                self.example(query=query)

    def test_cte_derived_and_correlated_scopes(self):
        for query in ['WITH c AS (SELECT x FROM t) SELECT x FROM c',
                      'SELECT y.x FROM (SELECT x FROM t) y',
                      'SELECT a.x FROM t a WHERE EXISTS (SELECT 1 FROM t b WHERE b.x=a.x)',
                      'SELECT a.x FROM t a JOIN t b ON a.x=b.x',
                      'SELECT x FROM t UNION SELECT x FROM t']:
            with self.subTest(query=query):
                self.assertEqual(self.example(query=query)['validation']['references'], 'scope_qualified')

    def test_fixture_and_raw_reference_are_preserved(self):
        query = 'SELECT x FROM t WHERE x = 1 /* original */'
        result = self.example(query=query, schema='CREATE TABLE t (x INT); INSERT INTO t VALUES(1);')
        self.assertEqual(result['reference_sql'], query)
        self.assertNotIn('INSERT', result['mysql_schema'])
        self.assertEqual(len(result['fixture_inserts']), 1)
        self.assertEqual(result['validation']['semantic_status'], 'not_reviewed')

    def test_sql_literals_remain_distinct(self):
        a = self.example(query="SELECT x FROM t WHERE x='A'")
        b = self.example(query="SELECT x FROM t WHERE x='a'")
        self.assertNotEqual(a['sql_fingerprint'], b['sql_fingerprint'])

    def test_identical_task_deduplicates_but_common_pattern_does_not(self):
        a = self.example()
        b = self.example(idx='2', question='Tell me the sum of x')
        c = self.example(idx='3', schema='CREATE TABLE t (x INT, another INT);')
        kept, rejected = deduplicate([a, b, c])
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(rejected), 1)

    def test_historical_question_and_schema_matching(self):
        a = self.example()
        kept, rejected = deduplicate([a], [a['question_fingerprint']])
        self.assertFalse(kept)
        short = self.example(question='Count these sales')
        key = fingerprint(short['question_fingerprint']+short['schema_fingerprint'])
        self.assertFalse(deduplicate([short], historical_task_keys=[key])[0])

    def test_official_test_overlap_is_excluded(self):
        a = self.example()
        kept, rejected = deduplicate([a], evaluation=[a])
        self.assertFalse(kept)
        self.assertEqual(rejected[0]['reason'], 'official_evaluation_task_overlap')

    def test_schema_split_is_deterministic_and_disjoint_across_sources(self):
        examples = []
        for i in range(30):
            examples.append(self.example(str(i), schema=f'CREATE TABLE t (x INT, c{i//2} INT);',
                                         query=f'SELECT x FROM t WHERE x={i}',
                                         source='spiderman' if i%2 else 'nvidia'))
        a, b = split(examples, validation_target=6, training_target=20)
        aa, bb = split(list(reversed(examples)), validation_target=6, training_target=20)
        self.assertEqual([r['example_id'] for r in a], [r['example_id'] for r in aa])
        self.assertEqual([r['example_id'] for r in b], [r['example_id'] for r in bb])
        self.assertFalse({r['schema_fingerprint'] for r in a} & {r['schema_fingerprint'] for r in b})
        self.assertEqual(len(b), 6)

    def test_foreign_dialect_is_rejected(self):
        for query in ["SELECT x FROM t WHERE x ILIKE 'abc'", "SELECT strftime('%Y', x) FROM t"]:
            with self.assertRaises(ValueError):
                self.example(query=query)

    def test_qualified_source_database_is_supported_but_cross_database_is_rejected(self):
        row = self.example(schema='CREATE TABLE db.t (x INT);', query='SELECT db.t.x FROM db.t')
        self.assertEqual(row['validation']['static_status'], 'passed')
        with self.assertRaises(ValueError):
            self.example(schema='CREATE TABLE other.t (x INT);')
        with self.assertRaises(ValueError):
            self.example(query='SELECT x FROM other.t')

    def test_similar_questions_with_different_constraints_are_not_deduplicated(self):
        a = self.example('a', question='Show all the recorded values that are equal to one', query='SELECT x FROM t WHERE x=1')
        b = self.example('b', question='Show all the recorded values that are not equal to one', query='SELECT x FROM t WHERE x<>1')
        self.assertEqual(len(deduplicate([a,b])[0]),2)

    def test_structured_judge_validation_and_secondary_sampling(self):
        import tempfile
        from pathlib import Path
        from RL.data_preparation.judge import check_verdict, requests_for
        from RL.data_preparation.sources import jsonl
        value = dict(example_id='id', verdict='correct', confidence=.8, explanation='Requirements match.')
        self.assertEqual(check_verdict(value,'id'),value)
        for bad in [dict(value,example_id='other'),dict(value,confidence=True),dict(value,confidence=2),dict(value,verdict='maybe')]:
            with self.assertRaises(ValueError):
                check_verdict(bad,'id')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            examples = [self.example(str(i), question=f'Question {i}', query=f'SELECT x FROM t WHERE x={i}') for i in range(21)]
            primary = [dict(example_id=r['example_id'], source=r['source'], verdict='uncertain' if i==20 else 'correct') for i,r in enumerate(examples)]
            jsonl(root/'audit/examples.jsonl',examples)
            jsonl(root/'audit/primary.jsonl',primary)
            secondary = requests_for(root,'secondary')
            self.assertEqual(len(secondary),3)
            self.assertIn(examples[20]['example_id'],{r['example_id'] for r in secondary})

    def test_source_difficulty_labels_are_preserved_when_available(self):
        r=record('nvidia',1,'db','Find the total','CREATE TABLE t (x INT);','SELECT SUM(x) FROM t','train',source_difficulty='hard')
        v=validate(r)
        self.assertEqual(v['difficulty'],'hard')
        self.assertEqual(v['difficulty_method'],'source_label')

    def test_official_test_record_cannot_enter_training_split(self):
        r=self.example()
        r['original_split']='test'
        with self.assertRaises(ValueError):
            split([r])

    def test_effectful_fixture_context_cannot_be_silently_discarded(self):
        for text in ['UPDATE t SET x=2;', 'DELETE FROM t;', 'CREATE VIEW v AS SELECT x FROM t;']:
            with self.assertRaises(ValueError):
                self.example(schema='CREATE TABLE t (x INT); INSERT INTO t VALUES(1); '+text)

    def test_execution_preserves_original_sql_except_database_qualifiers(self):
        from RL.data_preparation.execution import remap_database
        query="SELECT /* keep */ db.t.x FROM `db`.`t` WHERE t.x='db.t'"
        expected="SELECT /* keep */ `rl_fixture`.t.x FROM `rl_fixture`.`t` WHERE t.x='db.t'"
        self.assertEqual(remap_database(query),expected)
        unchanged="SELECT x, ROW_NUMBER() OVER (ORDER BY x) AS n FROM t QUALIFY n=1"
        self.assertEqual(remap_database(unchanged),unchanged)

    def test_source_ddl_and_inserts_are_not_transpiled(self):
        schema='CREATE TABLE t (x INTEGER);'
        insert='INSERT INTO t VALUES (1);'
        result=self.example(schema=schema+' '+insert)
        self.assertEqual(result['mysql_schema'],schema)
        self.assertEqual(result['fixture_inserts'],[insert[:-1]])

    def test_malformed_fixture_is_a_record_failure_not_an_infrastructure_crash(self):
        from RL.data_preparation.execution import execute_reference
        result=execute_reference(None,None,dict(mysql_schema='CREATE TABLE t (',
            fixture_inserts=['INSERT INTO t VALUES(1)'],reference_sql='SELECT x FROM t'))
        self.assertEqual(result['execution_status'],'fixture_setup_failed')


if __name__ == '__main__':
    unittest.main()
