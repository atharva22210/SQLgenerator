"""Pure verifier boundary tests; native integration is run in the MySQL image."""
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from sqlglot.errors import SqlglotError
from RL.verifier.policy import guard,extract_sql,typed_row,equal,UnsafeSQL,UnsupportedReference,rewrite_database
from RL.verifier.service import Verifier,Limits,InfrastructureError


class PolicyTests(unittest.TestCase):
    def test_sql_formats_do_not_shape_reward(self):
        self.assertEqual(extract_sql('<budget>zero</budget>\n<sql>SELECT 1</sql>'),('SELECT 1',True))
        self.assertEqual(extract_sql('<budget>low</budget><think>SELECT wrong</think><sql>SELECT 1</sql>'),('SELECT 1',True))
        self.assertEqual(extract_sql('SELECT 1'),('SELECT 1',False))
        self.assertEqual(extract_sql('<sql>SELECT 1</sql>'),('SELECT 1',False))
        with self.assertRaises(UnsafeSQL):extract_sql('<sql>SELECT 1</sql><sql>SELECT 2</sql>')
        with self.assertRaises(UnsafeSQL):extract_sql('<think>SELECT 1')

    def test_readonly_grammar_is_allowed(self):
        for sql in ['SELECT 1','WITH a AS (SELECT 1 AS x) SELECT x FROM a',
                    'SELECT x FROM t UNION ALL SELECT x FROM t',
                    'SELECT * FROM t WHERE x>(SELECT AVG(x) FROM t)',
                    'SELECT ROW_NUMBER() OVER (ORDER BY x) FROM t']:
            guard(sql)

    def test_side_effects_rejected(self):
        for sql in ['DELETE FROM t','SELECT 1; SELECT 2','SELECT * FROM t FOR UPDATE',
                    "SELECT 1 INTO OUTFILE '/tmp/x'",'SELECT SLEEP(3)','SELECT BENCHMARK(9,1)',
                    "SELECT GET_LOCK('x',1)",'SELECT @x:=2','SELECT @@max_execution_time',
                    'SELECT /*+ MAX_EXECUTION_TIME(0) */ 1','SELECT /*!50000 1 */ 2',
                    'SELECT malicious_udf(1)','SELECT * FROM information_schema.tables','SELECT * FROM other.t']:
            with self.subTest(sql=sql),self.assertRaises((UnsafeSQL,ValueError,SqlglotError)):
                guard(sql)

    def test_nondeterministic_results_are_explicit(self):
        for sql in ['SELECT RAND()','SELECT NOW()','SELECT UUID()']:
            with self.assertRaises(UnsupportedReference):guard(sql)

    def test_deep_model_sql_does_not_abort_batch(self):
        # A real sampled malformed response exposed SQLGlot's Python recursion
        # boundary. This is a bounded parser rejection, never a batch exception.
        with self.assertRaisesRegex(UnsafeSQL,'sql_parser_recursion_limit'):
            guard('SELECT '+('COALESCE('*250)+'1'+(',1)'*250))

    def test_database_rewrite_preserves_literal_and_other_sql(self):
        sql="SELECT source.t.x, 'source.t' FROM source.t"
        guard(sql,'source')
        self.assertEqual(rewrite_database(sql,'rl_ab'),"SELECT `rl_ab`.t.x, 'source.t' FROM `rl_ab`.t")

    def test_typed_multisets_column_positions_and_nulls(self):
        def result(rows,cols=2):return dict(columns=cols,rows=[typed_row(r) for r in rows])
        a=result([(1,None),(Decimal('1.00'),None),(2,'x')])
        b=result([(2,'x'),(1.,None),(1,None)])
        self.assertTrue(equal(a,b,False));self.assertFalse(equal(a,b,True))
        self.assertFalse(equal(a,result([(1,None),(2,'x')]),False))
        self.assertFalse(equal(result([(None,0)]),result([(0,None)]),False))
        self.assertFalse(equal(result([],1),result([],2),False))
        self.assertFalse(equal(result([(1,'1')]),result([('1',1)]),False))
        self.assertFalse(equal(result([(Decimal('1.00000000000001'),None)]),result([(1,None)]),False))
        tied=result([(1,'a'),(1,'b'),(2,'c')]);alternate=result([(1,'b'),(1,'a'),(2,'c')])
        self.assertTrue(equal(tied,alternate,True,[0]))
        self.assertFalse(equal(tied,result([(2,'c'),(1,'a'),(1,'b')]),True,[0]))

    def test_reference_sort_only_counts_when_question_or_row_selection_requires_it(self):
        key = ('train', 'city_counts')
        grouped = 'SELECT city, COUNT(*) FROM customers GROUP BY city'
        sorted_rows = dict(columns=2, column_names=['city', 'COUNT(*)'], rows=[
            typed_row(('Austin', 2)), typed_row(('Denver', 3)), typed_row(('Denver', 3)),
        ])
        reversed_rows = dict(sorted_rows, rows=list(reversed(sorted_rows['rows'])))
        top = 'SELECT city FROM customers ORDER BY city LIMIT 1'
        cases = [
            ('How many customers signed up in each city last month?', grouped + ' ORDER BY city',
             grouped, sorted_rows, reversed_rows, 1),
            ('List customer counts by city, sorted by city.', grouped + ' ORDER BY city',
             grouped, sorted_rows, reversed_rows, 0),
            (None, grouped + ' ORDER BY city', grouped, sorted_rows, reversed_rows, 0),
            ('Show one city.', top, 'SELECT city FROM customers ORDER BY city DESC LIMIT 1',
             dict(columns=1, rows=[typed_row(('Austin',))]),
             dict(columns=1, rows=[typed_row(('Denver',))]), 0),
            ('Which cities have customers?', 'SELECT city FROM customers ORDER BY signup_date',
             'SELECT city FROM customers', dict(columns=1, rows=[typed_row(('Austin',)), typed_row(('Denver',))]),
             dict(columns=1, rows=[typed_row(('Denver',)), typed_row(('Austin',))]), 1),
        ]
        with TemporaryDirectory() as tmp:
            v = object.__new__(Verifier)
            v.cache_directory = Path(tmp)
            v.limits = Limits()
            v.mysql_version = 'test'
            v.stats = dict(cache_reused=0, cache_created=0)
            for question, reference, candidate, expected, actual, reward in cases:
                with self.subTest(question=question, reference=reference):
                    v.records = {key: dict(question=question, reference_sql=reference, _fixture_version='fixture')}
                    v.references, v.unavailable = {}, {}
                    with patch.object(v, '_retry_execute', return_value=expected):
                        v._prepare_reference(key)
                    with patch.object(v, '_retry_execute', return_value=actual):
                        result = v.verify_one(dict(example_id=key[1], response=candidate), key[0])
                    self.assertEqual(result['reward'], reward)
            # The first three cases use the same cache while deriving a fresh
            # comparison mode from each question.
            self.assertEqual(v.stats['cache_reused'], 2)

    def test_infrastructure_never_becomes_zero_reward(self):
        v=object.__new__(Verifier);key=('train','x');v.records={key:dict(database_id='')}
        v.references={key:dict(result=dict(columns=1,rows=[typed_row([1])]),ordered=False)};v.unavailable={}
        with patch.object(v,'_retry_execute',side_effect=InfrastructureError('server_down')):
            r=v.verify_one(dict(example_id='x',rollout_id=7,response='<sql>SELECT 1</sql>'),'train')
        self.assertIsNone(r['reward']);self.assertEqual(r['execution_status'],'unavailable')
        self.assertEqual(r['rollout_id'],7)

    def test_sql_errors_require_a_valid_reference_and_candidate_execution(self):
        from unittest.mock import Mock
        import pymysql

        v = object.__new__(Verifier)
        key = ('train', 'x')
        v.limits = Limits()
        v.records = {key: dict(database_id='', _credentials=dict(database='sandbox'))}
        item = dict(example_id='x', rollout_id=1, response='SELECT 1')
        for code in (1327, 1525, 3029):
            with self.subTest(code=code), patch.object(v, '_connect') as connect:
                v.references = {}
                v.unavailable = {key: 'mysql_error_'+str(code)}
                self.assertIsNone(v.verify_one(item, 'train')['reward'])
                connect.assert_not_called()
                v.references[key] = dict(result={}, ordered=False)
                cursor = Mock()
                connect.return_value.cursor.return_value = cursor
                error = pymysql.OperationalError(code, 'test')
                cursor.execute.side_effect = error
                self.assertIsNone(v.verify_one(item, 'train')['reward'])
                # Three session statements succeed, then MySQL rejects the SQL.
                cursor.execute.side_effect = [None, None, None, error]
                result = v.verify_one(item, 'train')
                self.assertEqual(result['reward'], 0)
                self.assertEqual(result['failure_reason'], 'mysql_error_'+str(code))

    def test_broken_date_call_only_penalizes_its_own_rollout(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        v = object.__new__(Verifier)
        key = ('train', 'x')
        v.limits = Limits()
        v.slots = threading.BoundedSemaphore(32)
        v.records = {key: dict(database_id='')}
        result = dict(columns=1, rows=[typed_row([1])])
        v.references = {key: dict(result=result, ordered=False)}
        queries = ['SELECT 1', "SELECT DATE_SUB(CONCAT('a', 'b'))", 'SELECT DATE_ADD()', 'SELECT 1']
        items = [dict(example_id='x', rollout_id=i, response=q) for i, q in enumerate(queries)]
        with ThreadPoolExecutor(2) as v.pool, patch.object(v, '_retry_execute', return_value=result) as execute:
            scored = v.verify_batch(items)
            self.assertEqual([r['reward'] for r in scored], [1, 0, 0, 1])
            self.assertEqual(execute.call_count, 2)
        guard('SELECT DATE_ADD(d, INTERVAL 1 DAY) FROM t')
        with patch('RL.verifier.policy.statements', side_effect=AttributeError(
                "'NoneType' object has no attribute 'error_messages'")):
            with self.assertRaises(AttributeError):
                guard("SELECT 'DATE_ADD()'")

    def test_invalid_limits(self):
        with self.assertRaises(ValueError):Limits(workers=0)
        with self.assertRaises(ValueError):Limits(max_rows=True)

if __name__=='__main__':unittest.main()
