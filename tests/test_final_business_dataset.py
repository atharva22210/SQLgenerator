import unittest
from collections import Counter
from unittest.mock import Mock

from RL.external_source_profile.business_pilot.sources import NAMES, compact_query
from RL.external_source_profile.final_business.export import source_schedule, templates, verify_split
from RL.external_source_profile.final_business.prepare import arrange
from RL.external_source_profile.final_business.profile import guarded_batch
from RL.external_source_profile.final_business.screen import mutations


class FinalBusinessDatasetTests(unittest.TestCase):
    def test_nominal_cycle_keeps_exact_mixture_with_shortfalls(self):
        train = [dict(source=source,example_id=f'{source}-{i}') for source,count in
                 zip(NAMES,(350,100),strict=True) for i in range(count)]
        schedule = source_schedule(train)
        ids = schedule['nominal_cycle_prompt_ids']
        self.assertEqual(len(ids),2000)
        self.assertEqual(len(set(ids)),450)
        for offset in range(0,2000,5):
            self.assertEqual(Counter(e.rsplit('-',1)[0] for e in ids[offset:offset+5]),
                             {NAMES[0]:3,NAMES[1]:2})
        self.assertEqual(schedule['sources'][NAMES[1]]['repeat_draws'],700)

    def test_shop_disjointness_masks_literal_values_without_requiring_database_split(self):
        base = dict(source=NAMES[1],database_id='shop_sql_published',schema_fingerprint='a')
        a = dict(base,example_id='x',question="How many customers are from France?",
                 reference_sql="SELECT COUNT(*) FROM customers WHERE country = 'France'")
        b = dict(base,example_id='y',question="How many customers are from Canada?",
                 reference_sql="SELECT COUNT(*) AS n FROM customers WHERE country = 'Canada'")
        c = dict(base,example_id='z',question='What is the highest product price?',
                 reference_sql='SELECT MAX(price) FROM products')
        self.assertEqual(templates(a),templates(b))
        with self.assertRaisesRegex(ValueError,'crossed'):
            verify_split([a],[b])
        verify_split([a],[c])

    def test_parser_failure_recovers_other_saved_queries_without_bypassing_verifier(self):
        parser_error = AttributeError("'NoneType' object has no attribute 'error_messages'")
        verifier = Mock()
        verifier.verify_batch.side_effect = parser_error
        first = dict(example_id='a',rollout_id='0',response='SELECT 1')
        second = dict(example_id='b',rollout_id='1',response='unclassifiable')
        verifier.verify_one.side_effect = [dict(example_id='a',rollout_id='0',reward=1),parser_error]
        result = guarded_batch(verifier,[first,second],'validation')
        self.assertEqual([row['reward'] for row in result],[1,None])
        self.assertEqual(result[1]['failure_reason'],'sql_parser_internal_error')
        self.assertEqual([call.args for call in verifier.verify_one.call_args_list],
                         [(first,'validation'),(second,'validation')])
        verifier.verify_batch.side_effect = AttributeError('unrelated failure')
        with self.assertRaises(AttributeError):
            guarded_batch(verifier,[first],'validation')

    def test_moderate_queue_and_wrong_projection_mutation(self):
        rows = [dict(source_id=k,curriculum=g,prompt_tokens=71,columns=4) for k,g in
                [('a','basic'),('b','moderate'),('c','basic'),('d','projection')]]
        self.assertEqual([r['source_id'] for r in arrange(rows)], ['a','b','c','d'])
        better, tables = compact_query('SELECT x.a FROM a x JOIN b y ON x.id=y.id', 'mysql')
        self.assertEqual(tables,{'a','b'})
        tests = mutations(dict(reference_sql='SELECT name FROM players',
                               mysql_schema='CREATE TABLE players (name TEXT, city TEXT, age INT);',
                               curriculum='projection',tables=1))
        self.assertEqual({r['family'] for r in tests},{'projection_wrong_column'})
        self.assertEqual(len(tests),2)


if __name__=='__main__':
    unittest.main()
