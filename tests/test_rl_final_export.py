"""Final pool eligibility, leakage components and untouched inference boundaries."""
import copy
import tempfile
from pathlib import Path
import unittest

from RL.data_preparation.final_export import (classify_pool, connected_database_split,
    describe, finalize, historical_questions, prompt_record, semantic_accepted)


def candidate(key='a',schema='schema-a',database=None,source='spiderman'):
    return dict(example_id=key,source=source,original_split='train',dialect='mysql',
        question='What are the names of people older than eighteen?',
        mysql_schema='CREATE TABLE people (name VARCHAR(20), age INT);',
        reference_sql='SELECT name FROM people WHERE age > 18;',
        schema_fingerprint=schema,sql_fingerprint='sql-'+key,database_id=database,
        difficulty='easy',validation=dict(static_status='passed'))


class Tokenizer:
    eos_token_id=1
    def encode(self,text,add_special_tokens=False):
        return [ord(ch)+10 for ch in text]


class ExportTests(unittest.TestCase):
    def test_native_success_needs_adequate_population(self):
        row=candidate();row['fixture_directory']='/some/real/source'
        sem=dict(accepted=True)
        self.assertEqual(classify_pool(row,sem,dict(execution_status='passed'))[0],None)
        self.assertEqual(classify_pool(row,sem,dict(execution_status='passed',adequate_populated_fixture=True))[0],
            'execution_ready')
        self.assertEqual(classify_pool(row,sem,dict(execution_status='passed',adequate_populated_fixture=False))[0],
            'judge_only')

    def test_failed_execution_never_downgraded(self):
        self.assertIsNone(classify_pool(candidate(),dict(accepted=True),
            dict(execution_status='reference_execution_failed'))[0])
        self.assertIsNone(classify_pool(candidate(),dict(accepted=True),None)[0])
        self.assertEqual(classify_pool(candidate(),dict(accepted=True),
            dict(execution_status='passed_empty_database'))[0],'judge_only')

    def test_missing_semantics_or_explicit_rejection_never_accepted(self):
        self.assertFalse(semantic_accepted(None))
        self.assertFalse(semantic_accepted(dict(accepted=False,decision='accepted_proxy')))
        self.assertIsNone(classify_pool(candidate(),None,None)[0])

    def test_official_test_and_logiccat_excluded(self):
        row=candidate();row['original_split']='test'
        self.assertIsNone(classify_pool(row,dict(accepted=True),None)[0])
        row=candidate(source='logiccat')
        self.assertIsNone(classify_pool(row,dict(accepted=True),None)[0])

    def test_transitive_database_schema_group_cannot_cross_splits(self):
        rows=[candidate('a','s1','db1'),candidate('b','s2','db1'),
              candidate('c','s2','db2'),candidate('d','s3','db3')]
        train,val=connected_database_split(rows,validation_target=1)
        location={r['example_id']:'train' for r in train}|{r['example_id']:'val' for r in val}
        self.assertEqual(location['a'],location['b']);self.assertEqual(location['b'],location['c'])
        self.assertEqual(len(val),1)
        self.assertEqual((train,val),connected_database_split(list(reversed(rows)),validation_target=1))

    def test_prompt_has_same_header_boundary_and_no_reference(self):
        row=candidate();original=copy.deepcopy(row)
        output=prompt_record(row,Tokenizer(),dict(low=300,medium=600,high=1000))
        decoded=''.join(chr(n-10) for n in output['prompt_ids'])
        self.assertTrue(decoded.startswith('User:\nThinking budget: zero'))
        self.assertTrue(decoded.endswith('\n\nAssistant:\n'))
        self.assertNotIn(row['reference_sql'],decoded)
        self.assertEqual(set(output['prompt_variants']),{'zero','low','medium','high'})
        self.assertEqual(row,original)

    def test_finalize_keeps_unique_records_and_preserves_previous_outputs(self):
        row=candidate();sem=[dict(example_id='a',accepted=True,protocol='overall_v1')]
        with tempfile.TemporaryDirectory() as root:
            output=Path(root)/'final'
            exe=[dict(example_id='a',execution_status='passed_empty_database')]
            report=finalize([row],sem,exe,output,Tokenizer(),validation_target=0)
            self.assertEqual(report['training']['rows'],1)
            self.assertEqual(report['training']['reward_modes'],{'judge_only_pending_verifier_validation':1})
            self.assertTrue((output/'completion.json').exists())
            with self.assertRaises(FileExistsError):finalize([row],sem,exe,output,Tokenizer())

    def test_token_distribution_and_visible_history(self):
        self.assertEqual(describe([10,20,30])['median'],20)
        question='How many people have an age greater than eighteen?'
        self.assertEqual(list(historical_questions(dict(messages=[dict(role='user',
            content='Schema:\nx\n\nQuestion:\n'+question)]))),[question])
        self.assertEqual(list(historical_questions(dict(prompt_ids=[1,2,3]))),[])


if __name__=='__main__':unittest.main()
