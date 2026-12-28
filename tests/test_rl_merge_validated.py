import copy
import unittest
from RL.data_preparation.merge_validated_rl import normalize_evidence

def generated():
    return dict(source='generated_sql_first',accepted=True,semantic_validation=dict(status='approved',
        response=dict(model='jev-1.16.0',answers=dict(overall=dict(choice='correct',confidence=.9,probabilities={'correct':.95})))),
        execution_validation=dict(execution_status='passed',adequate_populated_fixture=True,result_rows=3,reference_result_sha256='a'),
        mutation_validation=dict(status='passed',meaningful=True,reference_and_mutant_differ=True,mutant_sql='SELECT 2',mutant_result_sha256='b'))

class MergeTests(unittest.TestCase):
    def test_saved_evidence_adapts_without_mutating_original(self):
        r=generated();before=copy.deepcopy(r);result=normalize_evidence(r)
        self.assertEqual(r,before);self.assertTrue(result['semantic_validation']['accepted'])
        self.assertTrue(result['mutation_validation']['output_different'])

    def test_equal_or_missing_hashes_do_not_create_a_pass(self):
        for value in ['a',None]:
            r=generated();r['mutation_validation']['mutant_result_sha256']=value
            with self.assertRaises(ValueError):normalize_evidence(r)

    def test_explicit_failure_overrides_alias(self):
        r=generated();r['semantic_validation']['accepted']=False
        with self.assertRaises(ValueError):normalize_evidence(r)
        r=generated();r['mutation_validation']['output_different']=False
        with self.assertRaises(ValueError):normalize_evidence(r)

    def test_low_probability_and_missing_native_are_rejected(self):
        r=generated();r['semantic_validation']['response']['answers']['overall']['probabilities']['correct']=.6
        with self.assertRaises(ValueError):normalize_evidence(r)
        r=generated();r['execution_validation']['adequate_populated_fixture']=False
        with self.assertRaises(ValueError):normalize_evidence(r)

if __name__=='__main__':unittest.main()
