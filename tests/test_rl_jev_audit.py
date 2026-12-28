"""Judge routing never turns uncertainty, contradictions or malformed API data into approval."""
import copy
import tempfile
import io
import json
import os
from unittest.mock import patch
import urllib.error
from pathlib import Path
import unittest
from RL.data_preparation.jev_audit import MODEL, QUESTIONS, api, decision, state_for, validate


def response(label='correct'):
    return dict(model=MODEL,answers={k:dict(choice=label,confidence=.95,
        probabilities={v:(.98 if v==label else .01) for v in ('correct','incorrect','insufficient_context')}) for k in QUESTIONS})


class JevTests(unittest.TestCase):
    def test_oversized_request_preserves_payload_and_enables_long_context(self):
        error=urllib.error.HTTPError('https://api.typesafe.ai/v1/systemone',400,'bad request',{},
            io.BytesIO(b'{"detail":{"error_type":"max_tokens_exceeded"}}'))
        success=io.BytesIO(json.dumps(response()).encode())
        with patch.dict(os.environ,{'TYPESAFE_API_KEY':'test-placeholder'}), patch(
                'urllib.request.urlopen',side_effect=[error,success]) as network:
            payload={'state':{'reference_sql':'SELECT 1'},'questions':QUESTIONS}
            result=api('systemone',payload)
        self.assertTrue(result['_audit_long_context'])
        first=network.call_args_list[0].args[0];second=network.call_args_list[1].args[0]
        self.assertEqual(first.data,second.data)
        self.assertIn('TypeSafe-Danger-Zone-Long-Context'.casefold(),
            [k.casefold() for k in second.headers])

    def test_uncertainty_and_contradictions_are_reviewed(self):
        self.assertEqual(decision(response('insufficient_context')),'needs_review')
        r=response();r['answers']['filters']=response('incorrect')['answers']['filters']
        self.assertEqual(decision(r),'needs_review')
        self.assertEqual(decision(response('incorrect')),'flagged_incorrect_proxy')

    def test_low_confidence_is_not_accepted(self):
        r=response();r['answers']['overall']['confidence']=.1
        self.assertEqual(decision(r),'needs_review')

    def test_nan_and_missing_probabilities_rejected(self):
        for value in [float('nan'),True,1.1]:
            r=response();r['answers']['overall']['confidence']=value
            with self.assertRaises(ValueError):validate(r)
        r=response();del r['answers']['filters']['probabilities']['incorrect']
        with self.assertRaises(ValueError):validate(r)

    def test_source_text_preserved_and_partial_csv_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'people.csv').write_text('name,age\n'+''.join(f'name{i},{i}\n' for i in range(100)))
            row=dict(example_id='a',question='List names.',mysql_schema='CREATE TABLE people(name TEXT, age INT);',
                reference_sql='SELECT name FROM people;',fixture_directory=str(root))
            original=copy.deepcopy(row);s=state_for(row,root)
            self.assertEqual(row,original);self.assertEqual(s['reference_sql'],row['reference_sql'])
            self.assertFalse(s['csv_evidence'][0]['complete']);self.assertEqual(s['csv_evidence'][0]['total_rows'],100)

    def test_fixture_escape_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):state_for(dict(fixture_directory='/etc'),directory)


if __name__=='__main__':unittest.main()
