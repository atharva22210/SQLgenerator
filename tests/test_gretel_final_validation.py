"""Final acceptance requires completed semantic and data-dependent evidence."""
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from RL.data_preparation import jev_audit
from RL.gretel_rl_final.validation import (
    _judge, digest, strength_gate, targeted_mutations, write_json,
)


def response():
    return dict(model=jev_audit.MODEL, answers={name: dict(choice='correct', confidence=.95,
        probabilities={'correct':.98, 'incorrect':.01, 'insufficient_context':.01})
        for name in jev_audit.QUESTIONS})


class GretelFinalValidationTests(unittest.TestCase):
    def test_invalid_mutants_cannot_establish_fixture_strength(self):
        reference = dict(rows=[[['number', '3']]])
        for status in ('invalid', 'equal', 'pending'):
            result = strength_gate(reference, [dict(family='where_remove', status=status)])
            self.assertFalse(result['accepted'])
        self.assertTrue(strength_gate(reference, [dict(family='where_remove', status='changed')])['accepted'])

    def test_empty_and_null_outputs_need_two_changed_families(self):
        for rows in ([], [[['null', '']]]):
            first = [dict(family='where_remove', status='changed')]
            self.assertFalse(strength_gate(dict(rows=rows), first)['accepted'])
            self.assertFalse(strength_gate(dict(rows=rows), first + [dict(family='where_negate', status='changed')])['accepted'])
            self.assertTrue(strength_gate(dict(rows=rows), first + [dict(family='having_remove', status='changed')])['accepted'])

    def test_mutations_target_existing_operations_and_never_count_offset(self):
        mutants = targeted_mutations('SELECT SUM(age) FROM people WHERE age > 18')
        self.assertIn('aggregate_function', {m['family'] for m in mutants})
        self.assertIn('where_remove', {m['family'] for m in mutants})
        self.assertNotIn('+ 1', '\n'.join(m['sql'] for m in mutants))
        self.assertEqual(targeted_mutations('SELECT COUNT(*) FROM people'), [])

    def test_compatible_completed_judge_is_reused_and_decision_recomputed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = dict(example_id='gretel-1', question='List adults.',
                       mysql_schema='CREATE TABLE people(age INT);',
                       reference_sql='SELECT age FROM people WHERE age > 18',
                       fixture_inserts=['INSERT INTO people VALUES (20), (10)'])
            state = jev_audit.state_for(row, root)
            identity = digest(dict(model=jev_audit.MODEL, state=state, questions=jev_audit.QUESTIONS))
            legacy = root / 'legacy/cases'
            write_json(legacy / (identity + '.json'), dict(request_sha256=identity,
                state=state, response=response(), decision='untrusted_stored_decision'))
            with patch('RL.gretel_rl_final.validation._request_jev') as api:
                result = _judge(row, root, time.time()+30, [legacy])
            api.assert_not_called()
            self.assertTrue(result['reused'])
            self.assertEqual(result['decision'], 'accepted_proxy')

    def test_incompatible_judge_state_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = dict(example_id='a', question='Count people.', mysql_schema='CREATE TABLE people(age INT);',
                       reference_sql='SELECT COUNT(*) FROM people')
            state = jev_audit.state_for(row, root)
            identity = digest(dict(model=jev_audit.MODEL, state=state, questions=jev_audit.QUESTIONS))
            legacy = root / 'legacy/cases'
            write_json(legacy / (identity+'.json'), dict(request_sha256=identity,
                state=dict(state, question='Different question'), response=response()))
            with patch('RL.gretel_rl_final.validation._request_jev', return_value=response()) as api:
                result = _judge(row, root, time.time()+30, [legacy])
            api.assert_called_once()
            self.assertFalse(result['reused'])


if __name__ == '__main__':
    unittest.main()
