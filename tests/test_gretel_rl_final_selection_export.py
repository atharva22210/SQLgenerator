"""Focused invariants at text-overlap, schema-split and freeze boundaries."""
from array import array
import json
import hashlib
from pathlib import Path
import tempfile
import unittest

from RL.gretel_rl_final.selection import CandidateOverlap, diverse_order, historical_values
from RL.gretel_rl_final.export import freeze


class FinalGretelTests(unittest.TestCase):
    def test_exact_literal_and_near_duplicate_evidence(self):
        candidates={'exact':'List every customer in the city',
            'literal':'Find products with a price above 10',
            'near':'List every customer who placed orders during the month of January'}
        index=CandidateOverlap(candidates)
        index.observe('LIST every customer in the city!','sft')
        index.observe('Find products with a price above 20','test')
        index.observe('List every customer who placed orders during the month of February','rl')
        self.assertEqual(index.hits['exact']['reason'],'normalized_question')
        self.assertEqual(index.hits['literal']['reason'],'literal_template')
        self.assertEqual(index.hits['near']['reason'],'word_trigram_jaccard')
        self.assertEqual(index.hits['near']['path'],'rl')

    def test_history_does_not_traverse_token_arrays(self):
        values=list(historical_values(dict(source_id='a',prompt_ids=[dict(question='hidden')],
            messages=[dict(role='user',content='Schema:\nx\n\nQuestion:\nHow many rows?')])))
        self.assertEqual(values,[('id','a'),('question','How many rows?')])

    def test_strata_include_operations_from_each_difficulty(self):
        rows=[dict(source_id=str(n),difficulty='hard' if n>2 else 'easy',
            operation_flags=dict(join=n%2==0)) for n in range(6)]
        result=diverse_order(rows)
        self.assertEqual(len({(r['difficulty'],r['operation_flags']['join']) for r in result[:4]}),4)
        self.assertEqual(result,diverse_order(list(reversed(rows))))

    def row(self,split='train',key='a',schema='s'):
        return dict(example_id=key,source_id=key,source='gretel',database_id='db'+schema,
            schema_fingerprint=schema,verifier_split=split,mysql_schema='CREATE TABLE t(x INT);',
            fixture_inserts=['INSERT INTO t VALUES (1)'],question='How many rows?',
            reference_sql='SELECT COUNT(*) FROM t',prompt_ids=[4,5,6],difficulty='easy')

    def test_freeze_keeps_prompts_and_marks_failed_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            report=freeze(root,[self.row()],profile=dict(grpo_ready=False))
            self.assertEqual(report['status'],'frozen_not_grpo_ready')
            tokens=array('I');tokens.frombytes((root/'frozen/train.prompt_ids.bin').read_bytes())
            self.assertEqual(list(tokens),[4,5,6])
            prompt=json.loads((root/'frozen/train.prompts.jsonl').read_text())
            self.assertNotIn('reference_sql',prompt)
            fixture=next((root/'frozen/fixtures').glob('*.sql'))
            self.assertEqual(fixture.stat().st_mode&0o222,0)
            self.assertTrue((root/'frozen/completion.json').exists())
            with self.assertRaises(FileExistsError):freeze(root,[])

    def test_freeze_rejects_schema_leakage_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'crosses'):
                freeze(Path(directory),[self.row(),self.row('validation','b')])
            self.assertFalse((Path(directory)/'frozen').exists())
            with self.assertRaisesRegex(ValueError,'Repeated'):
                freeze(Path(directory),[self.row(),self.row()])

    def test_supplemental_overlap_prevents_freezing_known_duplicate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'supplemental-overlap.json').write_text(json.dumps(dict(
                coverage_complete=True,excluded_example_ids=['a'])))
            with self.assertRaisesRegex(ValueError,'Supplemental historical overlap'):
                freeze(root,[self.row()])
            self.assertFalse((root/'frozen').exists())

    def test_ready_requires_complete_visible_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'overlap-report.json').write_text(json.dumps(dict(coverage_complete=True)))
            cache=root/'references/train/a.json';cache.parent.mkdir(parents=True)
            result=dict(rows=[[1]],columns=['n'])
            cache.write_text(json.dumps(dict(identity=dict(split='train',example_id='a',reference_sql='SELECT COUNT(*) FROM t'),result=result,
                result_sha256=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest())))
            self.assertTrue(freeze(root,[self.row()],profile=dict(grpo_ready=True))['grpo_ready'])


if __name__=='__main__':unittest.main()
