"""Database exclusion, deterministic replay and schedule resume boundaries."""
import json
import unittest
from collections import Counter
from SFT.target_domain_adaptation.planning import split_databases,epoch_plan,batches,learning_rate,plan_hash,keys


class PlanningTests(unittest.TestCase):
    def row(self,i,db=None,q=None):
        return dict(example_id=str(i),database_id=str(db if db is not None else i),
                    question=q or f'question {i}',mysql_schema=f'CREATE TABLE t{i}(x int)',
                    difficulty=('easy','medium','hard')[i%3],source='test')

    def test_database_and_repeated_question_stay_together(self):
        rows=[self.row(i) for i in range(30)]
        rows[1]['database_id']=rows[0]['database_id']
        rows[2]['question']=rows[1]['question']
        a,b,_=split_databases(rows,[])
        self.assertEqual(len(a)+len(b),30)
        a_ids={r['example_id'] for r in a}
        self.assertTrue({'0','1','2'}<=a_ids or not {'0','1','2'}&a_ids)
        self.assertFalse({k for r in a for k in keys(r)}&{k for r in b for k in keys(r)})

    def test_validation_overlap_cannot_be_silently_admitted(self):
        with self.assertRaises(ValueError):split_databases([self.row(i) for i in range(10)],[self.row(0)])

    def test_example_share_and_exact_epoch_coverage(self):
        plan=epoch_plan(100,12,1)
        self.assertEqual(Counter(source for source,_ in plan),{'adaptation':100,'replay':25})
        self.assertEqual(sorted(i for s,i in plan if s=='adaptation'),list(range(100)))
        self.assertEqual(plan,epoch_plan(100,12,1))
        self.assertNotEqual(plan,epoch_plan(100,12,2))

    def test_resume_hash_survives_serialization_and_tail_is_not_duplicated(self):
        plan=epoch_plan(103,12,1)
        self.assertEqual(plan_hash(plan),plan_hash(json.loads(json.dumps(plan))))
        packed=batches(plan)
        self.assertEqual([x for group in packed for x in group],plan)
        self.assertGreaterEqual(min(map(len,packed)),2)

    def test_lr_boundaries_and_resume_use_global_update(self):
        self.assertEqual(learning_rate(0,100),0)
        self.assertAlmostEqual(learning_rate(3,100),2e-5)
        self.assertEqual(learning_rate(100,100),0)
        full=[learning_rate(i,100) for i in range(1,101)]
        resumed=[learning_rate(i,100) for i in range(45,101)]
        self.assertEqual(full[44:],resumed)
