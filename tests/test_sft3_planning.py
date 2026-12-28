"""Focused invariants for the new curriculum, not the unchanged model math."""
import unittest
from SFT.easy_medium_curriculum.planning import learning_rate, make_plan, assert_disjoint, plan_hash


class CurriculumTests(unittest.TestCase):
    def pools(self):
        return {s:[dict(example_id=f'{s}-{i}',sequence_length=100,budget=b)
                   for i,b in enumerate(('zero','low','medium','high'))] for s in ('easy','medium','replay')}

    def test_mix_and_replay_budgets(self):
        plan,stats=make_plan(self.pools(),total=160_000,interval=50_000)
        self.assertEqual(stats['source_examples'],dict(easy=896,medium=384,replay=320))
        self.assertEqual(stats['replay_budget_presentations'],dict.fromkeys(('zero','low','medium','high'),80))
        self.assertEqual(stats['input_tokens'],160_000)
        self.assertTrue(all(len(batch)>=2 for stage in plan.values() for batch in stage))

    def test_deterministic_checkpoint_resume_order(self):
        a,stats=make_plan(self.pools(),total=160_000,interval=50_000)
        b,other=make_plan(self.pools(),total=160_000,interval=50_000)
        self.assertEqual(plan_hash(a),plan_hash(b));self.assertEqual(stats,other)
        all_draws=[v for stage in a.values() for batch in stage for v in batch]
        self.assertEqual(len(all_draws),sum(stats['presentations'].values()))
        for stage in a.values():
            for batch in stage:self.assertEqual(len(batch[0::2])+len(batch[1::2]),len(batch))

    def test_budget_never_exceeded(self):
        _,stats=make_plan(self.pools(),total=10_057,interval=5_000)
        self.assertLessEqual(stats['input_tokens'],10_057)
        self.assertLess(stats['unused_token_allowance'],200)

    def test_token_schedule_and_resume(self):
        self.assertEqual(learning_rate(0),0)
        self.assertAlmostEqual(learning_rate(90_000),1e-5)
        self.assertAlmostEqual(learning_rate(180_000),2e-5)
        self.assertEqual(learning_rate(6_000_000),0)
        self.assertEqual(learning_rate(6_500_000),0)
        self.assertLess(learning_rate(3_000_000),learning_rate(500_000))

    def test_hard_and_identity_overlap_rejected(self):
        row=dict(mysql_schema='CREATE TABLE x (a INT)',question='Count x',database_id='x',difficulty='easy')
        with self.assertRaises(ValueError):assert_disjoint(dict(adaptation=[row],validation=[dict(row)]))
        with self.assertRaises(ValueError):assert_disjoint(dict(adaptation=[dict(row,difficulty='hard')]))

    def test_selection_excludes_baselines_and_incomplete_validation(self):
        from SFT.easy_medium_curriculum.report import select_best
        def metric(accuracy,unavailable=0):
            return dict(greedy=dict(execution_accuracy=accuracy,unavailable=unavailable))
        values={-2:metric(.9),0:metric(.8),1:metric(.2),2:metric(.2),3:metric(.7,1)}
        self.assertEqual(select_best(values),1)
        self.assertIsNone(select_best({0:metric(.8),-2:metric(.9)}))

    def test_checkpoint_discovery_ignores_plan_file_and_sorts_numerically(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from SFT.easy_medium_curriculum.audit import checkpoint_directories
        with TemporaryDirectory() as name:
            root=Path(name);(root/'epoch-plans.json').write_text('{}')
            for folder in ('epoch-10','epoch-2','epoch-not-a-segment'):(root/folder).mkdir()
            self.assertEqual([p.name for p in checkpoint_directories(root)],['epoch-2','epoch-10'])


if __name__=='__main__':unittest.main()
