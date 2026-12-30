"""Check that the layout estimate counts both the first and final waits."""
import unittest

from RL.infrastructure_selection.part_b_gpu_layouts.timing_replay import replay


class LayoutReplayTest(unittest.TestCase):
    def test_slow_learner_limits_overlap_to_one_version(self):
        rows = [dict(optimizer_update=i+1, policy_version=i, generation_s=2,
                     wait_s=1, step_s=7, logging_s=1) for i in range(3)]
        result = replay(rows)
        steps = result['schedule']
        self.assertEqual([r['start_s'] for r in steps], [0, 3, 8])
        self.assertEqual([r['finished_s'] for r in steps], [8, 13, 18])
        self.assertEqual([r['learner_version']-r['sampler_version'] for r in steps], [0,1,1])
        self.assertEqual(result['estimated_async_s'], 6)
        self.assertEqual(result['gpu_seconds_ratio'], 1.5)

    def test_single_update_has_no_overlap(self):
        row = dict(optimizer_update=2, policy_version=1, generation_s=7,
                   wait_s=1, step_s=9, logging_s=1)
        self.assertEqual(replay([row])['estimated_speedup'], 1)
        with self.assertRaises(ValueError):
            replay([row,row])


class ExecutionTest(unittest.TestCase):
    def test_one_use_per_batch_and_version_boundary(self):
        from RL.infrastructure_selection.part_b_gpu_layouts.schedule import run_steps
        for asynchronous in (False, True):
            batches = [{} for _ in range(10)]
            published, learned = [], []

            def sample(batch, step, version):
                self.assertEqual(len(published), version)
                batch['sample'] = step
                return dict(policy_version=version)

            def learn(batch, step):
                self.assertEqual(batch['sample'],step)
                learned.append(step)
                return dict(optimizer_update=step,ratio_mean=1.,outside_clip=0.)

            def publish():
                published.append(learned[-1])
                return 123

            rows = run_steps(batches,asynchronous,sample,learn,publish,lambda rows: None)
            self.assertEqual(learned,list(range(1,11)))
            self.assertEqual(published,learned)
            self.assertEqual([r['lag'] for r in rows],[0]+[int(asynchronous)]*9)

    def test_stale_version_rejected_before_learning(self):
        from unittest.mock import Mock
        from RL.infrastructure_selection.part_b_gpu_layouts.schedule import run_steps
        learner = Mock()
        with self.assertRaisesRegex(ValueError, 'unexpected weights'):
            run_steps([{}],False,lambda *_: dict(policy_version=2),learner,Mock(),Mock())
        learner.assert_not_called()

    def test_async_elapsed_time_includes_last_update_without_double_counting(self):
        from RL.infrastructure_selection.part_b_gpu_layouts.report import summarize
        rows = []
        for i in range(10):
            # The sampler takes 8 s, the learner 2 s, and refresh/logging 1 s.
            start = i*9
            rows.append(dict(optimizer_update=i+1, policy_version=max(0,i-1), tensors=123,
                             sample_start_s=start, sample_end_s=start+8, train_start_s=start+8,
                             learner_end_s=start+10, end_s=start+11 if i==9 else start+17,
                             generation_s=8, wait_s=0, refresh_s=1, train_s=2, responses=512,
                             sampled_tokens=100, peak_gib=4, trained_answers=512, ratio_mean=1.,
                             clip_fraction=0., outside_clip=0., reference_kl=0.))
        stats = summarize(dict(history=rows,mode='async',gpu_elapsed_s=100,wall_s=105),'async')
        self.assertAlmostEqual(stats['warm_s'],(9*9+2)/9)
        self.assertEqual(stats['max_lag'],1)
