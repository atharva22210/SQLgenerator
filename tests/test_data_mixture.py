"""Check mixture controls and analysis before spending GPU time."""
from copy import deepcopy
import random
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from data.dataloader import make_batch
from pretraining_experiments.data_mixture.analysis import compare_runs, summarize_run
from pretraining_experiments.data_mixture.plan import baseline_config, experiment_plan
from pretraining_experiments.data_mixture.launch import verify_mixture_history
from training.config import TrainConfig, checkpoint_config_matches
from training.schedules import learning_rate
from training.tracking import curve_payload, define_metrics


class UnequalLengthCorpus:
    """SQL documents are four times as long to expose probability/token confusion."""

    def sample(self, kind, rng, length, *, first_slice=True):
        return ([2] * 7 + [9] if kind == 'sql' else [1, 9])[:length]


def measured_fixture(case, sql_loss):
    """Synthetic analysis input only; these numbers are never experiment results."""
    history = [dict(optimizer_update=step, tokens_seen=step * 32768,
                    **{'data/observed_sql_token_fraction': .6})
               for step in range(1, 1001)]
    for step in (800, 1000):
        history[step - 1].update({'val/sql_loss': sql_loss, 'val/english_loss': 4.0,
                                 'val/ema_sql_loss': sql_loss + .01,
                                 'val/ema_english_loss': 4.01})
    return dict(run=case['name'], config=case['train'], completed=True,
                dataset_identity={'corpus_id': 'synthetic'}, history=history,
                checkpoint='synthetic.pt', wandb_url='synthetic')


class DataMixtureTests(unittest.TestCase):
    def test_offline_wandb_accepts_three_run_token_axis_charts(self):
        """Use the actual SDK without network/GPU work to check chart serialization."""
        import wandb
        histories = [[{'optimizer_update': 200, 'tokens_seen': 6_553_600,
                       'train/lr': .01, 'train/loss': 2.,
                       'val/sql_loss': loss, 'val/english_loss': 4.}]
                     for loss in (.9, .8, .75)]
        with tempfile.TemporaryDirectory() as directory:
            with wandb.init(project='sqlgen-data-mixture-local-test', mode='offline',
                            dir=directory, settings=wandb.Settings(console='off')) as run:
                define_metrics(run, step_metric='tokens_seen')
                plots = curve_payload(wandb, histories,
                                      [case['name'] for case in experiment_plan()],
                                      x_key='tokens_seen')
                self.assertEqual(len(plots), 4)
                for plot in plots.values():
                    self.assertEqual(len(plot.table.data), 3)
                run.log(histories[0][0])
                run.log(plots)

    def test_only_document_probability_changes(self):
        cases = experiment_plan()
        self.assertEqual([case['train']['sql_fraction'] for case in cases], [.25, .4, .5])
        for case in cases:
            control = dict(case['train'], sql_fraction=.5)
            self.assertEqual(TrainConfig(**control), baseline_config())
            cfg = TrainConfig(**case['train'])
            self.assertEqual(cfg.micro_batch_size * cfg.seq_len * cfg.grad_accum_steps
                             * cfg.max_steps, 32_768_000)

    def test_schedule_boundaries_and_resume_identity(self):
        cfg = baseline_config()
        for step, expected in ((1, .0001), (100, .01), (800, .01), (1000, .001)):
            self.assertAlmostEqual(learning_rate(step, cfg), expected)
        self.assertLess(learning_rate(801, cfg), .01)
        cases = experiment_plan()
        self.assertTrue(checkpoint_config_matches(cases[0]['train'], TrainConfig(**cases[0]['train'])))
        self.assertFalse(checkpoint_config_matches(cases[0]['train'], TrainConfig(**cases[1]['train'])))

    def test_document_probability_is_not_token_share_and_rng_replays(self):
        # Standalone rows remove row-end truncation from this illustrative test.
        kwargs = dict(corpus=UnequalLengthCorpus(), mode='pad', batch_size=2000,
                      seq_len=8, sql_fraction=.25, pad_id=0)
        rng = random.Random(1)
        state = rng.getstate()
        batch = make_batch(rng=rng, **kwargs)
        self.assertAlmostEqual(batch.sql_tokens / (8 * 2000), .25, delta=.03)
        self.assertGreater(batch.sql_tokens / batch.non_pad_tokens, .5)
        restored = random.Random()
        restored.setstate(state)
        replay = make_batch(rng=restored, **kwargs)
        self.assertTrue(batch.input_ids.equal(replay.input_ids))
        self.assertEqual(batch.sql_tokens, replay.sql_tokens)

    def test_comparison_deltas_and_incomplete_rejection(self):
        results = [measured_fixture(case, loss) for case, loss in
                   zip(experiment_plan(), (.9, .8, .75))]
        results[0]['config'].pop('initialization')  # Archived normal initialization.
        rows = compare_runs(results)
        self.assertEqual(rows[0]['run'], 'sql-doc-50')
        self.assertAlmostEqual(rows[-1]['sql_loss_delta_vs_50'], .15)
        self.assertAlmostEqual(rows[0]['realized_sql_token_fraction'], .6)
        self.assertEqual(rows[0]['sql_tokens'], 19_660_800)
        broken = deepcopy(results)
        broken[0]['dataset_identity'] = {'corpus_id': 'other'}
        with self.assertRaisesRegex(ValueError, 'dataset'):
            compare_runs(broken)
        broken = deepcopy(results[0])
        broken['completed'] = False
        with self.assertRaisesRegex(ValueError, 'completed'):
            summarize_run(broken)
        with self.assertRaisesRegex(ValueError, 'three'):
            compare_runs([results[0]] * 3)

    def test_realized_mix_uses_token_weighting(self):
        result = measured_fixture(experiment_plan()[0], .9)
        # Shift half an update's tokens from update 1 to 2, preserving the total.
        result['history'][0]['tokens_seen'] = 16384
        result['history'][0]['data/observed_sql_token_fraction'] = 0.0
        result['history'][1]['data/observed_sql_token_fraction'] = 1.0
        expected = (49152 + 998 * 32768 * .6) / 32_768_000
        self.assertAlmostEqual(summarize_run(result)['realized_sql_token_fraction'], expected)

    def test_uploaded_mixture_telemetry_must_be_complete_and_finite(self):
        result = dict(wandb_path='synthetic/project/run', history=[
            {'optimizer_update': 1, 'data/observed_sql_token_fraction': .61}])
        api = MagicMock()
        with patch('wandb.Api', return_value=api):
            api.run.return_value.scan_history.return_value = result['history']
            verify_mixture_history(result)
            for rows in ([], [{'optimizer_update': 1,
                               'data/observed_sql_token_fraction': float('nan')}]):
                api.run.return_value.scan_history.return_value = rows
                with self.assertRaisesRegex(RuntimeError, 'mixture history'):
                    verify_mixture_history(result)


if __name__ == '__main__':
    unittest.main()
