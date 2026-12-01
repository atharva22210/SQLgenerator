"""Check initialization, controlled calibration, and diagnostics without a GPU."""
from copy import deepcopy
from dataclasses import asdict, replace
import csv
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

from model.transformer_35m import RMSNorm, Transformer, TransformerConfig
from training.checkpointing import restore_checkpoint, save_checkpoint
from training.config import TrainConfig, checkpoint_config_matches, result_config_matches
from training.schedules import learning_rate
from pretraining_experiments.aspect_ratio.analysis import compare_runs, write_report
from pretraining_experiments.aspect_ratio.launch import verify_diagnostics
from pretraining_experiments.aspect_ratio.plan import calibration_config, experiment_plan
from pretraining_experiments.aspect_ratio.probe import CalibrationProbe


def small_model(initialization='depth_scaled', seed=1):
    """Enough matrix elements for stable empirical-std checks, still cheap on CPU."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Transformer(TransformerConfig(vocab_size=128, d_model=128,
            n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=352, max_seq_len=16,
            use_qk_norm=True, initialization=initialization))


def synthetic_result(case, loss):
    """Synthetic numeric fixture for analysis only; never reported as run evidence."""
    rows = []
    for update in range(1, 1001):
        row = dict(optimizer_update=update, tokens_seen=update * 32768,
                   **{'train/grad_norm': .5, 'data/observed_sql_token_fraction': .53,
                      'perf/effective_non_pad_tokens_per_sec': 32768.,
                      'perf/peak_reserved_gib': 4.})
        if update % 200 == 0:
            row.update({'val/sql_loss': loss, 'val/english_loss': 4.5,
                        'val/ema_sql_loss': loss + .01, 'val/ema_english_loss': 4.51})
        rows.append(row)
    return dict(run=case['name'], config=case['train'], history=rows,
                completed=True, dataset_identity={'corpus_id': 'synthetic'},
                checkpoint='synthetic.pt', wandb_url='synthetic-url')


class InitializationTests(unittest.TestCase):
    def test_fan_in_depth_and_embedding_scales(self):
        model = small_model()
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Embedding):
                expected = .02
            elif isinstance(module, torch.nn.Linear):
                divisor = 2 * model.config.n_layers if name.endswith(('attention.out_proj', 'ffn.down')) else 1
                expected = 1 / math.sqrt(divisor * module.in_features)
            elif isinstance(module, RMSNorm):
                torch.testing.assert_close(module.weight, torch.ones_like(module.weight))
                continue
            else:
                continue
            self.assertAlmostEqual(float(module.weight.detach().std(unbiased=False)), expected,
                                   delta=expected * .05, msg=name)
        self.assertEqual([name for name, _ in model.named_parameters()].count('token_embedding.weight'), 1)
        ids = torch.tensor([[1, 2, 3, 4]])
        _, loss = model(ids, labels=ids, loss_chunk_size=2)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_seeded_initialization_is_identical_and_invalid_rules_fail(self):
        first, second = small_model(), small_model()
        for key, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)
        for factory in (lambda: TransformerConfig(vocab_size=16, initialization='wrong'),
                        lambda: TrainConfig(initialization='wrong')):
            with self.assertRaisesRegex(ValueError, 'initialization'):
                factory()

    def test_archived_result_defaults_do_not_hide_other_setting_changes(self):
        expected = asdict(TrainConfig())
        legacy = dict(expected)
        legacy.pop('initialization')
        self.assertTrue(result_config_matches(legacy, expected))
        self.assertFalse(result_config_matches(legacy, {**expected, 'initialization': 'depth_scaled'}))
        legacy.pop('seq_len')
        self.assertFalse(result_config_matches(legacy, expected))

    def test_legacy_and_new_checkpoint_resume_remain_strict(self):
        for rule in ('normal', 'depth_scaled'):
            cfg = TrainConfig(initialization=rule)
            model = small_model(rule)
            optimizer = torch.optim.AdamW(model.parameters())
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'latest.pt'
                save_checkpoint(path, model, optimizer, cfg, 1, random.Random(1), 32,
                                'synthetic', Path('/synthetic'))
                state = torch.load(path, weights_only=False)
                restored = small_model(rule, seed=2)
                resumed = torch.optim.AdamW(restored.parameters())
                restore_checkpoint(state, restored, resumed, cfg, random.Random())
                if rule == 'normal':
                    state['config'].pop('initialization')
                    state['model_config'].pop('initialization')
                    restore_checkpoint(state, restored, resumed, cfg, random.Random())
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
                other = 'normal' if rule == 'depth_scaled' else 'depth_scaled'
                with self.assertRaisesRegex(ValueError, 'config differs'):
                    restore_checkpoint(state, restored, resumed, replace(cfg, initialization=other), random.Random())
        legacy = asdict(TrainConfig())
        legacy.pop('initialization')
        self.assertTrue(checkpoint_config_matches(legacy, TrainConfig()))
        self.assertFalse(checkpoint_config_matches(legacy, TrainConfig(initialization='depth_scaled')))


class CalibrationTests(unittest.TestCase):
    def test_only_lr_changes_and_schedule_preserves_companion_rate(self):
        cases = experiment_plan()
        self.assertEqual([c['train']['peak_lr'] for c in cases], [.005, .01, .02])
        for case in cases:
            cfg = TrainConfig(**case['train'])
            self.assertEqual(replace(cfg, peak_lr=.01, min_lr=.001), calibration_config())
            self.assertEqual(cfg.sql_fraction, .4)
            self.assertEqual(cfg.weight_decay, .1)
            self.assertEqual(cfg.max_steps * cfg.seq_len * cfg.micro_batch_size * cfg.grad_accum_steps, 32_768_000)
            for update, fraction in ((1, .01), (100, 1), (800, 1), (1000, .1)):
                self.assertAlmostEqual(learning_rate(update, cfg), cfg.peak_lr * fraction)
                self.assertAlmostEqual(learning_rate(update, cfg) * cfg.companion_peak_lr / cfg.peak_lr,
                                       cfg.companion_peak_lr * fraction)
            self.assertLess(learning_rate(801, cfg), cfg.peak_lr)
        retention = [c['muon_decay_only_retention'] for c in cases]
        self.assertGreater(retention[0], retention[1])
        self.assertGreater(retention[1], retention[2])

    def test_analysis_rejects_partial_or_mismatched_results_and_writes_measured_report(self):
        results = [synthetic_result(case, loss) for case, loss in
                   zip(experiment_plan(), (.8, .75, .78))]
        decision = compare_runs(results)
        self.assertEqual(decision['winner']['peak_lr'], .01)
        self.assertEqual(decision['winner']['training_seconds'], 1000)
        self.assertAlmostEqual(decision['winner']['realized_sql_token_fraction'], .53)
        with tempfile.TemporaryDirectory() as directory:
            write_report(Path(directory), results, decision)
            with (Path(directory) / 'validation_results.csv').open() as source:
                self.assertEqual(len(list(csv.DictReader(source))), 15)
            self.assertIn('0.750000', (Path(directory) / 'takeaways.md').read_text())
        for mutation in ('incomplete', 'dataset', 'configuration', 'nan'):
            broken = deepcopy(results)
            if mutation == 'incomplete':
                broken[0]['completed'] = False
            elif mutation == 'dataset':
                broken[0]['dataset_identity'] = {'corpus_id': 'other'}
            elif mutation == 'configuration':
                broken[0]['config']['weight_decay'] = .2
            else:
                broken[0]['history'][-1]['val/sql_loss'] = float('nan')
            with self.assertRaises(ValueError, msg=mutation):
                compare_runs(broken)

    def test_probe_preserves_rng_mode_and_measures_single_step_ratio(self):
        class Corpus:
            def sample(self, kind, rng, length, **kwargs):
                return [rng.randrange(1, 128) for _ in range(8)]
        model = small_model().train()
        with tempfile.TemporaryDirectory() as directory:
            probe = CalibrationProbe(Corpus(), Path(directory))
            rng = torch.get_rng_state()
            initial = probe.measure(model, 0)
            self.assertEqual(len(initial), 4)
            self.assertTrue(model.training)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            audit = json.loads((Path(directory) / 'calibration_probe/initialization.json').read_text())
            self.assertEqual(audit['model_config']['initialization'], 'depth_scaled')
            probe.before_update(model, 25)
            with torch.no_grad():
                for parameter in probe.tracked_parameters(model).values():
                    parameter.mul_(1.1)
            metrics = probe.measure(model, 25)
            ratios = [value for key, value in metrics.items() if 'update_to_weight' in key]
            self.assertEqual(len(ratios), 6)
            for ratio in ratios:
                self.assertAlmostEqual(ratio, .1, places=6)
            self.assertFalse(probe.before)
            self.assertTrue(model.training)
            self.assertTrue(all(not block._forward_hooks for block in model.blocks))

    def test_uploaded_diagnostics_reject_missing_and_nonfinite_values(self):
        row = {'optimizer_update': 25, 'probe/residual_rms/sql/layer_0': .5,
               'probe/update_to_weight/blocks.0.ffn.down.weight': .01,
               'train/companion_lr': .0006, 'data/observed_sql_token_fraction': .53}
        api = MagicMock()
        with patch('wandb.Api', return_value=api), patch('time.sleep'):
            api.run.return_value.scan_history.return_value = [row]
            verify_diagnostics({'history': [row], 'wandb_path': 'synthetic'})
            for received in ([], [{**row, 'train/companion_lr': float('nan')}]):
                api.run.return_value.scan_history.return_value = received
                with self.assertRaisesRegex(RuntimeError, 'diagnostics'):
                    verify_diagnostics({'history': [row], 'wandb_path': 'synthetic'})


if __name__ == '__main__':
    unittest.main()
