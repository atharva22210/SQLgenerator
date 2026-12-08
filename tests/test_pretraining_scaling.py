"""Regression tests for FLOP accounting, WSD forks and per-column decisions."""
from dataclasses import asdict
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

from model.transformer_35m import Transformer, TransformerConfig
from Scaling.pretraining_scaling.compute_allocation.budgets import (
    BATCH, COMPUTE, PackedSample, allocation, decay_config, sample_packing)
from Scaling.pretraining_scaling.compute_allocation.compare import compare
from Scaling.pretraining_scaling.compute_allocation.launch import seed_decay
from Scaling.pretraining_scaling.recipe import model_recipe
from pretraining_experiments.aspect_ratio.shapes import shape_config
from training.checkpointing import restore_checkpoint, save_checkpoint
from training.schedules import learning_rate
from Scaling.pretraining_scaling.compute_allocation.loss_surface import fit_surface


class ScalingTests(unittest.TestCase):
    def test_shapes_and_estimated_compute(self):
        sample = PackedSample(4096, 4095, 4096 * 4097 // 2)
        for shape in ('3x128', '4x128', '6x192', '9x256', '13x384', '16x384', '19x384'):
            config, count, terms, updates = allocation(shape, 0.007, sample)
            with torch.device('meta'):
                model = Transformer(TransformerConfig(
                    vocab_size=32768, d_model=config.d_model, n_layers=config.n_layers,
                    n_heads=config.n_heads, n_kv_heads=config.n_kv_heads,
                    ffn_dim=config.ffn_dim, use_qk_norm=True))
            self.assertEqual(count, sum(p.numel() for p in model.parameters()))
            self.assertEqual(config.peak_lr, 0.007 * (13 / config.n_layers)**0.5)
            for rung, budget in COMPUTE.items():
                per_update = sum(terms.values()) * BATCH
                self.assertLessEqual(abs(updates[rung] * per_update - budget), per_update / 2)
        self.assertEqual(model_recipe(13, 384, 0.02), shape_config('deep'))

    def test_pack_boundaries(self):
        class Corpus:
            def sample(self, kind, rng, limit, first_slice):
                return [1] * min(1024, limit)

        sample = sample_packing(Corpus(), 0, microbatches=1)
        self.assertEqual(sample, PackedSample(16384, 4 * 4095, 16 * (1024 * 1025 // 2)))

    def test_restore_and_decay_matches_uninterrupted(self):
        # Use tiny CPU weights to compare real optimizer and RNG state at the fork.
        recipe = model_recipe(13, 384, 0.007)
        stable, _ = decay_config(recipe, 100)
        endpoint, fork = decay_config(recipe, 30)
        shape = TransformerConfig(vocab_size=8, d_model=8, n_layers=1, ffn_dim=8,
                                  n_heads=2, n_kv_heads=1)
        model = Transformer(shape)
        optimizer = torch.optim.AdamW(model.parameters())
        rng = random.Random(1)

        def update(step, config):
            optimizer.param_groups[0]['lr'] = learning_rate(step, config)
            optimizer.zero_grad()
            (model.token_embedding.weight * torch.rand_like(model.token_embedding.weight)
             * rng.random()).sum().backward()
            optimizer.step()

        with tempfile.TemporaryDirectory() as directory:
            source, target = (Path(directory) / name for name in ('stable.pt', 'branch.pt'))
            for step in range(1, fork + 1):
                self.assertEqual(learning_rate(step, stable), learning_rate(step, endpoint))
                update(step, stable)
            save_checkpoint(source, model, optimizer, stable, fork, rng, fork * BATCH,
                            'stable', Path(directory), history=[{'optimizer_update': fork}])
            for step in range(fork + 1, 31):
                update(step, endpoint)
            expected = model.token_embedding.weight.detach().clone()
            seed_decay(source, target, stable, endpoint, fork)
            branch = torch.load(target, weights_only=False)
            self.assertEqual(branch['history'], [])
            self.assertNotEqual(branch['wandb_id'], 'stable')
            self.assertEqual(branch['cumulative_tokens'], BATCH * fork)
            restore_checkpoint(branch, model, optimizer, endpoint, rng)
            for step in range(fork + 1, 31):
                update(step, endpoint)
            self.assertTrue(torch.equal(model.token_embedding.weight, expected))
            self.assertLess(learning_rate(fork + 1, endpoint), endpoint.peak_lr)
            self.assertEqual(learning_rate(30, endpoint), endpoint.min_lr)
            seed_decay(source, target, stable, endpoint, fork)
            self.assertEqual(torch.load(target, weights_only=False)['wandb_id'], branch['wandb_id'])
            self.assertEqual(torch.load(source, weights_only=False)['config'], asdict(stable))

    def test_column_decisions(self):
        sample = PackedSample(4096, 4095, 4096)
        rows = []
        for shape, loss in zip(('4x128', '9x256', '13x384'), (0.8, 0.7, 0.75)):
            _, count, _, updates = allocation(shape, 0.007, sample)
            rows.append(dict(shape=shape, reference_lr=0.007, rung='c1', parameters=count,
                             tokens=BATCH * updates['c1'], final={'val/sql_loss': loss},
                             smoke=False, sample=asdict(sample), scalar_history_verified=True,
                             chart_tables_verified=True))
        self.assertEqual(compare(rows)['columns']['c1']['decision'], 'bracketed')
        rows[-1]['final']['val/sql_loss'] = 0.699
        self.assertEqual(compare(rows)['columns']['c1']['decision'], 'practical tie')
        rows[-1]['final']['val/sql_loss'] = 0.68
        self.assertEqual(compare(rows)['columns']['c1']['candidate_if_budgeted'], '16x384')

    def test_loss_surface_with_known_coefficients(self):
        inputs = np.array([(n, d) for n in (5, 15, 35) for d in (10, 30, 90)]) * 1e6
        n, d = inputs.T / 1e6
        exponent = np.geomspace(0.05, 2, 23)[10]
        fit = fit_surface(inputs, 0.5 + 2 * n**-exponent + 3 * d**-exponent)
        self.assertAlmostEqual(fit['alpha'], exponent)
        self.assertAlmostEqual(fit['beta'], exponent)
        self.assertAlmostEqual(fit['a'], 2.0)
        self.assertAlmostEqual(fit['b'], 3.0)
        self.assertFalse(fit['exponent_at_boundary'])

    def test_scatter_panels_log_only_measured_endpoints(self):
        import wandb
        from Scaling.pretraining_scaling.compute_allocation.charts import scatter_panels

        sample = PackedSample(4096, 4095, 4096)
        rows = []
        for shape, loss in zip(('4x128', '9x256', '13x384'), (0.8, 0.7, 0.75)):
            _, count, terms, updates = allocation(shape, 0.007, sample)
            tokens = updates['c1'] * BATCH
            rows.append(dict(shape=shape, reference_lr=0.007, rung='c1', parameters=count,
                             tokens=tokens, estimated_flops=tokens * sum(terms.values()),
                             final={'val/sql_loss': loss}, wandb_url=f'https://example.test/{shape}',
                             smoke=False, sample=asdict(sample), scalar_history_verified=True,
                             chart_tables_verified=True))
        self.assertEqual(set(scatter_panels(rows[:1])), {'c1/loss_vs_parameters', 'c1/loss_vs_tokens'})
        panels = scatter_panels(rows)
        for name, axis in [('parameters', 'Parameters (millions)'), ('tokens', 'Input tokens (millions)')]:
            chart = panels[f'c1/loss_vs_{name}']
            self.assertEqual(chart.spec.spec_name, 'wandb/scatter/v0')
            self.assertEqual(chart.spec.fields['x'], axis)
            self.assertEqual(chart.table.get_column(axis), [r[name] / 1e6 for r in rows])
            self.assertEqual(chart.table.get_column(chart.spec.fields['y']), [0.8, 0.7, 0.75])
        with tempfile.TemporaryDirectory() as directory:
            with wandb.init(project='scaling-test', mode='offline', dir=directory,
                            settings=wandb.Settings(console='off', silent=True)) as run:
                run.log(panels)
                self.assertEqual(run.summary['c1/loss_vs_parameters_table']['nrows'], 3)
                self.assertEqual(run.summary['c1/loss_vs_tokens_table']['nrows'], 3)
                self.assertEqual(run.summary['allocation/best_loss_vs_compute_table']['nrows'], 1)
