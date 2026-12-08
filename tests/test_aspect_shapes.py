"""Protect width-scaled loss and historical checkpoint/analysis behavior."""
from dataclasses import asdict, replace
import unittest

import torch

from model.transformer_35m import Transformer, TransformerConfig
from pretraining_experiments.aspect_ratio.shapes import PARAMETERS, shape_config
from training.config import HISTORICAL_SHAPE, TrainConfig, checkpoint_config_matches


class ShapeTests(unittest.TestCase):
    def test_real_shapes_and_legacy_config(self):
        for case, count in PARAMETERS.items():
            cfg = shape_config(case)
            fields = {k: getattr(cfg, k) for k in HISTORICAL_SHAPE}
            with torch.device('meta'):
                model = Transformer(TransformerConfig(32768, use_qk_norm=True, **fields))
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
        old = {k: v for k, v in asdict(TrainConfig()).items() if k not in HISTORICAL_SHAPE}
        self.assertTrue(checkpoint_config_matches(old, TrainConfig()))
        self.assertFalse(checkpoint_config_matches(old, shape_config('wide')))

    def test_scaled_full_logits_and_chunked_gradients(self):
        ids = torch.tensor([[1, 3, 2, 4]])
        for width in (384, 512, 640):
            with self.subTest(width=width):
                cfg = TransformerConfig(16, d_model=width, n_layers=1, n_heads=2,
                                        n_kv_heads=1, ffn_dim=32, max_seq_len=4)
                historical = Transformer(cfg)
                model = Transformer(replace(cfg, readout_base_width=512))
                model.load_state_dict(historical.state_dict())
                logits, full_loss = model(ids, labels=ids)
                torch.testing.assert_close(logits, historical(ids)[0] * (512 / width))
                full_loss.backward()
                grad = model.token_embedding.weight.grad.clone()
                model.zero_grad()
                _, chunk_loss = model(ids, labels=ids, loss_chunk_size=2)
                chunk_loss.backward()
                torch.testing.assert_close(chunk_loss, full_loss)
                torch.testing.assert_close(model.token_embedding.weight.grad, grad)
