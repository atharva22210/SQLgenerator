"""Exercise attention/EMA and fixed-batch branching diagnostics together on CPU."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch._dynamo  # Load optimizer internals before mocking CUDA plumbing.

from model.transformer_35m import TransformerConfig
from training.config import TrainConfig
from training.trainer import run_training


class TinyCorpus:
    def sample(self, kind, rng, length, **kwargs):
        return [rng.randrange(1, 8), 2, 3, 9][:length]


class CombinedDiagnosticsTests(unittest.TestCase):
    def test_both_probes_and_ema_survive_checkpoint_resume(self):
        """CPU math is real; only CUDA plumbing, corpus IO, and tracking are mocked.

        The first update saves all diagnostic state; resuming must keep the
        fixed batches distinct from the attention-probe object and restore EMA.
        """
        cfg = TrainConfig(optimizer='sgd', use_qk_norm=True, ema_half_life_tokens=16,
                          mode='masked_pack', seq_len=8, micro_batch_size=1,
                          grad_accum_steps=1, max_steps=2, warmup_steps=0,
                          eval_every=1, val_batches=1, peak_lr=.01, min_lr=.01)
        class Tokenizer:
            pad_token_id = 0
            def __len__(self):
                return 16
        def architecture(**kwargs):
            return TransformerConfig(d_model=16, n_layers=1, n_heads=2,
                                     n_kv_heads=1, ffn_dim=32, **kwargs)
        probe = MagicMock()
        probe.measure.return_value = {'probe/max_score': .5}
        factory = MagicMock(return_value=probe)
        run = MagicMock()
        run.id, run.url, run.path = 'test-id', 'test-url', 'test/path'
        context = MagicMock()
        context.__enter__.return_value = run
        identity = {'sql_dir': '/synthetic', 'corpus_id': 'test'}
        device_type = torch.device
        cpu = device_type('cpu')
        class CPUDeviceMeta(type):
            def __call__(cls, *args, **kwargs):
                return cpu
            def __instancecheck__(cls, instance):
                return isinstance(instance, device_type)
        class CPUDevice(metaclass=CPUDeviceMeta):
            pass
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            patches = {
                'torch.cuda.is_available': lambda: True,
                'torch.cuda.is_bf16_supported': lambda: True,
                'torch.accelerator.current_accelerator': lambda *a: None,
                'torch.cuda.manual_seed_all': lambda *a: None,
                'torch.cuda.get_device_name': lambda: 'mocked CPU',
                'torch.cuda.reset_peak_memory_stats': lambda: None,
                'torch.cuda.max_memory_allocated': lambda: 0,
                'torch.cuda.max_memory_reserved': lambda: 0,
                'torch.cuda.get_rng_state': torch.get_rng_state,
                'torch.cuda.set_rng_state': lambda *a: None,
                'torch.device': CPUDevice,
                'torch.autocast': lambda *a, **kw: nullcontext(),
                'model.transformer_35m.TransformerConfig': architecture,
                'training.trainer.dataset_identity': lambda *a: identity,
                'training.trainer._load_data_and_tokenizer': lambda *a, **kw:
                    (Tokenizer(), TinyCorpus(), TinyCorpus()),
                'training.trainer.volume': MagicMock(),
                'training.trainer.curve_payload': lambda *a, **kw: {},
                'wandb.init': lambda **kw: context,
            }
            for name, value in patches.items():
                stack.enter_context(patch(name, value))
            kwargs = dict(output_dir=Path(directory), probe_every=1,
                          record_sample_hashes=True, milestone_updates=(1, 2),
                          probe_factory=factory)
            first = run_training(cfg, 'test', 'test', 'test', stop_after_update=1, **kwargs)
            first_state = torch.load(first['checkpoint'], weights_only=False)
            self.assertIn('ema_model', first_state)
            self.assertTrue(first_state['update_direction'])
            self.assertEqual(first_state['probe_recipe']['every'], 1)
            resumed = run_training(cfg, 'test', 'test', 'test', **kwargs)
            self.assertEqual(len(resumed['sample_hashes']), 2)
            self.assertEqual([row['optimizer_update'] for row in resumed['history']], [1, 2])
            for row in resumed['history']:
                self.assertIn('probe/fixed_loss', row)
                self.assertIn('probe/max_score', row)
                self.assertIn('val/ema_sql_loss', row)
            self.assertEqual([call.args[1] for call in probe.measure.call_args_list], [0, 1, 2])
            self.assertEqual([call.args[1] for call in probe.before_update.call_args_list], [1, 2])
            final_state = torch.load(resumed['checkpoint'], weights_only=False)
            beta = 2 ** (-8 / cfg.ema_half_life_tokens)
            for name, averaged in final_state['ema_model'].items():
                expected = beta * first_state['ema_model'][name] + (1 - beta) * final_state['model'][name]
                torch.testing.assert_close(averaged, expected)
