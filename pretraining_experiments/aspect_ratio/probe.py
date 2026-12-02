"""Fixed-prefix residual RMS and actual single-update/weight RMS diagnostics."""
import hashlib
import json
from pathlib import Path
import random

import torch


class CalibrationProbe:
    """Measure raw-model behavior on two saved prefixes every 25 updates.

    ``validation`` supplies held-out documents; ``directory`` is the run's
    durable checkpoint folder. Independent Python RNGs preserve training order.
    Initial measurements also record a weight hash and matrix standard
    deviations to audit identical initialization across the LR cases.
    """

    def __init__(self, validation, directory: Path):
        self.directory = directory / 'calibration_probe'
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / 'tokens.json'
        if path.exists():
            self.documents = json.loads(path.read_text())
        else:
            self.documents = {kind: validation.sample(kind, random.Random(12345 + index),
                                                      128, first_slice=True)
                              for index, kind in enumerate(('sql', 'english'))}
            if any(len(tokens) < 2 for tokens in self.documents.values()):
                raise ValueError('Diagnostic prefixes must contain at least two tokens')
            path.write_text(json.dumps(self.documents))
        self.before = {}
        self.update = None

    @staticmethod
    def tracked_parameters(model) -> dict:
        """Select one expanding, one contracting, and one attention output per layer."""
        return {name: parameter for name, parameter in model.named_parameters()
                if name.endswith(('ffn.gate.weight', 'ffn.down.weight',
                                  'attention.out_proj.weight'))}

    @torch.no_grad()
    def before_update(self, model, update: int) -> None:
        """Capture weights immediately before selected steps, after gradient clipping.

        Deltas include optimizer transformations, decay, and FP32 rounding. They
        are actual single-step updates, not differences across 25-step intervals.
        Copies stay on-device and exist only until the next probe measurement.
        """
        self.before = {name: parameter.detach().clone()
                       for name, parameter in self.tracked_parameters(model).items()}
        self.update = update

    @torch.inference_mode()
    def measure(self, model, update: int) -> dict:
        """Return numeric W&B metrics and save the same observations as JSON.

        Residual RMS is taken after each block on fixed [1, prefix_length]
        inputs, averaged over tokens and channels in FP32 (no BF16 autocast).
        Evaluation mode, hooks, and training RNGs are restored even on errors.
        """
        if update == 0:
            digest = hashlib.sha256()
            stds = {}
            for name, parameter in model.named_parameters():
                digest.update(name.encode())
                digest.update(parameter.detach().float().cpu().numpy().tobytes())
                if parameter.ndim == 2:
                    stds[name] = float(parameter.float().std(unbiased=False))
            (self.directory / 'initialization.json').write_text(json.dumps(
                dict(sha256=digest.hexdigest(), matrix_stds=stds,
                     parameter_count=sum(p.numel() for p in model.parameters()),
                     model_config=vars(model.config)), indent=2))
        metrics = {}
        if update:
            if self.update != update or not self.before:
                raise ValueError('Capture the same update before measuring its weight changes')
            for name, parameter in self.tracked_parameters(model).items():
                previous = self.before[name]
                ratio = ((parameter - previous).float().square().mean().sqrt()
                         / previous.float().square().mean().sqrt().clamp_min(1e-12))
                metrics[f'probe/update_to_weight/{name}'] = float(ratio)
            self.before.clear()
            self.update = None
        training = model.training
        device = model.token_embedding.weight.device
        handles = []
        # fork_rng makes this probe safe if a future model adds stochastic layers.
        devices = [device.index] if device.type == 'cuda' else []
        try:
            with torch.random.fork_rng(devices=devices):
                model.eval()
                for kind, tokens in self.documents.items():
                    for layer, block in enumerate(model.blocks):
                        def record(module, inputs, output, key=f'probe/residual_rms/{kind}/layer_{layer}'):
                            metrics[key] = float(output.float().square().mean().sqrt())
                        handles.append(block.register_forward_hook(record))
                    ids = torch.tensor([tokens], device=device)
                    model(ids)
                    for handle in handles:
                        handle.remove()
                    handles.clear()
        finally:
            for handle in handles:
                handle.remove()
            model.train(training)
        (self.directory / f'step-{update:06d}.json').write_text(
            json.dumps(metrics, indent=2, allow_nan=False))
        return metrics
