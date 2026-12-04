"""Shared SQL40 architecture, pinned corpus and remote worker environment."""
import json
import math
from dataclasses import replace
from pathlib import Path

from pretraining_experiments.aspect_ratio import plan
from training.config import ROOT, image

OUTPUT = Path('/vol/checkpoints/pretraining_scaling/v1')
IMAGE = image.add_local_dir(ROOT / 'Scaling', '/root/Scaling')


def reference_dataset():
    """Use the same corpus manifest as the measured LR controls."""
    record = Path(plan.__file__).with_name('measured_results.json')
    return json.loads(record.read_text())['plan']['dataset_identity']


def model_recipe(layers, width, peak):
    """Build a historical SQL40 training config with an explicit Muon peak."""
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError('Muon peak must be positive and finite')
    # The C2 midpoint keeps four query and two KV heads at width 192.
    head_dim = 48 if (layers, width) == (6, 192) else 64
    if layers < 1 or width < 128 or width % (2 * head_dim):
        raise ValueError('Need positive depth and an even query-head count for 2:1 GQA')
    return replace(plan.calibration_config(peak), n_layers=layers, d_model=width,
                   n_heads=width // head_dim, n_kv_heads=width // (2 * head_dim),
                   ffn_dim=width * 11 // 4, readout_base_width=512)
