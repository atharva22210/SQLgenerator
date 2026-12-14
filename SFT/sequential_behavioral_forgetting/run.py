"""Run acquisition, then high-only adaptation, with blocking evaluation gates."""
import math
import re

import modal
from SFT.sql_finetuning.qwen_sft import train, export
from . import evaluation, inference, judgment
from .protocol import STAGE1, STAGE2

app = modal.App('sqlgen-sequential-behavioral-forgetting')
for module in (train, export, evaluation, inference, judgment):
    app.include(module.app)


@app.function(image=train.image, volumes={'/vol': train.volume}, memory=4096, timeout=300)
def checkpoint_progress(attempt: str):
    """Read durable progress on CPU so a completed stage does not allocate a GPU."""
    import torch
    from pathlib import Path
    train.volume.reload()
    path = Path('/vol/sft/runs')/attempt/'latest.pt'
    if not path.exists():
        return 0
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    return state['tokens']


@app.function(image=train.image, volumes={'/vol': train.volume}, timeout=300)
def generation_complete(name: str):
    """Avoid allocating another GPU when durable completions already exist."""
    import json
    from pathlib import Path
    train.volume.reload()
    out = Path('/vol/sft/evaluations')/name
    fixtures = out/'fixtures.json'
    if not fixtures.exists() or not (out/'vllm-parity.json').exists():
        return False
    size = len(json.loads(fixtures.read_text()))
    for start in range(0, size, 256):
        path = out/f'generations-{start}.json'
        if not path.exists() or len(json.loads(path.read_text())) != min(256, size-start):
            return False
    return True


@app.function(image=train.image, cpu=.125, timeout=86400, max_containers=1)
def run(label: str, entity: str = 'dkbsingh7-iit-delhi', wandb_mode: str = 'offline'):
    """Execute two 8M-token stages in order; reuse a frozen panel throughout.

    Each remote call blocks until its checkpoint/results are committed. Stage
    2 starts with Stage 1 weights and fresh momentum/schedule. Its own resume
    checkpoints preserve momentum, data RNG and token counters at 2M/4M/8M.
    No GPU function is scheduled concurrently with another GPU function.
    """
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', label):
        raise ValueError('Use a lowercase alphanumeric/hyphen run label')
    if wandb_mode not in ('online', 'offline', 'disabled'):
        raise ValueError('Unknown tracking mode')
    panel = evaluation.prepare_panel.remote(label)
    stage1 = f'sequential-forgetting-{label}-{STAGE1}'
    stage2 = f'sequential-forgetting-{label}-{STAGE2}'
    peak = .003*math.sqrt(2)
    first = f'/vol/sft/runs/{stage1}/latest.pt'
    if checkpoint_progress.remote(stage1) < 8_000_000:
        train.screen.remote(peak, stage1, 8_000_000, 'muon', 32768, 0., 'B', STAGE1, '', entity, wandb_mode)
    def evaluate(attempt, tokens, baseline=''):
        name = f'{attempt}-tokens-{tokens}'
        export.prepare.remote(attempt, panel, tokens, name)
        if not generation_complete.remote(name):
            inference.generate.remote(name)
        result = judgment.judge.remote(name, baseline, tokens, entity, wandb_mode)
        return name, result
    baseline, stage1_result = evaluate(stage1, 8_000_000)
    results = {STAGE1:stage1_result}
    for target in (2_000_000, 4_000_000, 8_000_000):
        train.screen.remote(peak, stage2, target, 'muon', 32768, 0., 'A', STAGE2, first, entity, wandb_mode)
        _, results[f'{STAGE2}-{target}'] = evaluate(stage2, target, baseline)
    return results
