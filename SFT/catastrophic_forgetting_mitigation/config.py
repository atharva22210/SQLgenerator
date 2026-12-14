"""Approved run matrix and immutable baseline locations; no remote side effects."""
import math
from pathlib import Path

BASELINE = 'sequential-forgetting-20261213-no-low-to-high-01-'
STAGE1 = BASELINE+'stage1_no_and_low_thinking'
NAIVE = BASELINE+'stage2_high_thinking'
INITIALIZER = f'/vol/sft/runs/{STAGE1}/latest.pt'
PANEL = '/vol/sft/sequential_behavioral_forgetting/20261213-no-low-to-high-01/evaluation'
STAGE1_EVAL = STAGE1+'-tokens-8000000'
NAIVE_EVAL = NAIVE+'-tokens-8000000'
BASE = Path('/vol/sft/catastrophic_forgetting_mitigation')
TOTAL = 8_000_000


def experiments():
    """Return nine independent configurations, each initialized from Stage 1.

    Replay shares are INPUT TOKENS. Its old-task stream separately retains
    Stage 1's example probabilities. Adapter learning rates are AdamW rates,
    not transplanted Muon rates. alpha/r versus alpha/sqrt(r) is intentional.
    """
    runs = [dict(name='replay_15', family='replay', high=.85, old=.15, pretrain=0.,
                 lr=.003*math.sqrt(2), optimizer='muon'),
            dict(name='replay_15_pretrain_5', family='replay', high=.80, old=.15, pretrain=.05,
                 lr=.003*math.sqrt(2), optimizer='muon')]
    for name, targets, rank, alpha, lr, stabilized, ratio in [
        ('lora_attention_r16', 'qv', 16, 32, 3e-4, False, 1.),
        ('lora_all_r16_lr5e-5', 'all', 16, 32, 5e-5, False, 1.),
        ('lora_all_r16_lr3e-4', 'all', 16, 32, 3e-4, False, 1.),
        ('lora_all_r16_lr1e-3', 'all', 16, 32, 1e-3, False, 1.),
        ('lora_all_r64', 'all', 64, 32, 3e-4, False, 1.),
        ('rslora_all_r64', 'all', 64, 32, 3e-4, True, 1.),
        ('lora_plus_all_r16', 'all', 16, 32, 1e-4, False, 8.),
    ]:
        runs.append(dict(name=name, family='adapter', high=1., old=0., pretrain=0.,
                         lr=lr, optimizer='lora_adamw', targets=targets, rank=rank,
                         alpha=alpha, stabilized=stabilized, b_lr_ratio=ratio))
    return runs


def attempt(label, spec):
    """Stable directory identity; a rerun resumes instead of overwriting a peer."""
    return f"mitigation-{label}-{spec['name']}"
