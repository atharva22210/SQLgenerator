"""Frozen D2 recipe: all-example KD, fixed prefixes, no generation or CE."""
from dataclasses import dataclass, asdict
import math
import re

GOLD_COMMIT = '4067773a13224979052877f25efe6a93ce3a5568'
INITIALIZER_RUN = 'qwen-filtered-high-token-share-8m-20261215-v1'
INITIALIZER = f'/vol/sft/runs/{INITIALIZER_RUN}/latest.pt'
BASELINE_EVAL = INITIALIZER_RUN+'-d2-frozen-panel-baseline'
HIGH_FILTER = '/vol/sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-full-c200/audits/high-train-7d023470df64d55b/summary.json'
PANEL = '/vol/sft/sequential_behavioral_forgetting/20261213-no-low-to-high-01/evaluation'


@dataclass(frozen=True)
class D2Config:
    """Token budgets count new student input; target may grow on resume.

    The 8M schedule remains fixed when stopping a 2M screen. LR values are
    conservative pilot defaults, not claimed to be tuned for distillation.
    """
    teacher: str = 'Qwen/Qwen2.5-Coder-7B-Instruct'
    teacher_revision: str = 'main'  # Resolved to an immutable SHA before GPU launch.
    initializer: str = INITIALIZER
    high_filter: str = HIGH_FILTER
    total_tokens: int = 8_000_000
    batch_tokens: int = 32768
    peak_lr: float = .001
    companion_peak_lr: float = .0001
    temperature: float = 1.
    matched_weight: float = 1.
    unmatched_weight: float = 1.
    groups_per_chunk: int = 8
    teacher_context: int = 8192
    seed: int = 42
    grad_clip: float = 1.
    gold_commit: str = GOLD_COMMIT
    recipe: str = 'd2-filtered-high-token-share-init-gold-eos-v2'

    def __post_init__(self):
        if self.total_tokens <= 0 or self.batch_tokens <= 0 or self.groups_per_chunk <= 0:
            raise ValueError('Token and chunk budgets must be positive')
        if self.seed != 42:
            raise ValueError('Shared replay sampler is frozen to seed 42')
        if not all(math.isfinite(x) and x > 0 for x in (self.peak_lr, self.companion_peak_lr, self.temperature, self.grad_clip)):
            raise ValueError('LR, temperature and clipping must be finite and positive')
        if not all(math.isfinite(x) and x >= 0 for x in (self.matched_weight,self.unmatched_weight)) or self.matched_weight+self.unmatched_weight==0:
            raise ValueError('At least one finite nonnegative KD weight must be positive')
        if self.gold_commit != GOLD_COMMIT:
            raise ValueError('Unsupported GOLD reference')

    def identity(self):
        """JSON-compatible immutable recipe; never includes credentials."""
        return asdict(self)


def learning_rate(tokens, config):
    """3% linear warmup then cosine to zero over the fixed additional budget."""
    if tokens < 0: raise ValueError('Negative token progress')
    warm = .03 * config.total_tokens
    if tokens <= warm: return config.peak_lr * tokens / warm
    progress = min(1., (tokens-warm)/(config.total_tokens-warm))
    return config.peak_lr * (1+math.cos(math.pi*progress))/2


def validate_label(label):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]*',label):
        raise ValueError('Use lowercase letters, digits and hyphens in the run label')
