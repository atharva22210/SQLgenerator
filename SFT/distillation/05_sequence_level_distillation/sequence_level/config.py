"""One fixed LR for both arms; configuration never starts an experiment."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Config:
    direction: str = 'reverse'
    mode: str = 'A'
    num_paths: int = 1
    beam_width: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = .01
    updates: int = 100
    total_tokens: int = 0  # Positive enables token-based stopping and scheduling.
    prompts_per_update: int = 4
    rollouts_per_prompt: int = 1
    max_new_tokens: int = 512
    grad_clip: float = 1.
    warmup_fraction: float = .03
    seed: int = 42
    loo_baseline: bool = False
    reward_clip: float | None = None
    normalize_rewards: bool = False
    auxiliary_sft_weight: float = 0.
    initializer: str = '/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/latest.pt'
    teacher: str = 'Qwen/Qwen2.5-Coder-7B-Instruct'
    teacher_revision: str = 'c03e6d358207e414f1eca0bb1891e29f1db0e242'

    def __post_init__(self):
        if self.direction not in ('forward','reverse') or self.mode not in ('A','B','C'):
            raise ValueError('Use forward/reverse and mode A/B/C')
        if self.num_paths not in (1,3,5) or self.beam_width < self.num_paths:
            raise ValueError('K must be 1/3/5 and beam width >= K')
        if min(self.updates,self.prompts_per_update,self.rollouts_per_prompt,self.max_new_tokens)<1:
            raise ValueError('Positive training and rollout budgets required')
        if self.total_tokens<0:raise ValueError('Token budget cannot be negative')
        if self.learning_rate != 2e-5:
            raise ValueError('This experiment locks AdamW LR to 2e-5; no sweep')
        if not 0 < self.warmup_fraction < 1 or not math.isfinite(self.grad_clip) or self.grad_clip<=0:
            raise ValueError('Invalid schedule or clipping')
        if self.loo_baseline and self.rollouts_per_prompt<2:
            raise ValueError('Leave-one-out requires multiple independent draws')
        if self.reward_clip is not None and (not math.isfinite(self.reward_clip) or self.reward_clip<=0):
            raise ValueError('Reward clipping must be finite and positive')
        if not math.isfinite(self.auxiliary_sft_weight) or self.auxiliary_sft_weight<0:
            raise ValueError('Invalid auxiliary SFT weight')
        if self.direction=='forward' and (self.loo_baseline or self.reward_clip or self.normalize_rewards):
            raise ValueError('Reward options apply only to reverse policy gradients')

    def lr_at(self, update):
        """Update index is 1-based; decay to 10% after 3% linear warmup."""
        if not 0<=update<=self.updates:raise ValueError('Schedule index out of bounds')
        warm=max(1,self.updates*self.warmup_fraction)
        ratio=update/warm if update<=warm else .1+.45*(1+math.cos(math.pi*(update-warm)/max(1,self.updates-warm)))
        return self.learning_rate*ratio

    def lr_at_tokens(self,tokens):
        """Fixed full-budget schedule; a 250K stop never shortens its horizon."""
        if self.total_tokens<=0 or tokens<0:raise ValueError('A positive full token budget is required')
        warm=self.warmup_fraction*self.total_tokens
        if tokens<=warm:ratio=tokens/warm
        else:
            progress=min(1.,(tokens-warm)/(self.total_tokens-warm))
            ratio=.1+.45*(1+math.cos(math.pi*progress))
        return self.learning_rate*ratio
