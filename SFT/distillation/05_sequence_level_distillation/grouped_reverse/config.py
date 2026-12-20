"""Immutable user-selected protocol, separate from the earlier reverse runs."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Config:
    initializer: str = '/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/latest.pt'
    teacher: str = 'Qwen/Qwen2.5-Coder-7B-Instruct'
    teacher_revision: str = 'c03e6d358207e414f1eca0bb1891e29f1db0e242'
    learning_rate: float = 2e-5
    weight_decay: float = .01
    grad_clip: float = 1.
    total_tokens: int = 2_000_000
    warmup_tokens: int = 60_000
    max_new_tokens: int = 1536
    prompts_per_update: int = 2
    rollouts_per_prompt: int = 4
    calibration_per_budget: int = 32
    minimum_calibration_completed: int = 16
    calibration_epsilon: float = 1e-6
    reward_clip: float = 5.
    truncated_reward: float = -6.
    group_std_floor: float = .25
    failure_coefficient: float = .5
    seed: int = 42

    def __post_init__(self):
        if self.initializer!='/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/latest.pt':
            raise ValueError('Start only from the unchanged original SFT checkpoint')
        expected=(self.learning_rate,self.grad_clip,self.total_tokens,self.warmup_tokens,
                  self.max_new_tokens,self.prompts_per_update,self.rollouts_per_prompt,
                  self.reward_clip,self.truncated_reward,self.group_std_floor,self.failure_coefficient)
        if expected!=(2e-5,1.,2_000_000,60_000,1536,2,4,5.,-6.,.25,.5):
            raise ValueError('This experiment locks the user-selected protocol; no silent ablations')
        if not 2<=self.minimum_calibration_completed<=self.calibration_per_budget:
            raise ValueError('Calibration requires enough completed TRAIN responses')

    def lr_at(self,tokens):
        """Source input = sum(prompt+response) over all eight rollouts, including failures."""
        if tokens<0:raise ValueError('Negative token counter')
        if tokens<=self.warmup_tokens:return self.learning_rate*tokens/self.warmup_tokens
        p=min(1.,(tokens-self.warmup_tokens)/(self.total_tokens-self.warmup_tokens))
        return self.learning_rate*(.1+.45*(1+math.cos(math.pi*p)))
