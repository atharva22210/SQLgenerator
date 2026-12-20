"""One fixed KL coefficient; all other controls inherit the no-KL protocol."""
from dataclasses import dataclass
from SFT.distillation.grouped_reverse.config import Config as BaseConfig


@dataclass(frozen=True)
class Config(BaseConfig):
    reference_kl_coefficient: float = .02

    def __post_init__(self):
        super().__post_init__()
        if self.reference_kl_coefficient != .02:
            raise ValueError('This comparison fixes beta=0.02; no coefficient sweep')
