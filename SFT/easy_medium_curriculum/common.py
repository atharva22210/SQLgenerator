"""Frozen SFT-2 inputs and independently versioned SFT-3 outputs."""
from pathlib import Path
from SFT.target_domain_adaptation.common import (
    RUN as SOURCE, CHECKPOINT, CHECKPOINT_SHA, TOKENIZER, volume, write, digest, verifier,
)

RUN = Path('/vol/sft/easy_medium_curriculum/sft3-20261228-v1')


def checkpoint(stage):
    """Stage 0 is unchanged SFT-1; -2 is the already selected SFT-2 baseline."""
    if stage == 0:
        return CHECKPOINT
    if stage == -2:
        return SOURCE/'best.pt'
    return RUN/f'epoch-{stage}'/'checkpoint.pt'
