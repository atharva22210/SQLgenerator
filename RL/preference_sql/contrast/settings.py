"""Assets and shared controls for a single matched preference pilot."""
import os
from pathlib import Path

from RL.full_cycle.plan import BUDGETS

LOCAL = os.environ.get('SQLGEN_CONTRAST_PAYLOAD', '/private/tmp/sqlgen-contrast-rpo/candidates.json')
PAYLOAD = Path('/mnt/contrast-rpo-candidates.json')
OUT = Path('/vol/sft/runs/sft1-step8-contrast-rpo-v1')
SEED = 715123
STYLES = ('gretel_style', 'shop_style')
SAMPLES = 8
# Per source and budget. At most 320 training rows across the two models.
TARGET = dict(repair=16, replay=16, contrast=8)
CONFIG = dict(batch=16, microbatch=4, lr=1e-5, beta=.1, chosen_weight=.5, retention_kl=.5)

CONDITIONED_LOCAL = os.environ.get('SQLGEN_CONTRAST_CONDITIONED','/private/tmp/sqlgen-contrast-rpo/conditioned-prompts.json')
CONDITIONED_PAYLOAD = Path('/mnt/contrast-rpo-conditioned.json')
