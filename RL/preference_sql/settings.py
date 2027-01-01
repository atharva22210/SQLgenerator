"""Paths and locked settings for the first SQL preference experiment."""
import os
from pathlib import Path

LOCAL = os.environ.get('SQLGEN_PREFERENCE_PAYLOAD', '/tmp/sqlgen-preference-pilot/experiment.json')
PAYLOAD = Path('/mnt/sql-preference-experiment.json')
OUT = Path('/vol/sft/runs/sft1-step8-sql-preference-v1')
BASELINE = Path('/vol/sft/runs/opd-val1000-four-checkpoints-v1')
INITIAL = Path('/vol/sft/runs/sft1-balanced-opd-v3/step-08.pt')
CONFIG = dict(seed=547392, learning_rate=1e-5, beta=.1, chosen_nll_weight=.5,
              batch=16, microbatch=4, epochs=1, style_counts={'gretel_style':96,'shop_style':96})
