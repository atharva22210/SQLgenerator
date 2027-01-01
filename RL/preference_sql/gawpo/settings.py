"""Pinned identities and initial bounded training schedule."""

from pathlib import Path

from RL.preference_sql.localized.scale.settings import OUTPUT as PREVIOUS

LOCAL = Path('/private/tmp/sqlgen-gawpo')
ARTIFACTS = Path('artifacts/rl/semi-online-gawpo')
OUTPUT = Path('/vol/sft/runs/sft1-step8-semi-online-gawpo-v1')
INI_SHA = '5ae4226996c37ba39b59f2ef1b9889b8eee719aa7e9901f6bfe5379d4edf550b'
CONFIG = dict(seed=715123,batch=16,microbatch=2,beta=.1,nll=1.,kl=.6,
              peak_lr=5e-6,min_lr=5e-7,warmup_fraction=.05,clip=1.,
              updates=80,block=20,evaluation_interval=10)
