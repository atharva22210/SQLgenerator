"""Fixed source paths and settings for the model-mined preference pilot."""
from pathlib import Path
import os

OUT=Path('/vol/sft/runs/sft1-step8-mined-preference-v1')
LOCAL=os.environ.get('SQLGEN_MINED_CANDIDATES','/tmp/sqlgen-mined-preference/candidates.json')
PAYLOAD=Path('/mnt/sqlgen-mined-candidates.json')
BUDGETS=('zero','low','medium','high')
SEED=291366
SAMPLES=8
CONFIG=dict(lr=1e-5,beta=.1,chosen_weight=.5,batch=16,microbatch=4,max_steps=15)

TRAIN_LOCAL=os.environ.get('SQLGEN_MINED_TRAIN','/tmp/sqlgen-mined-preference/training-pool.json')
TRAIN_PAYLOAD=Path('/mnt/sqlgen-mined-training-pool.json')
ANCHOR_OUT=OUT/'retention-extension'
ANCHOR_LOCAL=os.environ.get('SQLGEN_MINED_ANCHORS','/tmp/sqlgen-mined-preference/anchors.json')
ANCHOR_PAYLOAD=Path('/mnt/sqlgen-mined-anchors.json')

LEARN_OUT=OUT/'targeted-v2'
