"""Immutable source paths and experiment-only output helpers."""
import hashlib
import json
from pathlib import Path
import modal

volume = modal.Volume.from_name('sqlgen-sft-data', environment_name='main')
DATA = Path('/vol/rl_data/rl-mysql-20261226-v1/final-20261227-v1')
RUN = Path('/vol/rl_experiments/baseline-goldilocks-20261227-v1')
CHECKPOINT = Path('/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/latest.pt')
TOKENIZER = Path('/vol/sft/sft-prep-20261206-v1/tokenizer')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n'); temporary.replace(path)


def verifier():
    return modal.Cls.from_name('sqlgen-rl1-mysql-verifier', 'MySQLVerifier', environment_name='main')()
