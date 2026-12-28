"""Immutable sources and independent experiment outputs (no GPU imports)."""
import hashlib
import json
from pathlib import Path
import modal

RUN = Path('/vol/sft/target_domain_adaptation/sft2-20261228-v2')
DATA = Path('/vol/rl_data/rl-mysql-20261226-v1/final-20261227-v1')
BUNDLE = Path('/vol/sft/sft-prep-20261206-v1')
CHECKPOINT = Path('/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/latest.pt')
CHECKPOINT_SHA = 'bc484093a142eb2ec6fcefff2766afcfbb746f593a1383cfc8730e64a508d4ff'
ARCHIVE = Path('/vol/sft/evaluations/qwen-filtered-high-token-share-8m-20261215-v1-d2-frozen-panel-baseline')
TOKENIZER = BUNDLE/'tokenizer'
AUDIT = Path('/vol/sft/analysis/qwen-training-label-jev200-20261228-v1')
volume = modal.Volume.from_name('sqlgen-sft-data', environment_name='main')


def write(path, value):
    """Replace a complete JSON snapshot; a partial file is never committed."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n'); tmp.replace(path)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verifier():
    return modal.Cls.from_name('sqlgen-rl1-mysql-verifier', 'MySQLVerifier', environment_name='main')()
