"""Shared pilot artifact locations, generation settings, and JSON journals."""
import hashlib
import json
from pathlib import Path

ROOT = Path("/vol/sft/distillation/self_distillation")
EXPORT = Path("/vol/sft/evaluations/qwen-filtered-high-token-share-8m-20261215-v1-d2-frozen-panel-baseline")
TOKENIZER = Path("/vol/sft/sft-prep-20261206-v1/tokenizer/tokenizer.json")
USER, ASSISTANT = "User:\n", "\n\nAssistant:\n"
SEED = 42
MAX_NEW = 768


def save(path, value):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def selection_key(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).digest()
