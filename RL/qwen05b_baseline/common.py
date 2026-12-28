"""Pinned checkpoint, shared fixture registry and separate result namespace."""
from pathlib import Path
import modal
from SFT.target_domain_adaptation.common import RUN as SFT2, TOKENIZER, volume,write,digest,verifier

MODEL='Qwen/Qwen2.5-Coder-0.5B-Instruct'
REVISION='ea3f2471cf1b1f0db85067f1ef93848e38e88c25'
OUT=Path('/vol/rl_experiments/qwen05b-native-20261228-v1')
CACHE='/cache/huggingface/hub'
cache=modal.Volume.from_name('sqlgen-qwen-teacher-cache',environment_name='main')
SYSTEM=('You are an expert MySQL 8 SQL assistant. Using only the provided schema, '
        'return exactly one read-only MySQL query that answers the question. '
        'Do not include explanations, reasoning, or Markdown fences.')
