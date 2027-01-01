"""Frozen controls for the scaled single-arm localized DPO experiment."""

from pathlib import Path

OUTPUT = Path('/vol/sft/runs/sft1-step8-localized-dpo-1000-v1')
LOCAL = Path('/private/tmp/sqlgen-localized-dpo-1000')
PAYLOAD = LOCAL / 'candidates.json'
MOUNT = Path('/mnt/localized-dpo-1000-candidates.json')
TARGET = 1000
SEED = 715123
ARMS = ('local_dpo',)


def lane_index(example, lanes):
    """Keep both fixtures and all members of a family on the same verifier."""
    from hashlib import sha256

    family = example.removesuffix(':alt').rsplit(':', 1)[0]
    return int.from_bytes(sha256(family.encode()).digest()[:4], 'big') % lanes
