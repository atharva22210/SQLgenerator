"""Artifact locations for launching the recorded Modal experiments."""

import os
from pathlib import Path

LOCAL_PAYLOAD = os.environ.get(
    'SQLGEN_BALANCED_OPD_PAYLOAD', '/tmp/sqlgen-balanced-opd-experiment.json'
)
PAYLOAD = Path('/mnt/balanced-opd-experiment.json')
