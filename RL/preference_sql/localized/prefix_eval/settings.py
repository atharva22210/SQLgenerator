"""Paths and controls for the frozen Shop SQL prefix intervention."""

from pathlib import Path

from RL.preference_sql.localized.scale.settings import OUTPUT as SCALED

LOCAL = Path('/private/tmp/sqlgen-localized-prefix-diagnostic/deck.json')
MOUNT = Path('/mnt/sqlgen-localized-prefix-diagnostic.json')
OUTPUT = SCALED / 'prefix-diagnostic-v1'
ARTIFACTS = Path('artifacts/rl/localized-dpo-1000/prefix-diagnostic')
MODELS = ('step8', 'scaled_final')
SAMPLES = 8
