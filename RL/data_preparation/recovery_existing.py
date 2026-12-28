"""Record an incomplete bounded recovery honestly, without weakening gates.

This attempt was interrupted before any additional candidate completed the
required mutation verification. Existing JEV/native successes alone must not be
reported as newly verified medium/hard additions. A zero-row receipt leaves the
original frozen train/validation/test pools and reusable caches untouched.
"""
from datetime import datetime, timezone
import json
from pathlib import Path


def freeze_completed(output):
    """Write a zero-new-record deadline receipt; no SQL/model calls are made."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    records=output/'records.jsonl'
    if records.exists():
        raise FileExistsError('Preserve any previously completed recovery records')
    records.write_text('')
    summary=dict(state='deadline_frozen_no_new_verified_records',new_records=0,
        frozen_utc=datetime.now(timezone.utc).isoformat(),
        reason='No additional candidate completed all semantic, native, held-out-exclusion and mutation gates before cutoff.',
        new_semantic_calls=0,new_API_USD=0,new_native_checks=0,
        original_frozen_data_modified=False,
        cache_reuse_note='Existing strong JEV/native evidence remains available but is not a substitute for the uncompleted recovery protocol.',
        training_started=False)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary
