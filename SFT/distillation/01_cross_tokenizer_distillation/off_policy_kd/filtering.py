"""Preserve the accepted high-TRAIN pool from the selected SFT initializer."""
import hashlib
import json
from pathlib import Path


def selected_high_ids(summary_path):
    """Read complete audit shards, requiring every source ID exactly once.

    Keep the same fixture-agreement criterion as the SFT audit, including its
    documented empty/NULL matches. This is preservation, not a fresh cleanup.
    Return selected IDs plus hashes that bind all decision bytes to the run.
    """
    path=Path(summary_path);raw=path.read_bytes();summary=json.loads(raw)
    if not summary.get('complete') or not summary.get('full_bin'):
        raise ValueError('High TRAIN audit is incomplete')
    all_ids=set();selected=set();h=hashlib.sha256()
    files=sorted((path.parent/'rows').glob('*.json'))
    if not files:raise ValueError('Missing high audit decisions')
    for shard in files:
        data=shard.read_bytes();h.update(shard.name.encode());h.update(data)
        for row in json.loads(data)['records']:
            key=str(row['source_id'])
            if key in all_ids:raise ValueError('Duplicate high audit source ID')
            all_ids.add(key);decision=row['comparison']
            if decision.get('status')=='compared' and decision.get('equal') is True:selected.add(key)
    if len(all_ids)!=summary['total'] or len(selected)!=summary['matches']:
        raise ValueError('Audit decisions differ from complete summary counts')
    evidence=dict(summary_sha256=hashlib.sha256(raw).hexdigest(),decisions_sha256=h.hexdigest(),
        selected_ids_sha256=hashlib.sha256(json.dumps(sorted(selected)).encode()).hexdigest(),
        audited_rows=len(all_ids),accepted_rows=len(selected))
    return selected,evidence


def filter_high(rows,accepted):
    """Keep accepted source IDs only; reject missing/duplicate source pools."""
    by_source={str(r['source_id']):r for r in rows}
    if len(by_source)!=len(rows) or not accepted.issubset(by_source):
        raise ValueError('Published high TRAIN pool does not match audited source IDs')
    return [r for r in rows if str(r['source_id']) in accepted]
