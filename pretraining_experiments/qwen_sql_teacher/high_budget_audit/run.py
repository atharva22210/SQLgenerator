"""Compare saved Qwen targets with Gretel, without modifying training artifacts.

Run a bounded check first with --limit 20, then omit --limit for the full bin.
The final tokenized manifest defines membership; the older source length group
does not. Existing reasoning IDs supply lengths, so no tokenizer is required.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import modal
import numpy as np
import pyarrow.parquet as pq

from ..core import fingerprint
from ..execution import execute_pair, mysql_server
from ..launch import mysql_image, volume

app = modal.App('sqlgen-high-budget-audit')
SOURCE = '/vol/sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-full-c200'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified(path, metadata):
    """Check the manifest before reading a shard; never join changed data."""
    if path.stat().st_size != metadata['bytes'] or digest(path) != metadata['sha256']:
        raise ValueError(f'Input checksum differs: {path}')


def save(path, value):
    """Publish complete JSON only, preserving resumability after interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def lengths(values):
    """Describe saved student reasoning lengths using linear percentiles."""
    if not values:
        return {'count': 0}
    return dict(count=len(values), total=sum(values), min=min(values), max=max(values),
                mean=float(np.mean(values)),
                **{f'p{p}': float(np.percentile(values, p)) for p in (10, 25, 50, 75, 90, 95, 99)})


def summarize(records):
    """Keep errors out of the result-mismatch denominator.

    Each record contains a source ID, saved token count, and execute_pair result.
    A failed reference or fixture says nothing about which target is correct.
    Empty/NULL matches are counted but exposed as weak evidence separately.
    """
    compared = [r for r in records if r['comparison']['status'] == 'compared']
    matches = [r for r in compared if r['comparison']['equal']]
    mismatches = [r for r in compared if not r['comparison']['equal']]
    return dict(total=len(records), statuses=dict(Counter(r['comparison']['status'] for r in records)),
                compared=len(compared), matches=len(matches), mismatches=len(mismatches),
                errors=len(records)-len(compared),
                mismatch_percent_of_all=100*len(mismatches)/len(records) if records else None,
                mismatch_percent_of_compared=100*len(mismatches)/len(compared) if compared else None,
                both_empty_matches=sum(r['comparison'].get('both_empty', False) for r in matches),
                all_null_matches=sum(r['comparison'].get('both_all_null', False) for r in matches),
                reasoning_tokens=dict(before=lengths([r['reasoning_tokens'] for r in records]),
                                      matches_only=lengths([r['reasoning_tokens'] for r in matches]),
                                      mismatches=lengths([r['reasoning_tokens'] for r in mismatches])),
                by_original_group={g:dict(total=sum(r['original_group']==g for r in records),
                    matches=sum(r['original_group']==g for r in matches),
                    mismatches=sum(r['original_group']==g for r in mismatches))
                    for g in ('low','medium','high')})


@app.function(image=mysql_image, cpu=2, memory=4096, timeout=7200,
              retries=0, max_containers=1, volumes={'/vol': volume})
def audit(limit: int = 0):
    """Audit final train/high rows; limit=0 means all, positive means smoke only.

    Sources are read-only. Write checksum-bound row journals into a separate
    audits directory. Resume only if sources, execution code and selected IDs
    agree; infrastructure failures stop the job rather than becoming bad labels.
    """
    if limit < 0:
        raise ValueError('limit must be nonnegative')
    volume.reload()
    source = Path(SOURCE)
    manifest_path = source/'tokenized/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    analysis_path = source/'analysis/manifest.json'
    if digest(analysis_path) != manifest['source_analysis_sha256']:
        raise ValueError('Final tokens refer to different analysis inputs')
    analysis = json.loads(analysis_path.read_text())
    selected = {}
    bucket = manifest['buckets']['sql/train/high']
    for name in bucket['files']:
        path = source/'tokenized'/name
        verified(path, manifest['files'][name])
        for row in pq.read_table(path, columns=['source_id']).to_pylist():
            if row['source_id'] in selected:
                raise ValueError('Duplicate final source ID')
            selected[row['source_id']] = True
    if len(selected) != bucket['rows']:
        raise ValueError('Final membership count differs')
    rows = []
    for name, meta in sorted(analysis['files'].items()):
        path = source/'analysis'/name
        verified(path, meta)
        columns = ['source_id','split','budget','question','sql_context','sql','teacher_sql','reasoning_tokens']
        rows.extend(r for r in pq.read_table(path, columns=columns).to_pylist() if r['source_id'] in selected)
    if len(rows) != len(selected) or len({r['source_id'] for r in rows}) != len(selected):
        raise ValueError('Analysis/final membership join is not one-to-one')
    low = manifest['thresholds']['medium']
    high = manifest['thresholds']['high']
    if any(r['split'] != 'train' or not low < r['reasoning_tokens'] <= high for r in rows):
        raise ValueError('Unexpected final high row')
    rows.sort(key=lambda r: r['source_id'])
    if limit:
        rows = rows[:limit]
    identity = dict(manifest_sha256=digest(manifest_path), analysis_sha256=digest(analysis_path),
                    audit_code_sha256=digest(Path(__file__)),
                    executor_sha256=digest(Path(__file__).parents[1]/'execution.py'),
                    selected_ids_sha256=fingerprint([r['source_id'] for r in rows]), limit=limit,
                    source=SOURCE, thresholds=manifest['thresholds'])
    output = source/'audits'/('high-train-'+fingerprint(identity)[:16])
    spec = output/'identity.json'
    if spec.exists() and json.loads(spec.read_text()) != identity:
        raise ValueError('Audit identity changed')
    save(spec, identity)
    records = []
    with mysql_server() as (admin, reader):
        for start in range(0, len(rows), 100):
            batch = rows[start:start+100]
            path = output/'rows'/f'{start:06d}.json'
            if path.exists():
                saved = json.loads(path.read_text())
                chunk = saved['records']
                if (saved['sha256'] != fingerprint(chunk) or
                        [r['source_id'] for r in chunk] != [r['source_id'] for r in batch]):
                    raise ValueError('Audit journal changed')
            else:
                chunk = []
                for row in batch:
                    result = execute_pair(admin, reader, row['sql_context'], row['sql'], row['teacher_sql'])
                    if result['status'] == 'infrastructure_error':
                        raise RuntimeError(result['reason'])
                    chunk.append(dict(source_id=row['source_id'], original_group=row['budget'],
                        question=row['question'], reference_sql=row['sql'], teacher_sql=row['teacher_sql'],
                        reasoning_tokens=row['reasoning_tokens'], comparison=result))
                save(path, dict(records=chunk, sha256=fingerprint(chunk)))
            records.extend(chunk)
            if start % 1000 == 0:
                volume.commit()
                print(json.dumps(dict(processed=len(records), expected=len(rows))), flush=True)
    report = dict(identity=identity, output=str(output), complete=True,
                  full_bin=not bool(limit), final_bin_rows=bucket['rows'], **summarize(records))
    save(output/'summary.json', report)
    volume.commit()
    return report


@app.local_entrypoint()
def main(limit: int = 0):
    print(json.dumps(audit.remote(limit), indent=2))
