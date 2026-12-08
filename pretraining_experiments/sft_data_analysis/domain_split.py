"""Reserve entire SQL domain labels, purging train families that touch validation."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import pyarrow.parquet as pq

from .analyze import TOKENIZER_SHA256
from .chat import digest
from .split import BucketWriter, SEED, THRESHOLDS, budget_for, stable_hash


def heldout_domains(domains, fraction=0.1, seed=SEED):
    """Choose approximately 10% of unique domain labels in a fixed hash order.

    Labels are the source column's exact strings. This deliberately does not
    pretend that related labels such as finance/financial services are unrelated
    semantic topics. Selection uses no model losses or evaluation outcomes.
    """
    domains = set(domains)
    if len(domains) < 2 or not 0 < fraction < 0.5:
        raise ValueError('Need multiple domains and a holdout fraction below 0.5')
    if any(not isinstance(d, str) or not d.strip() for d in domains):
        raise ValueError('Every task needs a nonempty domain label')
    ordered = sorted(domains, key=lambda d: stable_hash([seed, 'sql-heldout-domain', d]))
    return set(ordered[:max(1, round(fraction * len(ordered)))])


def plan_domains(rows, previous_assignments, validation_domains):
    """Return one decision per task, preserving both domain and family separation.

    rows carries id/domain/sql_complexity; previous_assignments carries verified
    source_id/schema_group/budget. A training-domain task sharing a validation
    family is excluded, rather than moved to validation: moving it would break
    the promise that validation contains only its reserved domain labels.
    """
    previous = {r['source_id']: r for r in previous_assignments}
    if len(previous) != len(previous_assignments) or len(rows) != len(previous):
        raise ValueError('Task assignments must cover unique source IDs')
    if len({r['id'] for r in rows}) != len(rows) or {r['id'] for r in rows} != set(previous):
        raise ValueError('Source IDs differ from the verified family assignments')
    all_domains = {r['domain'] for r in rows}
    if not validation_domains or not validation_domains < all_domains:
        raise ValueError('Validation must reserve a proper subset of domains')
    validation_families = {previous[r['id']]['schema_group'] for r in rows
                           if r['domain'] in validation_domains}
    result = []
    for row in rows:
        old = previous[row['id']]
        split = ('val' if row['domain'] in validation_domains else
                 'excluded' if old['schema_group'] in validation_families else 'train')
        result.append(dict(source_id=row['id'], schema_group=old['schema_group'],
                           budget=old['budget'] or 'missing', domain=row['domain'],
                           sql_complexity=row['sql_complexity'], split=split,
                           exclusion_reason='family_in_validation' if split == 'excluded' else ''))
    return result


def build_domain_split(bundle, name='splits-domain-v2', base_name='splits-v1'):
    """Write new SQL Parquets and a manifest referencing unchanged chat files.

    bundle is the prior mounted preparation directory. Family IDs, rendered
    schemas, reasoning text and lengths are reused from the checksum-verified
    base split. Chat files are referenced by bundle-relative paths so this SQL
    change need not duplicate hundreds of MB or alter the chat experiment.
    Output directories are never overwritten; manifest.json is published last.
    """
    bundle = Path(bundle)
    if any(Path(n).name != n or n in ('', '.', '..') for n in (name, base_name)):
        raise ValueError('Split names must be single directory names')
    output, base = bundle / name, bundle / base_name
    if output.exists():
        raise FileExistsError(output)
    source = json.loads((bundle / 'source-manifest.json').read_text())
    previous = json.loads((base / 'manifest.json').read_text())
    if (source['workspace'] != 'ansh251' or previous['workspace'] != 'ansh251'
            or source['tokenizer_sha256'] != TOKENIZER_SHA256
            or previous['tokenizer_sha256'] != TOKENIZER_SHA256
            or previous['thresholds'] != THRESHOLDS):
        raise ValueError('Unexpected workspace, tokenizer or budget thresholds')
    candidate = 'prepared/mysql-candidates.parquet'
    inputs = {candidate: source['files'][candidate]}
    inputs.update({base_name + '/' + p: m for p, m in previous['files'].items()
                   if p.startswith(('sql/', 'sql_optional_zero/'))})
    for relative, meta in inputs.items():
        path = bundle / relative
        if path.stat().st_size != meta['bytes'] or digest(path) != meta['sha256']:
            raise ValueError(f'Input checksum differs: {relative}')

    rows = pq.read_table(bundle / candidate, columns=['id', 'domain', 'sql_complexity']).to_pylist()
    old_assignments = pq.read_table(base / 'sql/task-assignments.parquet').to_pylist()
    reserved = heldout_domains(r['domain'] for r in rows)
    decisions = plan_domains(rows, old_assignments, reserved)
    by_id = {r['source_id']: r for r in decisions}
    writer = BucketWriter(output)
    output.mkdir()
    positive_seen, zero_seen = set(), set()
    complexity, domains, families = (defaultdict(Counter), defaultdict(set), defaultdict(set))
    try:
        writer.write('sql/task-assignments.parquet', decisions)
        for relative in sorted(previous['files']):
            is_zero = relative.startswith('sql_optional_zero/')
            if not is_zero and relative not in {
                    f'sql/{s}/{b}.parquet' for s in ('train', 'val') for b in ('low', 'medium', 'high')}:
                continue
            seen = zero_seen if is_zero else positive_seen
            for batch in pq.ParquetFile(base / relative).iter_batches(batch_size=128):
                buckets = defaultdict(list)
                for record in batch.to_pylist():
                    key = record['source_id']
                    if key in seen:
                        raise ValueError(f'Duplicate response for source ID {key}')
                    seen.add(key)
                    info = by_id[key]
                    if info['schema_group'] != record['schema_group']:
                        raise ValueError('Family assignment differs from the saved example')
                    if not is_zero and not budget_for(record['reasoning_tokens']) == record['budget'] == info['budget']:
                        raise ValueError('Reasoning budget differs from the saved token measurement')
                    split = info['split']
                    if not is_zero:
                        complexity[split][info['sql_complexity']] += 1
                    if split == 'excluded':
                        continue
                    record.update(split=split, domain=info['domain'], sql_complexity=info['sql_complexity'])
                    path = (f'sql_optional_zero/{split}.parquet' if is_zero else
                            f"sql/{split}/{record['budget']}.parquet")
                    buckets[path].append(record)
                for path, records in buckets.items():
                    writer.write(path, records)
    finally:
        writer.close()
    expected_positive = {r['source_id'] for r in decisions if r['budget'] != 'missing'}
    if positive_seen != expected_positive or zero_seen != set(by_id):
        raise ValueError('Response variants do not cover the expected task IDs')
    for r in decisions:
        if r['split'] != 'excluded':
            domains[r['split']].add(r['domain'])
            families[r['split']].add(r['schema_group'])
    domain_overlap = len(domains['train'] & domains['val'])
    family_overlap = len(families['train'] & families['val'])
    if domain_overlap or family_overlap or domains['val'] != reserved:
        raise ValueError('Domain/family holdout invariant failed')
    required = {f'sql/{s}/{b}.parquet' for s in ('train', 'val') for b in ('low', 'medium', 'high')}
    if not required <= writer.counts.keys():
        raise ValueError('A required budget/split is empty')
    files = {p: dict(rows=n, bytes=(output / p).stat().st_size, sha256=digest(output / p),
                     path=name + '/' + p) for p, n in sorted(writer.counts.items())}
    for path, meta in previous['files'].items():
        if path.startswith('smoltalk/'):
            original = base / path
            if original.stat().st_size != meta['bytes'] or pq.ParquetFile(original).metadata.num_rows != meta['rows']:
                raise ValueError('Inherited chat file size/row count differs')
            files[path] = dict(**meta, path=base_name + '/' + path, inherited=True)
    tasks = Counter(r['split'] for r in decisions)
    traces = Counter(r['split'] for r in decisions if r['budget'] != 'missing')
    main = {s: traces[s] + files[f'smoltalk/{s}.parquet']['rows'] for s in ('train', 'val')}
    report = dict(format_version=2, workspace='ansh251', environment='main', volume='sqlgen-sft-data',
                  bundle=bundle.name, output=name, base_split=base_name, seed=SEED,
                  validation_domain_fraction=0.1, thresholds=THRESHOLDS, thresholds_finalized=True,
                  tokenizer_sha256=TOKENIZER_SHA256, sql_input_files_verified=len(inputs),
                  base_manifest_sha256=digest(base / 'manifest.json'),
                  path_policy='Every files entry path is relative to the preparation bundle, not this split directory',
                  format='Example-level Parquet; final formatting and assistant masks still required',
                  sql=dict(tasks=len(rows), task_counts=dict(tasks), supplied_traces=len(positive_seen),
                           trace_counts=dict(traces), domain_lists={s: sorted(d) for s, d in domains.items()},
                           domain_overlap=domain_overlap, family_overlap=family_overlap,
                           complexity_counts={s: dict(c) for s, c in complexity.items()},
                           selection='First 10% of source domain labels ordered by SHA256([seed, sql-heldout-domain, label])',
                           purge='Exclude training-domain tasks whose saved family occurs in a validation domain'),
                  chat=previous['chat'], main_counts=main, chat_test=files['smoltalk/test.parquet']['rows'],
                  files=files, training_submitted=False,
                  limitations=['Domain separation applies to exact SQL source labels, not semantic aliases.',
                               'Chat/pretraining may contain the reserved subjects.',
                               'Schema grouping does not catch every renamed schema or paraphrase.'])
    (output / 'manifest.json').write_text(json.dumps(report, indent=2))
    return report
