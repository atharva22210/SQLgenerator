"""Finalize budget buckets and reproducible, grouped SFT holdouts on CPU.

The outputs are example-level Parquet, not concatenated pretraining .bin files:
SFT still needs an explicit chat template and assistant-only loss masking.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq
import sqlglot

from data.grouped_sql import SQLFingerprintTokenizer, statement_hashes
from .analyze import CONTEXT, TOKENIZER_SHA256, reasoning_text, schema_only
from .chat import digest

SEED = 42
VAL_FRACTION = 0.1
THRESHOLDS = {'low_max': 400, 'medium_max': 450, 'high_max': 1024}


def stable_hash(value):
    """Hash JSON values without Python's process-dependent hash randomization."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def normalized_text(text):
    """Ignore case and whitespace for grouping, never for the saved model text."""
    return re.sub(r'\s+', ' ', text).strip().casefold()


def budget_for(length):
    """Map a measured reasoning-content length to the user-approved category."""
    if not 1 <= length <= THRESHOLDS['high_max']:
        raise ValueError(f'Positive trace outside finalized budgets: {length}')
    return 'low' if length <= 400 else 'medium' if length <= 450 else 'high'


def schema_features(context):
    """Return normalized per-table DDL hashes, excluding all fixture INSERTs.

    Rows sharing even one table definition belong together, including a schema
    appearing alone in one question and alongside another table in another.
    Column order is ignored only in this grouping key, not in the saved schema.
    Table/column names remain meaningful; arbitrary renamings are not detected.
    """
    keys = []
    for node in sqlglot.parse(context, read='mysql'):
        if not isinstance(node, sqlglot.exp.Create):
            continue
        canonical = node.copy()
        if isinstance(canonical.this, sqlglot.exp.Schema):
            canonical.this.set('expressions', sorted(canonical.this.expressions,
                key=lambda part: part.sql(dialect='mysql', normalize=True, comments=False)))
        keys.append('ddl:' + stable_hash(canonical.sql(dialect='mysql', normalize=True, comments=False)))
    if not keys:
        raise ValueError('SQL candidate has no CREATE schema')
    return keys


def sql_groups(rows):
    """Return source_id -> connected family; link shared DDL or identical SQL.

    A transitive connection matters: if A shares a table with B and B shares
    another table with C, splitting A and C apart would put B in both sides.
    Every response variant later inherits this single task-level assignment.
    """
    parent = {r['id']: r['id'] for r in rows}
    owners = {}
    lexer = SQLFingerprintTokenizer()

    def root(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    for index, row in enumerate(rows):
        statements = statement_hashes(row['sql'], lexer)
        if not statements:
            raise ValueError(f"Cannot fingerprint SQL task {row['id']}")
        features = schema_features(row['sql_context']) + [
            'sql:' + hashlib.sha256(b''.join(statements)).hexdigest(),
            'question:' + stable_hash(normalized_text(row['sql_prompt']))]
        for feature in features:
            other = owners.setdefault(feature, row['id'])
            a, b = root(row['id']), root(other)
            parent[max(a, b)] = min(a, b)
        if (index + 1) % 10000 == 0:
            print(json.dumps({'sql_grouped': index + 1}), flush=True)
    return {r['id']: f'sql-family-{root(r["id"])}' for r in rows}


def assign_groups(group_labels, namespace, seed=SEED, fraction=VAL_FRACTION):
    """Map group IDs to train/val, approximately stratifying their label counts.

    group_labels maps each indivisible group to a Counter of budget labels (SQL)
    or source labels (chat). In a fixed hash order, add a group to validation
    only when it reduces distance from the requested per-label row counts.
    This keeps large families intact; exact 90/10 counts are not promised.
    """
    if len(group_labels) < 2 or not 0 < fraction < 0.5:
        raise ValueError('Need multiple groups and a validation fraction between 0 and 0.5')
    total = sum(group_labels.values(), Counter())
    target = {k: fraction * n for k, n in total.items()}
    order = sorted(group_labels, key=lambda key: stable_hash([seed, namespace, key]))
    counts = Counter()
    chosen = set()
    for group in order:
        labels = group_labels[group]
        improvement = sum((abs(counts[k] - target[k]) - abs(counts[k] + n - target[k])) / total[k]
                          for k, n in labels.items())
        if improvement > 0 and len(chosen) + 1 < len(order):
            chosen.add(group)
            counts.update(labels)
    if not chosen:
        chosen.add(min(order, key=lambda g: sum(group_labels[g].values())))
    return {g: 'val' if g in chosen else 'train' for g in order}


class BucketWriter:
    """Write bounded batches into separate Parquet files; publish manifest last."""

    def __init__(self, output):
        self.output, self.writers, self.counts = output, {}, Counter()

    def write(self, relative, records):
        if not records:
            return
        table = pa.Table.from_pylist(records)
        if relative not in self.writers:
            path = self.output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writers[relative] = pq.ParquetWriter(path, table.schema, compression='zstd')
        writer = self.writers[relative]
        writer.write_table(table.cast(writer.schema))
        self.counts[relative] += len(records)

    def close(self):
        for writer in self.writers.values():
            writer.close()


def split_sql(bundle, writer):
    """Split all SQL tasks once, then emit each supplied trace in exactly one bin.

    A separate optional zero-response set uses the same task assignments. It is
    not added to the main reasoning dataset or mistaken for distinct questions.
    Token IDs in the older audit remain provisional; these files preserve text
    and labels so the final trainer can apply budget instructions and masks.
    """
    rows = pq.read_table(bundle / 'prepared/mysql-candidates.parquet').to_pylist()
    by_id = {r['id']: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate SQL source IDs')
    groups = sql_groups(rows)
    lengths = pq.read_table(bundle / 'analysis/sql/sql-tokenized.parquet',
                           columns=['source_id', 'reasoning_tokens', 'reasoning_parse_status']).to_pylist()
    if {r['source_id'] for r in lengths} != set(by_id) or len(lengths) != len(rows):
        raise ValueError('Token audit does not match SQL candidates')
    labels = defaultdict(Counter)
    for row in lengths:
        if row['reasoning_parse_status'] not in ('decoded', 'missing'):
            raise ValueError('Unresolved malformed reasoning trace')
        category = budget_for(row['reasoning_tokens']) if row['reasoning_tokens'] is not None else 'missing'
        labels[groups[row['source_id']]][category] += 1
    assignments = assign_groups(labels, 'sql')
    assignment_rows, buckets = [], defaultdict(list)
    task_counts = Counter()
    for measured in lengths:
        row = by_id[measured['source_id']]
        group = groups[row['id']]
        split = assignments[group]
        task_counts[split] += 1
        trace = reasoning_text(row['reasoning_trace'])
        common = dict(source_id=row['id'], schema_group=group, split=split,
                      question=row['sql_prompt'], schema=schema_only(row['sql_context']), sql=row['sql'],
                      dataset_revision=row['dataset_revision'], source_split=row['source_split'],
                      source_index=row['source_index'])
        zero = dict(**common, budget='zero', reasoning='', reasoning_tokens=0)
        buckets[f'sql_optional_zero/{split}.parquet'].append(zero)
        category = None
        if trace is not None:
            category = budget_for(measured['reasoning_tokens'])
            buckets[f'sql/{split}/{category}.parquet'].append(dict(
                **common, budget=category, reasoning=trace, reasoning_tokens=measured['reasoning_tokens']))
        assignment_rows.append(dict(source_id=row['id'], schema_group=group, split=split, budget=category))
        if len(assignment_rows) % 256 == 0:
            for path, values in buckets.items():
                writer.write(path, values)
            buckets.clear()
    for path, values in buckets.items():
        writer.write(path, values)
    writer.write('sql/task-assignments.parquet', assignment_rows)
    group_splits = defaultdict(set)
    for row in assignment_rows:
        group_splits[row['schema_group']].add(row['split'])
    overlap = sum(len(s) > 1 for s in group_splits.values())
    if overlap:
        raise ValueError('SQL family crossed train/validation')
    return dict(tasks=len(rows), distinct_question_texts=len({r['sql_prompt'] for r in rows}),
                supplied_traces=sum(r['reasoning_tokens'] is not None for r in lengths),
                missing_traces=sum(r['reasoning_tokens'] is None for r in lengths),
                task_counts=dict(task_counts), families=len(labels), family_overlap=overlap,
                largest_family=max(sum(c.values()) for c in labels.values()),
                family_policy='Connected shared normalized CREATE definitions, lexical SQL answers, or normalized questions; fixtures excluded',
                zero_policy='Optional paired SQL-only responses; excluded from main reasoning counts')


def chat_identity(messages):
    """Return first-user grouping key and complete-conversation deduplication key.

    Responses to the same normalized opening question stay together, even when
    the assistant answer or system instruction differs. This catches exact
    prompt reuse; it is not semantic paraphrase detection.
    """
    users = [m['content'] for m in messages if m['role'] == 'user']
    if not users or not normalized_text(users[0]):
        raise ValueError('Chat conversation needs a nonempty first user message')
    # Deduplication preserves case/indentation: those can change code meaning.
    # The more permissive normalized prompt key groups rather than deletes.
    complete = [[m['role'], m['content']] for m in messages]
    return stable_hash(normalized_text(users[0])), stable_hash(complete)


def chat_rows(bundle, source_manifest, split):
    """Yield (official row index, raw record, saved length record) in source order."""
    lengths = pq.read_table(bundle / f'analysis/chat/{split}-lengths.parquet').to_pylist()
    index = 0
    for entry in source_manifest['files']:
        if entry['split'] != split:
            continue
        for batch in pq.ParquetFile(bundle / entry['path']).iter_batches(batch_size=128):
            for record in batch.to_pylist():
                measured = lengths[index]
                if measured['row'] != index or record['source'] != measured['source']:
                    raise ValueError('Chat source order differs from saved length audit')
                yield index, record, measured
                index += 1
    if index != len(lengths):
        raise ValueError('Chat source and length counts differ')


def split_chat(bundle, writer):
    """Reserve published test prompts, deduplicate, then split train by source.

    Over-context conversations are excluded whole from prepared files, never
    truncated. All original shards stay untouched on the Volume. The initial
    key pass retains only hashes/decisions, followed by one streaming write pass.
    """
    manifest = json.loads((bundle / 'chat-source-manifest.json').read_text())
    excluded = Counter()
    heldout_prompts, seen_test, seen_train = set(), set(), set()
    groups = defaultdict(Counter)
    test_decisions, train_decisions = {}, {}
    for index, row, measured in chat_rows(bundle, manifest, 'test'):
        group, full = chat_identity(row['messages'])
        heldout_prompts.add(group)  # Reserve even test prompts that exceed context.
        reason = 'over_context' if measured['conversation_tokens'] > CONTEXT else 'duplicate' if full in seen_test else None
        if reason is None:
            seen_test.add(full)
        test_decisions[index] = (group, full, reason)
        if reason:
            excluded['test/' + reason] += 1
    for index, row, measured in chat_rows(bundle, manifest, 'train'):
        group, full = chat_identity(row['messages'])
        reason = ('over_context' if measured['conversation_tokens'] > CONTEXT else
                  'published_test_prompt' if group in heldout_prompts else
                  'duplicate' if full in seen_train else None)
        if reason is None:
            seen_train.add(full)
        train_decisions[index] = (group, full, reason)
        if reason:
            excluded['train/' + reason] += 1
        else:
            groups[group][row['source']] += 1
    assignments = assign_groups(groups, 'chat')
    active_groups = {s: set() for s in ('train', 'val', 'test')}
    for source_split, selected in (('test', test_decisions), ('train', train_decisions)):
        buffers = defaultdict(list)
        audit = []
        for index, row, measured in chat_rows(bundle, manifest, source_split):
            group, full, reason = selected[index]
            split = 'excluded' if reason else 'test' if source_split == 'test' else assignments[group]
            audit.append(dict(source_split=source_split, source_row=index, group_id=group,
                              conversation_hash=full, split=split, exclusion_reason=reason or ''))
            if reason is None:
                active_groups[split].add(group)
                buffers[f'smoltalk/{split}.parquet'].append(dict(
                    source=row['source'], messages=row['messages'], source_split=source_split, source_row=index,
                    group_id=group, conversation_hash=full,
                    conversation_tokens=measured['conversation_tokens'],
                    assistant_content_tokens=measured['assistant_content_tokens']))
            if (index + 1) % 1024 == 0:
                for path, records in buffers.items():
                    writer.write(path, records)
                writer.write('smoltalk/assignments.parquet', audit)
                buffers.clear()
                audit.clear()
        for path, records in buffers.items():
            writer.write(path, records)
        writer.write('smoltalk/assignments.parquet', audit)
    overlaps = {f'{a}/{b}': len(active_groups[a] & active_groups[b])
                for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))}
    if any(overlaps.values()):
        raise ValueError(f'Chat prompt leaked across splits: {overlaps}')
    return dict(excluded=dict(excluded), prompt_group_overlap=overlaps,
                group_counts={k: len(v) for k, v in active_groups.items()},
                deduplication='Exact complete role/content conversation; first eligible source occurrence retained',
                grouping='Normalized first user message, irrespective of assistant answer or source',
                test_policy='Published test reserved; all its prompts excluded from train/val; raw sources unchanged',
                context_policy='Exclude whole conversations over 4096 under audited provisional template; final template must be rechecked')


def build_splits(bundle, name='splits-v1'):
    """Build labeled text Parquet buckets under bundle/name; never overwrite.

    bundle is the verified prior preparation directory on the mounted Volume.
    manifest.json is written only after counts, grouping audits and file hashes
    complete, making its presence the signal that the dataset can be consumed.
    """
    bundle = Path(bundle)
    source = json.loads((bundle / 'source-manifest.json').read_text())
    if source['workspace'] != 'ansh251' or source['tokenizer_sha256'] != TOKENIZER_SHA256:
        raise ValueError('Unexpected workspace or tokenizer')
    if Path(name).name != name or name in ('', '.', '..'):
        raise ValueError('Output name must be a single new directory name')
    expected = dict(source['files'])
    chat_sources = json.loads((bundle / 'chat-source-manifest.json').read_text())
    expected.update({r['path']: r for r in chat_sources['files']})
    sql_audit = json.loads((bundle / 'analysis/sql/analysis-manifest.json').read_text())
    expected.update({'analysis/sql/' + path: meta for path, meta in sql_audit['files'].items()})
    for relative, meta in expected.items():
        path = bundle / relative
        if path.stat().st_size != meta['bytes'] or digest(path) != meta['sha256']:
            raise ValueError(f'Input checksum differs: {relative}')
    output = bundle / name
    output.mkdir(exist_ok=False)
    writer = BucketWriter(output)
    try:
        sql = split_sql(bundle, writer)
        print(json.dumps({'sql_split': sql}), flush=True)
        chat = split_chat(bundle, writer)
    finally:
        writer.close()
    required = {f'sql/{s}/{b}.parquet' for s in ('train', 'val') for b in ('low', 'medium', 'high')}
    required |= {f'smoltalk/{s}.parquet' for s in ('train', 'val', 'test')}
    if not required <= writer.counts.keys():
        raise ValueError('Missing a nonempty required budget or chat split')
    files = {p: dict(rows=n, bytes=(output / p).stat().st_size, sha256=digest(output / p))
             for p, n in sorted(writer.counts.items())}
    report = dict(format_version=1, workspace='ansh251', environment='main', volume='sqlgen-sft-data',
                  bundle=bundle.name, output=name, seed=SEED, validation_fraction_target=VAL_FRACTION,
                  thresholds=THRESHOLDS, thresholds_finalized=True, tokenizer_sha256=TOKENIZER_SHA256,
                  input_files_verified=len(expected),
                  format='Example-level Parquet text and labels; not packed/masked trainer binaries',
                  sql=sql, chat=chat, files=files, training_submitted=False,
                  limitations=['Grouping does not detect every semantic paraphrase or renamed schema.',
                               'Holdout is relative to this SFT split, not proof of absence from pretraining.',
                               'Final formatting and assistant loss masks require a fresh context-fit check.'])
    (output / 'manifest.json').write_text(json.dumps(report, indent=2))
    return report
