"""Create mechanically justified SQL abstentions without inventing reasoning traces."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp

from pretraining_experiments.sft_data_analysis.analyze import CONTEXT, TOKENIZER_SHA256, load_tokenizer
from pretraining_experiments.sft_data_analysis.chat import digest, render_conversation
from pretraining_experiments.sft_data_analysis.split import SEED, normalized_text, stable_hash

KINDS = ('different_domain_schema', 'same_domain_wrong_schema', 'missing_required_table')


@dataclass(frozen=True)
class Schema:
    """Rendered CREATE TABLE definitions, with exact names for missing-table checks."""
    definitions: tuple

    @property
    def names(self):
        return frozenset(name for name, ddl in self.definitions)

    @property
    def text(self):
        return ';\n'.join(ddl for name, ddl in self.definitions) + ';'

    @property
    def identity(self):
        return stable_hash(sorted((name, ddl) for name, ddl in self.definitions))


def table_schema(context):
    """Retain CREATE TABLE definitions, never fixture INSERTs or their values."""
    definitions = []
    for node in sqlglot.parse(context, read='mysql'):
        if isinstance(node, exp.Create) and isinstance(node.this, exp.Schema) and node.kind == 'TABLE':
            definitions.append((node.this.this.name.casefold(), node.sql(dialect='mysql', comments=False)))
    if not definitions or len({name for name, ddl in definitions}) != len(definitions):
        raise ValueError('Expected unique CREATE TABLE definitions')
    return Schema(tuple(definitions))


def explicitly_named(question, name):
    """Require literal table intent rather than infer it from a business topic.

    'customers table', 'table customers', quoted identifiers, and underscore
    identifiers qualify. 'How many customers?' alone does not: another schema
    could call those people/accounts, so a random mismatch is not proof.
    """
    value = re.escape(name)
    bounded = r'(?<!\w)' + value + r'(?!\w)'
    if '_' in name and re.search(bounded, question, re.IGNORECASE):
        return True
    quoted = r'[`\"\x27]' + value + r'[`\"\x27]'
    described = (r'\btable\s+(?:(?:called|named)\s+)?[`\"\x27]?' + bounded +
                 r'|' + bounded + r'[`\"\x27]?\s+table\b')
    return bool(re.search(quoted + '|' + described, question, re.IGNORECASE))


def explicit_requirements(row, schema):
    """Return literal question tables actually referenced by its source SQL.

    CTE aliases are not physical table requirements. Unsupported external tables
    are rejected; the source reference must be grounded in its original schema.
    """
    candidates = {name for name in schema.names if explicitly_named(row['sql_prompt'], name)}
    if not candidates:
        return frozenset()
    query = sqlglot.parse_one(row['sql'], read='mysql')
    aliases = {node.alias_or_name.casefold() for node in query.find_all(exp.CTE)}
    referenced = {node.name.casefold() for node in query.find_all(exp.Table) if node.name}
    if referenced - schema.names - aliases:
        return frozenset()
    # A CTE can shadow a real table name. Conservatively exclude that name
    # rather than mislabel its absence as an unavailable physical table.
    return frozenset((candidates & referenced & schema.names) - aliases)


def schema_messages(question, schema, answer):
    """Use user/assistant messages only, without an added system instruction."""
    return [dict(role='user', content=f'Schema:\n{schema.text}\n\nQuestion:\n{question}'),
            dict(role='assistant', content=answer)]


def missing_response(names):
    """Ask for missing definitions, without claiming the actual DB lacks tables."""
    tables = ', '.join('`' + name + '`' for name in sorted(names))
    noun = 'definition' if len(names) == 1 else 'definitions'
    return (f'The provided schema is insufficient: it does not include the required table '
            f'{noun} for {tables}. Please provide the relevant schema so I can generate the query.')


def choose_negative(row, schema, requirements, preferred, donors, domain_donors):
    """Choose a reproducible missing-definition context from the same data split.

    Prefer matching table counts for schema swaps, avoiding a simple schema-size
    cue. A partial context removes a named required table but keeps at least one
    genuine definition. Never change column names/types within retained tables.
    """
    order = [preferred] + [k for k in KINDS if k != preferred]
    for kind in order:
        if kind == 'missing_required_table':
            if len(schema.names) < 2:
                continue
            name = sorted(requirements, key=lambda n: stable_hash([SEED, row['id'], n]))[0]
            altered = Schema(tuple(d for d in schema.definitions if d[0] != name))
            return kind, row, altered
        pool = domain_donors[row['domain']] if kind == 'same_domain_wrong_schema' else donors
        start = int(stable_hash([SEED, row['id'], kind])[:12], 16) % len(pool)
        fallback = None
        for offset in range(min(len(pool), 256)):
            donor = pool[(start + offset) % len(pool)]
            candidate = donor['_schema']
            same_domain = donor['domain'] == row['domain']
            if (same_domain != (kind == 'same_domain_wrong_schema') or
                    donor['_family'] == row['_family'] or candidate.names & schema.names):
                continue
            if len(candidate.names) == len(schema.names):
                return kind, donor, candidate
            fallback = fallback or (kind, donor, candidate)
        if fallback:
            return fallback
    return None


def make_records(row, donor, provided, kind, requirements, split):
    """Return one abstention record; normal SQL answers belong to the main corpus."""
    missing = sorted(requirements - provided.names)
    if not missing or not all(explicitly_named(row['sql_prompt'], n) for n in missing):
        raise ValueError('A negative needs an explicitly requested, absent table definition')
    pair = f'{split}-{row["id"]}'
    common = dict(pair_id=pair, source_id=row['id'], split=split, domain=row['domain'],
                  source_schema_group=row['_family'], question=row['sql_prompt'])
    negative = dict(**common, answerable=False, negative_type=kind, missing_tables=missing,
                    schema=provided.text, schema_hash=provided.identity,
                    provided_schema_source_id=donor['id'], provided_schema_domain=donor['domain'],
                    provided_schema_group=donor['_family'],
                    messages=schema_messages(row['sql_prompt'], provided, missing_response(missing)))
    return [negative]


def audit_records(by_split, *, allow_controls=False):
    """Check missing-table proof, unique examples and split boundaries.

    allow_controls is only for validating historical mixed files during a
    migration. Current generated/active abstention data must be negative-only.
    """
    all_ids, all_families, all_domains, all_schemas, all_questions = {}, {}, {}, {}, {}
    summaries = {}
    for split, rows in by_split.items():
        pairs = defaultdict(list)
        for row in rows:
            pairs[row['pair_id']].append(row)
            if row['answerable'] and not allow_controls:
                raise ValueError('Answerable controls do not belong in the abstention bucket')
            if row['split'] != split:
                raise ValueError('Example stored in the wrong split')
            if [m['role'] for m in row['messages']] != ['user', 'assistant']:
                raise ValueError('Expected user/assistant messages without a system prompt')
            expected_user = f"Schema:\n{row['schema']}\n\nQuestion:\n{row['question']}"
            if row['messages'][0]['content'] != expected_user:
                raise ValueError('User message differs from the saved question/schema')
            if not row['answerable']:
                names = table_schema(row['schema']).names
                if not row['missing_tables'] or any(n in names or not explicitly_named(row['question'], n)
                                                    for n in row['missing_tables']):
                    raise ValueError('Missing-table proof failed')
                if '<sql>' in row['messages'][-1]['content']:
                    raise ValueError('Abstention target must not contain guessed SQL')
        for pair in pairs.values():
            if allow_controls:
                if len(pair) != 2 or {r['answerable'] for r in pair} != {True, False}:
                    raise ValueError('Historical pairs need one negative and one control')
            elif len(pair) != 1:
                raise ValueError('Each source question needs exactly one abstention example')
            if len({r['question'] for r in pair}) != 1:
                raise ValueError('Paired questions differ')
        all_ids[split] = {r[k] for r in rows for k in ('source_id', 'provided_schema_source_id')}
        all_families[split] = {r[k] for r in rows for k in ('source_schema_group', 'provided_schema_group')}
        all_domains[split] = {r[k] for r in rows for k in ('domain', 'provided_schema_domain')}
        all_schemas[split] = {r['schema_hash'] for r in rows}
        all_questions[split] = {normalized_text(r['question']) for r in rows}
        summaries[split] = dict(rows=len(rows), answerable=sum(r['answerable'] for r in rows),
                               abstain=sum(not r['answerable'] for r in rows),
                               negative_types=dict(Counter(r['negative_type'] for r in rows if not r['answerable'])))
        summaries[split]['pairs' if allow_controls else 'source_questions'] = len(pairs)
    overlaps = {name: len(values['train'] & values['val']) for name, values in (
        ('source_or_donor_id', all_ids), ('family', all_families), ('domain', all_domains),
        ('provided_schema', all_schemas), ('question', all_questions))}
    if any(overlaps.values()):
        raise ValueError(f'Train/validation overlap: {overlaps}')
    return dict(splits=summaries, overlaps=overlaps)


def build_dataset(bundle, output_name='abstention-v1', train_pairs=3000, val_pairs=300):
    """Write negative-only chat-style Parquets next to the normal SQL corpus.

    Source task/schema/donor assignment is inherited from splits-domain-v2,
    before negative construction. Legacy train_pairs/val_pairs argument names
    now cap source-question/example counts. These are ceilings: do not
    weaken literal-table evidence to fill a quota. No source files are modified,
    no SQL is executed, no training starts, and no vocabulary tokens are added.
    """
    bundle = Path(bundle)
    if Path(output_name).name != output_name or output_name in ('', '.', '..') or min(train_pairs, val_pairs) < 1:
        raise ValueError('Choose a new output name and positive example-count ceilings')
    output = bundle / output_name
    if output.exists():
        raise FileExistsError(output)
    base_path = bundle / 'splits-domain-v2/manifest.json'
    base = json.loads(base_path.read_text())
    source = json.loads((bundle / 'source-manifest.json').read_text())
    if base['workspace'] != 'ansh251' or base['tokenizer_sha256'] != TOKENIZER_SHA256:
        raise ValueError('Unexpected workspace/tokenizer')
    candidate = bundle / 'prepared/mysql-candidates.parquet'
    expected = source['files']['prepared/mysql-candidates.parquet']
    assignment = bundle / base['files']['sql/task-assignments.parquet']['path']
    for path, meta in ((candidate, expected), (assignment, base['files']['sql/task-assignments.parquet'])):
        if path.stat().st_size != meta['bytes'] or digest(path) != meta['sha256']:
            raise ValueError('Input checksum differs: ' + str(path.name))
    assignments = {r['source_id']: r for r in pq.read_table(assignment).to_pylist()}
    pool, skipped = defaultdict(list), Counter()
    raw = pq.read_table(candidate, columns=['id', 'sql_prompt', 'sql_context', 'sql', 'domain']).to_pylist()
    if {r['id'] for r in raw} != set(assignments) or len(raw) != len(assignments):
        raise ValueError('Source IDs differ from the saved assignment audit')
    cache = {}
    for row in raw:
        meta = assignments[row['id']]
        if meta['split'] == 'excluded':
            continue
        if row['domain'] != meta['domain']:
            raise ValueError('Source domain differs from the assignment audit')
        text = row['sql_context']
        try:
            if text not in cache:
                cache[text] = table_schema(text)
            row['_schema'] = cache[text]
        except (ValueError, sqlglot.errors.SqlglotError):
            skipped['unsupported_source_schema'] += 1
            continue
        row['_family'] = meta['schema_group']
        pool[meta['split']].append(row)
        if sum(map(len, pool.values())) % 10000 == 0:
            print(json.dumps({'prepared_source_schemas': sum(map(len, pool.values()))}), flush=True)
    tokenizer = load_tokenizer(bundle / 'tokenizer')
    outputs, examples = {}, {}
    eligible = {}
    for split, ceiling in (('train', train_pairs), ('val', val_pairs)):
        donors = sorted(pool[split], key=lambda r: stable_hash([SEED, 'abstention-donor', r['id']]))
        by_domain = defaultdict(list)
        for row in donors:
            by_domain[row['domain']].append(row)
        anchors = sorted(pool[split], key=lambda r: stable_hash([SEED, 'abstention-anchor', r['id']]))
        records, qualifying, seen_questions = [], 0, set()
        for row in anchors:
            required = explicit_requirements(row, row['_schema'])
            if not required:
                skipped[split + '/no_explicit_required_table'] += 1
                continue
            qualifying += 1
            if len(records) >= ceiling:
                continue
            question_key = normalized_text(row['sql_prompt'])
            if question_key in seen_questions:
                skipped[split + '/repeated_question'] += 1
                continue
            preferred = KINDS[len(records) % len(KINDS)]
            choice = choose_negative(row, row['_schema'], required, preferred, donors, by_domain)
            if choice is None:
                skipped[split + '/no_safe_negative'] += 1
                continue
            kind, donor, altered = choice
            generated = make_records(row, donor, altered, kind, required, split)
            texts = [render_conversation(r['messages']) for r in generated]
            ids = tokenizer(texts, add_special_tokens=False, truncation=False, padding=False,
                            return_attention_mask=False, return_token_type_ids=False)['input_ids']
            if any(len(sequence) + 1 > CONTEXT for sequence in ids):
                skipped[split + '/over_context_example'] += 1
                continue
            for record, sequence in zip(generated, ids):
                record['conversation_tokens'] = len(sequence) + 1
            records.extend(generated)
            seen_questions.add(question_key)
        if not records:
            raise ValueError('No safe abstention examples available for ' + split)
        eligible[split] = qualifying
        outputs[split] = records
        examples[split] = records[:6]
    audited = audit_records(outputs)
    output.mkdir()
    files = {}
    for split, records in outputs.items():
        path = output / (split + '.parquet')
        pq.write_table(pa.Table.from_pylist(records), path, compression='zstd')
        files[path.name] = dict(rows=len(records), bytes=path.stat().st_size, sha256=digest(path))
    (output / 'examples.json').write_text(json.dumps(examples, indent=2))
    report = dict(workspace='ansh251', environment='main', volume='sqlgen-sft-data', bundle=bundle.name,
                  output=output_name, seed=SEED, tokenizer_sha256=TOKENIZER_SHA256,
                  parent_split='splits-domain-v2', parent_manifest_sha256=digest(base_path),
                  requested_examples=dict(train=train_pairs, val=val_pairs), eligible_anchors=eligible,
                  skipped=dict(skipped), **audited, files=files, training_submitted=False,
                  system_prompt=False, message_roles=['user', 'assistant'],
                  abstention_only=True,
                  context='Provisional Role headers and one final EOS; no truncation',
                  source_policy='Current retained domain-v2 MySQL pool, not the full 64,550-row source',
                  training_policy='Abstention-only auxiliary bucket; normal SQL/chat files supply answerable examples',
                  limitations=['Literal table requests only; not complete semantic unanswerability coverage.',
                               'No missing-column, ambiguous-business-rule, or live retrieval-error labels.',
                               'Label audits do not establish learned abstention before SFT.'])
    (output / 'manifest.json').write_text(json.dumps(report, indent=2))
    return report


def remove_system_messages(bundle, output_name='abstention-v1', *, abstention_only=False):
    """Update an existing bucket in place, retaining a checksum-addressed backup.

    Remove system roles and, when requested, answerable controls. Kept examples'
    questions, schemas, targets and assignments stay fixed. Publish the manifest
    last so readers can detect an interrupted rewrite by checksum.
    """
    bundle = Path(bundle)
    if Path(output_name).name != output_name or output_name in ('', '.', '..'):
        raise ValueError('Choose a dataset directory name')
    output = bundle / output_name
    manifest_path = output / 'manifest.json'
    original_bytes = manifest_path.read_bytes()
    original_hash = digest(manifest_path)
    previous = json.loads(original_bytes)
    if previous['tokenizer_sha256'] != TOKENIZER_SHA256:
        raise ValueError('Unexpected tokenizer')
    records, removed, controls_removed = {}, 0, 0
    for split in ('train', 'val'):
        path = output / (split + '.parquet')
        expected = previous['files'][path.name]
        if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError('Existing dataset checksum differs')
        records[split] = pq.read_table(path).to_pylist()
        if abstention_only:
            controls_removed += sum(row['answerable'] for row in records[split])
            records[split] = [row for row in records[split] if not row['answerable']]
        for row in records[split]:
            old_messages = row['messages']
            row['messages'] = [m for m in old_messages if m['role'] != 'system']
            removed += len(old_messages) - len(row['messages'])
    allow_controls = any(row['answerable'] for rows in records.values() for row in rows)
    audited = audit_records(records, allow_controls=allow_controls)
    if (not abstention_only and audited['splits'] != previous['splits']) or any(audited['overlaps'].values()):
        raise ValueError('Dataset membership or labels changed')
    if abstention_only and any(audited['splits'][s]['rows'] != previous['splits'][s]['abstain'] for s in records):
        raise ValueError('Abstention examples were lost during filtering')
    if (not removed and not controls_removed and previous.get('system_prompt') is False
            and (not abstention_only or previous.get('abstention_only') is True)):
        return previous
    backup = output / 'history' / original_hash[:16]
    backup.mkdir(parents=True, exist_ok=True)
    for name in ('train.parquet', 'val.parquet', 'manifest.json', 'examples.json'):
        path = output / name
        if path.exists():
            target = backup / name
            if target.exists() and digest(target) != digest(path):
                raise ValueError('Existing historical backup differs')
            if not target.exists():
                shutil.copyfile(path, target)
    tokenizer = load_tokenizer(bundle / 'tokenizer')
    temporary = output / ('.no-system-' + original_hash[:16])
    temporary.mkdir(exist_ok=True)
    files = {}
    for split, rows in records.items():
        for start in range(0, len(rows), 128):
            batch = rows[start:start + 128]
            ids = tokenizer([render_conversation(r['messages']) for r in batch],
                            add_special_tokens=False, truncation=False, padding=False,
                            return_attention_mask=False, return_token_type_ids=False)['input_ids']
            for row, sequence in zip(batch, ids):
                row['conversation_tokens'] = len(sequence) + 1
                if row['conversation_tokens'] > CONTEXT:
                    raise ValueError('Modified conversation exceeds context')
        path = temporary / (split + '.parquet')
        pq.write_table(pa.Table.from_pylist(rows), path, compression='zstd')
        files[path.name] = dict(rows=len(rows), bytes=path.stat().st_size, sha256=digest(path))
    examples = {}
    for split, rows in records.items():
        selected = []
        for kind in KINDS:
            negative = next((r for r in rows if r['negative_type'] == kind), None)
            if negative is not None:
                selected.extend(r for r in rows if r['pair_id'] == negative['pair_id'])
        examples[split] = selected
    (temporary / 'examples.json').write_text(json.dumps(examples, indent=2))
    result = dict(previous, files=files, system_prompt=False, message_roles=['user', 'assistant'],
                  splits=audited['splits'], overlaps=audited['overlaps'],
                  format_revision=3 if abstention_only else 2,
                  system_messages_removed_in_revision=removed, supersedes_manifest_sha256=original_hash,
                  historical_backup=str(backup.relative_to(output)),
                  context='User/assistant Role headers and one final EOS; no system message or truncation')
    if abstention_only:
        result.update(abstention_only=True, answerable_controls_removed=controls_removed,
                      training_policy='Abstention-only auxiliary bucket; normal SQL/chat files supply answerable examples')
        result['requested_examples'] = result.pop('requested_pairs', result.get('requested_examples'))
    (temporary / 'manifest.json').write_text(json.dumps(result, indent=2))
    for name in ('train.parquet', 'val.parquet', 'examples.json', 'manifest.json'):
        (temporary / name).replace(output / name)
    temporary.rmdir()
    return result
