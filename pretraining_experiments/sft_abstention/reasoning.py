"""Add reproducible, schema-grounded explanation variants to saved abstentions.

These are synthetic explanations built from visible schema facts, not copied
SQL reasoning: a source SQL rationale assumes the original, sufficient schema.
The missing-table proof and the inherited split stay fixed across budgets.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp

from .build import KINDS, audit_records, table_schema
from pretraining_experiments.sft_data_analysis.analyze import CONTEXT, TOKENIZER_SHA256, describe, load_tokenizer
from pretraining_experiments.sft_data_analysis.chat import digest, render_conversation
from pretraining_experiments.sft_data_analysis.messages import format_messages
from pretraining_experiments.sft_data_analysis.split import SEED, stable_hash

CAPS = {'zero': 0, 'low': 400, 'medium': 450}
RECIPE = 'visible-schema-explanations-v1'
ANCHOR_FIELDS = ('pair_id', 'source_id', 'split', 'domain', 'source_schema_group', 'question',
                 'answerable', 'negative_type', 'missing_tables', 'schema', 'schema_hash',
                 'provided_schema_source_id', 'provided_schema_domain', 'provided_schema_group')


def names_text(names):
    """Render actual identifiers without inventing tables or column mappings."""
    return ', '.join('`' + name + '`' for name in sorted(names))


def pick(row, budget, purpose, choices):
    """Choose wording independently of split and answerability, using stable IDs."""
    index = int(stable_hash([SEED, row['source_id'], budget, purpose])[:12], 16) % len(choices)
    return index, choices[index]


def schema_inventory(schema):
    """Describe visible tables and a bounded sample of their declared columns.

    Bounds control verbosity, not the evidence check: every table name is still
    checked for absence. Explicit 'shown' wording avoids implying omitted columns
    are absent. No source SQL, hidden domain label or original schema is used.
    """
    tables = []
    for name, ddl in schema.definitions[:3]:
        create = sqlglot.parse_one(ddl, read='mysql')
        columns = [node.name for node in create.this.expressions if isinstance(node, exp.ColumnDef)]
        shown = names_text(columns[:3])
        tables.append(f'`{name}` (columns shown: {shown})' if shown else f'`{name}`')
    suffix = f'; {len(schema.definitions) - 3} other table definitions are also supplied' if len(schema.definitions) > 3 else ''
    return '; '.join(tables) + suffix


def explanation_parts(row, budget):
    """Return (reasoning, clarification, template IDs) for one visible context.

    zero omits reasoning entirely. low identifies the missing names; medium
    adds the visible column inventory and explains why guessing a mapping or a
    SQL answer is unsupported. Budget limits are ceilings, without token padding.
    """
    schema = table_schema(row['schema'])
    missing = names_text(row['missing_tables'])
    available = names_text(schema.names)
    noun = 'table' if len(row['missing_tables']) == 1 else 'tables'
    definition = 'table definition' if len(row['missing_tables']) == 1 else 'table definitions'
    pronoun = 'its' if len(row['missing_tables']) == 1 else 'their'
    verb = 'is' if len(row['missing_tables']) == 1 else 'are'
    final_id, final = pick(row, budget, 'clarification', (
        f'Please share the schema for {missing}; the required {noun} {verb} not defined in the supplied context.',
        f'I need the missing {definition} for {missing} before I can write this query. Could you provide the schema?',
        f'The supplied schema does not define {missing}. Please include {pronoun} column names and types so I can answer.',
        f'Could you provide the {definition} for {missing}? I cannot ground the requested query in the current schema.',
        f'The definitions provided cover {available}, but {missing} {verb} missing. Please share the relevant schema.',
        f'To generate this query, I need the schema for {missing}. Please add the missing {definition}.',
        f'Please add the {definition} for {missing} to the context, including {pronoun} columns and types.',
        f'I cannot resolve the requested {noun} {missing} from these definitions. Could you supply the missing schema?',
    ))
    if budget == 'zero':
        return '', final, f'final-{final_id}'
    opening_id, opening = pick(row, budget, 'opening', (
        f'The question explicitly names {missing}, but the supplied schema defines {available}.',
        f'I checked the supplied table definitions against the request. They define {available}, not the requested {missing}.',
        f'The request requires {missing}. The visible table definitions are for {available}.',
        f'The schema includes {available}; it does not include the requested {noun} {missing}.',
    ))
    conclusion_id, conclusion = pick(row, budget, 'conclusion', (
        'I need the missing definitions before generating SQL grounded in this context.',
        'I should ask for the required schema rather than assume undeclared tables or columns.',
        'The appropriate next step is to request the missing table definitions.',
        'I cannot verify the requested query from these definitions, so clarification is needed.',
    ))
    parts = [opening]
    if budget == 'medium':
        parts.append('Visible definitions include ' + schema_inventory(schema) + '.')
        # These are limitations of this prompt, not claims about the actual DB.
        evidence_id, evidence = pick(row, budget, 'evidence', (
            f'None of the supplied definitions identifies the columns or types of {missing}. '
            'No mapping from the requested table names to the available tables is provided.',
            f'The absence of a definition for {missing} leaves its structure unverified. '
            'Other available tables do not establish a replacement or a valid join to it.',
            f'I cannot infer the structure of {missing} from the listed columns. '
            'Using a similarly named concept as a substitute would require information that is not supplied.',
        ))
        parts.extend((evidence,
                      'This is missing context, not evidence that the real database lacks the table or that the answer is empty.'))
    else:
        evidence_id = -1
    parts.append(conclusion)
    return ' '.join(parts), final, f'opening-{opening_id}/evidence-{evidence_id}/conclusion-{conclusion_id}/final-{final_id}'


def variant_messages(row):
    """Render budget request and matching assistant target, without system roles.

    Budget labels are ordinary BPE text, not added vocabulary tokens. Reasoning
    lives inside <think>; the final clarification follows </think>. zero has no
    thinking block. No <sql> block or sql_explanation is added to an abstention.
    """
    return format_messages(budget=row['budget'], schema=row['schema'], question=row['question'],
                           reasoning=row['reasoning'], answer=row['clarification'])


def measure_records(rows, tokenizer):
    """Measure content and full conversations using the exact model tokenizer.

    Reasoning caps exclude tags. Assistant/conversation counts each include one
    eventual EOS. We reject over-budget examples rather than truncate a thought
    or a clarification, preserving complete assistant supervision.
    """
    for start in range(0, len(rows), 128):
        batch = rows[start:start + 128]
        texts = [text for row in batch for text in
                 (row['reasoning'], row['messages'][-1]['content'], render_conversation(row['messages']))]
        encoded = tokenizer(texts, add_special_tokens=False, truncation=False, padding=False,
                            return_attention_mask=False, return_token_type_ids=False)['input_ids']
        for index, row in enumerate(batch):
            reasoning, assistant, conversation = encoded[index * 3:index * 3 + 3]
            counts = dict(reasoning_tokens=len(reasoning), assistant_tokens=len(assistant) + 1,
                          conversation_tokens=len(conversation) + 1)
            if counts['reasoning_tokens'] > CAPS[row['budget']] or counts['conversation_tokens'] > CONTEXT:
                raise ValueError('Complete explanation exceeds its budget or context: ' + row['variant_id'])
            row.update(counts)


def audit_variants(by_split, tokenizer):
    """Audit all variants, their visible evidence, token counts and shared split.

    Project one validated variant back to the base record format to reuse the
    original missing-table and leakage audit. No generated schema facts or
    targets are trusted solely because the generator emitted them.
    """
    anchors, summaries = {}, {}
    for split, rows in by_split.items():
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['pair_id']].append(row)
            if row['budget'] not in CAPS or row['variant_id'] != row['pair_id'] + '-' + row['budget']:
                raise ValueError('Invalid budget or variant ID')
            if row['answerable'] or '<sql>' in row['messages'][-1]['content'].casefold():
                raise ValueError('Abstention variants must not contain SQL answers')
            if row['messages'] != variant_messages(row):
                raise ValueError('Budget/message format differs from saved fields')
            expected = explanation_parts(row, row['budget'])
            if (row['reasoning'], row['clarification'], row['template_id']) != expected:
                raise ValueError('Explanation differs from visible schema evidence')
            if row['reasoning_source'] != RECIPE or row['reasoning_token_limit'] != CAPS[row['budget']]:
                raise ValueError('Explanation provenance or token limit differs')
        anchors[split] = []
        for group in grouped.values():
            if len(group) != 3 or {row['budget'] for row in group} != set(CAPS):
                raise ValueError('Each question needs exactly zero/low/medium variants')
            if any(any(row[key] != group[0][key] for key in ANCHOR_FIELDS) for row in group):
                raise ValueError('Variant changed its question, context, label or assignment')
            if len(next(row for row in group if row['budget'] == 'medium')['reasoning']) <= len(
                    next(row for row in group if row['budget'] == 'low')['reasoning']):
                raise ValueError('Medium explanation should contain more detail than low')
            anchor = dict(group[0])
            anchor['messages'] = [dict(role='user', content=f"Schema:\n{anchor['schema']}\n\nQuestion:\n{anchor['question']}"),
                                  dict(role='assistant', content=anchor['clarification'])]
            anchors[split].append(anchor)
        # Re-encode independently and compare saved counts; catches stale counts
        # after editing a target or counting structural tokens as reasoning.
        measured = [dict(row) for row in rows]
        measure_records(measured, tokenizer)
        if any(any(a[key] != b[key] for key in ('reasoning_tokens', 'assistant_tokens', 'conversation_tokens'))
               for a, b in zip(rows, measured)):
            raise ValueError('Saved token counts differ from tokenizer readback')
        summaries[split] = dict(rows=len(rows), source_questions=len(grouped), answerable=0, abstain=len(rows),
                                budgets=dict(Counter(row['budget'] for row in rows)),
                                negative_types=dict(Counter(row['negative_type'] for row in rows)),
                                lengths={budget: {field: describe([r[field] for r in rows if r['budget'] == budget])
                                                  for field in ('reasoning_tokens', 'assistant_tokens', 'conversation_tokens')}
                                         for budget in CAPS})
    base = audit_records(anchors)
    for split in summaries:
        summaries[split]['negative_types_by_question'] = base['splits'][split]['negative_types']
    return dict(splits=summaries, overlaps=base['overlaps'])


def build_reasoning_dataset(bundle, dataset_name='abstention-v1'):
    """Add zero/low/medium variants in place, retaining a historical backup.

    bundle contains tokenizer/ and dataset_name/. Combined train/val Parquets
    retain their existing paths. Per-budget Parquets contain the same rows, so a
    trainer must consume one layout, not both. The manifest is published last;
    a matching completed update is audited and reused without tripling again.
    """
    bundle = Path(bundle)
    if Path(dataset_name).name != dataset_name or dataset_name in ('', '.', '..'):
        raise ValueError('Expected a dataset directory name')
    output = bundle / dataset_name
    previous = json.loads((output / 'manifest.json').read_text())
    source_hash = digest(output / 'manifest.json')
    if previous['workspace'] != 'ansh251' or previous['tokenizer_sha256'] != TOKENIZER_SHA256:
        raise ValueError('Unexpected workspace or tokenizer')
    records = {}
    for name, meta in previous['files'].items():
        path = output / name
        if path.stat().st_size != meta['bytes'] or digest(path) != meta['sha256']:
            raise ValueError('Source abstention checksum differs')
    for split in ('train', 'val'):
        path = output / (split + '.parquet')
        records[split] = pq.read_table(path).to_pylist()
    tokenizer = load_tokenizer(bundle / 'tokenizer')
    if 'reasoning_source' in previous:
        if previous['reasoning_source'] != RECIPE:
            raise ValueError('Existing explanations use a different recipe')
        if audit_variants(records, tokenizer) != {key: previous[key] for key in ('splits', 'overlaps')}:
            raise ValueError('Existing output audit differs')
        return previous
    audit_records(records)
    variants, examples = {}, {}
    for split, rows in records.items():
        variants[split] = []
        for row in rows:
            for budget, limit in CAPS.items():
                reasoning, final, template_id = explanation_parts(row, budget)
                variant = {key: row[key] for key in ANCHOR_FIELDS}
                variant.update(variant_id=row['pair_id'] + '-' + budget, budget=budget,
                               reasoning=reasoning, clarification=final, template_id=template_id,
                               reasoning_token_limit=limit, reasoning_source=RECIPE)
                variant['messages'] = variant_messages(variant)
                variants[split].append(variant)
        measure_records(variants[split], tokenizer)
        selected = {next(row['pair_id'] for row in rows if row['negative_type'] == kind)
                    for kind in KINDS if any(row['negative_type'] == kind for row in rows)}
        examples[split] = [row for row in variants[split] if row['pair_id'] in selected]
    audited = audit_variants(variants, tokenizer)
    # Build and audit before touching active files. Archive the prior bytes so
    # the same public training paths can be updated without losing provenance.
    backup = output / 'history' / source_hash[:16]
    backup.mkdir(parents=True, exist_ok=True)
    for name in ('train.parquet', 'val.parquet', 'manifest.json', 'examples.json'):
        original = output / name
        target = backup / name
        if target.exists() and digest(target) != digest(original):
            raise ValueError('Historical backup differs')
        if not target.exists():
            shutil.copyfile(original, target)
    temporary = output / ('.reasoning-' + source_hash[:16])
    temporary.mkdir()
    files = {}
    for split, rows in variants.items():
        groups = {split + '.parquet': rows}
        groups.update({f'{split}/{budget}.parquet': [row for row in rows if row['budget'] == budget] for budget in CAPS})
        for name, group in groups.items():
            path = temporary / name
            path.parent.mkdir(exist_ok=True)
            pq.write_table(pa.Table.from_pylist(group), path, compression='zstd')
            files[name] = dict(rows=len(group), bytes=path.stat().st_size, sha256=digest(path))
    previews = {'examples.json': examples}
    previews.update({f'examples/{budget}/examples.json':
                     {split: [r for r in rows if r['budget'] == budget] for split, rows in examples.items()}
                     for budget in CAPS})
    for name, contents in previews.items():
        path = temporary / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(contents, indent=2))
        files[name] = dict(bytes=path.stat().st_size, sha256=digest(path),
                           examples=sum(len(rows) for rows in contents.values()))
    result = dict(workspace='ansh251', environment='main', volume='sqlgen-sft-data', bundle=bundle.name,
                  output=dataset_name, source_manifest_sha256=source_hash,
                  historical_backup=str(backup.relative_to(output)),
                  parent_split=previous['parent_split'], seed=SEED, tokenizer_sha256=TOKENIZER_SHA256,
                  system_prompt=False, message_roles=['user', 'assistant'], abstention_only=True,
                  format_revision=4, reasoning_source=RECIPE, reasoning_caps=CAPS,
                  budget_policy='Requested ceilings, not SQL trace-length bins; no minimum length or padding',
                  reasoning_policy='Deterministic synthetic explanations of visible table/column facts; no source SQL explanation or external model',
                  sampling_policy='Choose an anchor, then its budget; use combined OR per-budget files, never both',
                  training_submitted=False, **audited, files=files,
                  limitations=previous['limitations'] + [
                      'Template variation is not independently human-reviewed language diversity.',
                      'Budget labels require the same prompt/target convention in normal SQL SFT examples.'])
    (temporary / 'manifest.json').write_text(json.dumps(result, indent=2))
    for name in (*files, 'manifest.json'):
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        (temporary / name).replace(target)
    # Only empty staging directories remain after atomic per-file publication.
    shutil.rmtree(temporary)
    return result
