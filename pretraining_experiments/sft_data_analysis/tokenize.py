"""Create model-ready SFT IDs and assistant-only labels from the agreed messages.

This replaces the provisional analysis IDs as training input. It preserves raw
datasets, their split assignments and all supplied reasoning. Output examples
are unpacked; padding/packing belongs to the trainer, not this preprocessing.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.parquet as pq

from .analyze import CONTEXT, TOKENIZER_SHA256, load_tokenizer
from .chat import digest
from .messages import chat_messages, sql_messages
from .split import stable_hash

IGNORE = -100
FORMAT = 'sqlgen-sft-role-content-budget-assistant-eos'
SHARD_ROWS = 8192
ENCODE_BATCH = 128
SCHEMA = pa.schema([
    ('example_id', pa.string()), ('source_id', pa.string()), ('source_group', pa.string()),
    ('split', pa.string()), ('kind', pa.string()), ('budget', pa.string()),
    ('input_ids', pa.list_(pa.int32())), ('labels', pa.list_(pa.int32())),
    ('assistant_spans', pa.list_(pa.struct([('start', pa.int32()), ('stop', pa.int32())]))),
    ('sequence_length', pa.int32()), ('supervised_tokens', pa.int32()), ('text_sha256', pa.string()),
])


class ExcludeExample(ValueError):
    """An explicit, auditable whole-example exclusion, never a truncation."""


def validate_messages(messages):
    """Require complete alternating user/assistant turns and nonempty bodies."""
    roles = [m['role'] for m in messages]
    if not roles or len(roles) % 2 or roles != ['user', 'assistant'] * (len(roles) // 2):
        raise ExcludeExample('invalid_role_order')
    if any(not isinstance(m['content'], str) or not m['content'].strip() for m in messages):
        raise ExcludeExample('empty_message')


def rendered_text(messages, eos):
    """Text contract recovered by decoding IDs: EOS follows each assistant turn."""
    return '\n\n'.join(m['role'].capitalize() + ':\n' + m['content'] +
                       (eos if m['role'] == 'assistant' else '') for m in messages)


def encode_conversations(tokenizer, conversations):
    """Return IDs, unshifted labels and assistant spans for a batch of messages.

    Encode headers separately from content so a BPE token cannot straddle a
    masked header and a supervised answer. Inference must use prompt_ids below,
    preserving these same boundaries. Every output decodes to rendered_text.
    Labels align with input_ids: the existing Transformer shifts targets once
    inside forward. Header/user labels are -100; assistant content and EOS are
    supervised, including thinking tags, thoughts and final answers.
    """
    for messages in conversations:
        validate_messages(messages)
    texts = [message['content'] for messages in conversations for message in messages]
    encoded = tokenizer(texts, add_special_tokens=False, truncation=False, padding=False,
                        return_attention_mask=False, return_token_type_ids=False)['input_ids']
    headers = {}
    def header(role, first):
        key = role, first
        if key not in headers:
            text = ('' if first else '\n\n') + role.capitalize() + ':\n'
            headers[key] = tokenizer.encode(text, add_special_tokens=False)
        return headers[key]
    result, cursor = [], 0
    for messages in conversations:
        ids, labels, spans = [], [], []
        for index, message in enumerate(messages):
            prefix, content = header(message['role'], index == 0), encoded[cursor]
            cursor += 1
            ids.extend(prefix)
            labels.extend([IGNORE] * len(prefix))
            start = len(ids)
            ids.extend(content)
            if message['role'] == 'assistant':
                labels.extend(content)
                ids.append(tokenizer.eos_token_id)
                labels.append(tokenizer.eos_token_id)
                spans.append(dict(start=start, stop=len(ids)))
            else:
                labels.extend([IGNORE] * len(content))
        result.append(dict(input_ids=ids, labels=labels, assistant_spans=spans,
                           sequence_length=len(ids), supervised_tokens=sum(s['stop'] - s['start'] for s in spans),
                           text_sha256=hashlib.sha256(rendered_text(messages, tokenizer.eos_token).encode()).hexdigest()))
    # Check every example, not only a decoded sample. cleanup would hide spaces
    # that matter to literal SQL strings, indentation or a teammate's inspection.
    decoded = tokenizer.batch_decode([r['input_ids'] for r in result], skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)
    for text, messages in zip(decoded, conversations):
        if text != rendered_text(messages, tokenizer.eos_token):
            raise ValueError('Token decode differs from the exact formatted conversation')
    return result


def prompt_ids(tokenizer, messages):
    """Encode inference context with the same segment boundaries as training.

    messages ends in a user turn. Earlier complete assistant turns retain EOS.
    The final Assistant header is provided as masked prompt context, ready for
    generation of <budget> and the response. No assistant answer is supplied.
    """
    if not messages or messages[-1]['role'] != 'user':
        raise ValueError('Inference context must end with a user turn')
    validate_messages(messages + [dict(role='assistant', content='placeholder')])
    ids = []
    for index, message in enumerate(messages):
        prefix = ('' if index == 0 else '\n\n') + message['role'].capitalize() + ':\n'
        ids.extend(tokenizer.encode(prefix, add_special_tokens=False))
        ids.extend(tokenizer.encode(message['content'], add_special_tokens=False))
        if message['role'] == 'assistant':
            ids.append(tokenizer.eos_token_id)
    ids.extend(tokenizer.encode('\n\nAssistant:\n', add_special_tokens=False))
    return ids


def validate_encoded(row, eos_id):
    """Independently check saved masks, span boundaries, EOS and model alignment."""
    ids, labels = row['input_ids'], row['labels']
    if len(ids) != len(labels) or len(ids) != row['sequence_length'] or not 2 <= len(ids) <= CONTEXT:
        raise ValueError('Invalid saved sequence lengths')
    covered, previous = 0, 0
    for span in row['assistant_spans']:
        start, stop = span['start'], span['stop']
        if not previous < start < stop <= len(ids):
            raise ValueError('Invalid assistant span')
        if any(value != IGNORE for value in labels[previous:start]):
            raise ValueError('User or role-header tokens are supervised')
        if labels[start:stop] != ids[start:stop] or ids[stop - 1] != eos_id:
            raise ValueError('Assistant body or EOS labels differ from token IDs')
        covered += stop - start
        previous = stop
    if not covered or covered != row['supervised_tokens'] or any(value != IGNORE for value in labels[previous:]):
        raise ValueError('Incorrect supervised token count')
    if ids[-1] != eos_id or labels[0] != IGNORE:
        raise ValueError('Missing final EOS or incorrect unshifted labels')


def source_messages(row, kind):
    """Choose the agreed formatter, preserving actual SQL/abstention targets."""
    if kind == 'sql':
        return sql_messages(row)
    if kind == 'abstention':
        from pretraining_experiments.sft_abstention.reasoning import variant_messages
        if row['messages'] != variant_messages(row) or row['answerable']:
            raise ValueError('Unexpected abstention message or label')
        return row['messages']
    if any(m['role'] == 'system' for m in row['messages']):
        # User decision: exclude these conversations, not their needed context.
        raise ExcludeExample('system_message')
    return chat_messages(row['messages'])


def source_identity(row, kind, split, budget):
    """Retain source identities for split audits and later example lookup."""
    source = str(row['source_id']) if kind != 'chat' else f"{row['source_split']}:{row['source_row']}"
    group = row.get('schema_group') or row.get('source_schema_group') or row.get('group_id')
    return dict(example_id=f'{kind}:{split}:{budget}:{source}', source_id=source,
                source_group=group, kind=kind, split=split, budget=budget)


def source_specs(bundle):
    """Resolve exactly one view of each bucket; never double-count abstention rows."""
    normal_path, abstention_path = bundle / 'splits-domain-v2/manifest.json', bundle / 'abstention-v1/manifest.json'
    normal, abstention = json.loads(normal_path.read_text()), json.loads(abstention_path.read_text())
    if any(m['tokenizer_sha256'] != TOKENIZER_SHA256 or m['workspace'] != 'ansh251' for m in (normal, abstention)):
        raise ValueError('Unexpected source workspace or tokenizer')
    specs = []
    for split in ('train', 'val'):
        for budget in ('zero', 'low', 'medium', 'high'):
            key = f'sql_optional_zero/{split}.parquet' if budget == 'zero' else f'sql/{split}/{budget}.parquet'
            meta = normal['files'][key]
            specs.append(dict(kind='sql', split=split, budget=budget, path=meta['path'], meta=meta))
        for budget in ('zero', 'low', 'medium'):
            key = f'{split}/{budget}.parquet'
            specs.append(dict(kind='abstention', split=split, budget=budget,
                              path='abstention-v1/' + key, meta=abstention['files'][key]))
    for split in ('val', 'test', 'train'):
        meta = normal['files'][f'smoltalk/{split}.parquet']
        specs.append(dict(kind='chat', split=split, budget='zero', path=meta['path'], meta=meta))
    parents = {str(path.relative_to(bundle)): digest(path) for path in (normal_path, abstention_path)}
    return specs, parents


def build_tokenized_dataset(bundle, checkpoint=lambda: None):
    """Stream all finalized source buckets into resumable tokenized/ shards.

    checkpoint commits the mounted Volume after each closed shard. Raw sources
    are checksum-verified and never edited. A final manifest is published only
    after all 17 buckets complete; progress.json alone is not training readiness.
    Restarting reuses verified shards with identical source/template identities.
    """
    bundle = Path(bundle)
    tokenizer = load_tokenizer(bundle / 'tokenizer')
    specs, parents = source_specs(bundle)
    identity = dict(format=FORMAT, tokenizer_sha256=TOKENIZER_SHA256, sources=parents,
                    code_sha256=stable_hash([digest(Path(__file__)), digest(Path(__file__).with_name('messages.py'))]),
                    context=CONTEXT, shard_source_rows=SHARD_ROWS, chat_system_policy='exclude_whole_conversation')
    output = bundle / 'tokenized'
    output.mkdir(exist_ok=True)
    progress_path = output / 'progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else dict(identity=identity, shards={}, buckets={})
    if progress['identity'] != identity:
        raise ValueError('Existing tokenized build has different source or format identities')
    def save_progress():
        temporary = output / '.progress.json.tmp'
        temporary.write_text(json.dumps(progress, indent=2))
        temporary.replace(progress_path)
        checkpoint()
    save_progress()
    started = time.monotonic()
    for spec in specs:
        kind, split, budget = (spec[k] for k in ('kind', 'split', 'budget'))
        bucket = f'{kind}/{split}' if kind == 'chat' else f'{kind}/{split}/{budget}'
        source = bundle / spec['path']
        if source.stat().st_size != spec['meta']['bytes'] or digest(source) != spec['meta']['sha256']:
            raise ValueError('Source checksum differs: ' + spec['path'])
        if pq.ParquetFile(source).metadata.num_rows != spec['meta']['rows']:
            raise ValueError('Source row count differs')
        for index, batch in enumerate(pq.ParquetFile(source).iter_batches(batch_size=SHARD_ROWS)):
            relative = f'{bucket}/part-{index:05d}.parquet'
            if relative in progress['shards']:
                saved = progress['shards'][relative]
                for key in ('file', 'audit_file'):
                    meta = saved[key]
                    if (output / meta['path']).stat().st_size != meta['bytes'] or digest(output / meta['path']) != meta['sha256']:
                        raise ValueError('Completed shard differs: ' + relative)
                continue
            rows, encoded_rows, excluded, previews = batch.to_pylist(), [], [], []
            for start in range(0, len(rows), ENCODE_BATCH):
                pending, conversations = [], []
                for row in rows[start:start + ENCODE_BATCH]:
                    meta = source_identity(row, kind, split, budget)
                    try:
                        messages = source_messages(row, kind)
                        validate_messages(messages)
                        if any(token in m['content'] for m in messages for token in (tokenizer.eos_token, tokenizer.pad_token)):
                            raise ExcludeExample('reserved_token_in_content')
                    except ExcludeExample as error:
                        excluded.append(dict(example_id=meta['example_id'], reason=str(error)))
                        continue
                    pending.append(meta)
                    conversations.append(messages)
                if not conversations:
                    continue
                for meta, messages, encoded in zip(pending, conversations, encode_conversations(tokenizer, conversations)):
                    if encoded['sequence_length'] > CONTEXT:
                        excluded.append(dict(example_id=meta['example_id'], reason='over_context'))
                        continue
                    record = dict(**meta, **encoded)
                    validate_encoded(record, tokenizer.eos_token_id)
                    encoded_rows.append(record)
                    if index == 0 and len(previews) < 3:
                        previews.append(dict(messages=messages, **record,
                                             decoded_text=rendered_text(messages, tokenizer.eos_token)))
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix('.tmp.parquet')
            pq.write_table(pa.Table.from_pylist(encoded_rows, schema=SCHEMA), temporary, compression='zstd')
            # Read the actual saved lists back, including negative mask labels.
            if pq.read_table(temporary).to_pylist() != encoded_rows:
                raise ValueError('Parquet IDs/labels differ from encoded examples')
            temporary.replace(target)
            audit_path = target.with_suffix('.audit.json')
            audit_path.write_text(json.dumps(dict(excluded=excluded, examples=previews), indent=2))
            progress['shards'][relative] = dict(
                bucket=bucket, source_rows=len(rows), rows=len(encoded_rows),
                excluded=dict(Counter(r['reason'] for r in excluded)),
                input_tokens=sum(r['sequence_length'] for r in encoded_rows),
                supervised_tokens=sum(r['supervised_tokens'] for r in encoded_rows),
                max_length=max((r['sequence_length'] for r in encoded_rows), default=0),
                file=dict(path=relative, rows=len(encoded_rows), bytes=target.stat().st_size, sha256=digest(target)),
                audit_file=dict(path=str(audit_path.relative_to(output)), bytes=audit_path.stat().st_size, sha256=digest(audit_path)))
            save_progress()
            print(json.dumps(dict(bucket=bucket, shard=index, source_rows=len(rows), rows=len(encoded_rows),
                                  excluded=progress['shards'][relative]['excluded'],
                                  elapsed_seconds=round(time.monotonic() - started))), flush=True)
        shards = [value for value in progress['shards'].values() if value['bucket'] == bucket]
        exclusions = Counter()
        for shard in shards:
            exclusions.update(shard['excluded'])
        summary = dict(source=spec['path'], source_sha256=spec['meta']['sha256'], source_rows=spec['meta']['rows'],
                       rows=sum(s['rows'] for s in shards), excluded=dict(exclusions),
                       input_tokens=sum(s['input_tokens'] for s in shards),
                       supervised_tokens=sum(s['supervised_tokens'] for s in shards),
                       max_length=max((s['max_length'] for s in shards), default=0),
                       files=[s['file']['path'] for s in shards])
        if sum(s['source_rows'] for s in shards) != spec['meta']['rows'] or summary['rows'] + sum(exclusions.values()) != summary['source_rows']:
            raise ValueError('Bucket source coverage differs')
        if not summary['rows']:
            raise ValueError('Tokenized bucket is empty: ' + bucket)
        progress['buckets'][bucket] = summary
        save_progress()
    report = dict(**identity, workspace='ansh251', environment='main', volume='sqlgen-sft-data',
                  bundle=bundle.name, path='tokenized', ready=True, training_submitted=False,
                  eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                  vocab_size=len(tokenizer), ignore_index=IGNORE, labels_shifted=False,
                  label_policy='Assistant body and each assistant EOS supervised; user content and role headers -100',
                  serialization='Separate BPE segments for role headers and content; one EOS per assistant turn',
                  packing='Unpacked examples; right-pad or use explicit document boundaries; never flatten blindly',
                  decoding_verified_for_every_example=True, parquet_lists_readback_verified=True,
                  source_splits_preserved=True, buckets=progress['buckets'],
                  files={s['file']['path']: s['file'] for s in progress['shards'].values()},
                  limitations=['Whole conversations over context or with invalid/reserved content are excluded and audited.',
                               'Source system-message chat conversations are excluded at the user request.',
                               'Abstention requested ceilings differ from normal SQL trace-length bins.'])
    temporary = output / '.manifest.json.tmp'
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(output / 'manifest.json')
    checkpoint()
    return report
