"""Pinned chat-source download and bounded-memory length accounting, without training."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

from .analyze import CONTEXT, describe, load_tokenizer

CHAT_REPO = 'HuggingFaceTB/smol-smoltalk'
CHAT_REVISION = 'f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc'
CHAT_COUNTS = {'train': 460341, 'test': 24229}


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def render_conversation(messages):
    """Use explicit text role headers for a provisional length audit.

    This is not a finalized chat template or assistant loss mask. Preserve all
    supplied turn contents and role order, including multi-turn conversations.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError('Expected a nonempty messages list')
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get('role'), str) or not isinstance(message.get('content'), str):
            raise ValueError('Each message needs a string role and content')
    return '\n\n'.join(f"{m['role'].capitalize()}:\n{m['content']}" for m in messages)


def download_chat(bundle):
    """Download immutable HF files once, recording actual hashes and row counts."""
    directory = bundle / 'sources/smol-smoltalk'
    directory.mkdir(parents=True, exist_ok=True)
    paths = [f'data/train-{i:05d}-of-00004.parquet' for i in range(4)] + ['data/test-00000-of-00001.parquet']

    def fetch(relative):
        target = directory / Path(relative).name
        url = f'https://huggingface.co/datasets/{CHAT_REPO}/resolve/{CHAT_REVISION}/{relative}'
        if not target.exists():
            temporary = target.with_suffix('.part')
            with urllib.request.urlopen(url, timeout=90) as source, temporary.open('wb') as output:
                while chunk := source.read(4 * 1024 * 1024):
                    output.write(chunk)
            temporary.replace(target)
        record = dict(path=str(target.relative_to(bundle)), url=url,
                      split='train' if target.name.startswith('train') else 'test',
                      bytes=target.stat().st_size, sha256=digest(target),
                      rows=pq.ParquetFile(target).metadata.num_rows)
        print(json.dumps({'downloaded': record}), flush=True)
        return record

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, paths))
    for split, expected in CHAT_COUNTS.items():
        if sum(r['rows'] for r in records if r['split'] == split) != expected:
            raise ValueError(f'Pinned chat row count differs for {split}')
    report = dict(dataset=CHAT_REPO, revision=CHAT_REVISION, files=records)
    (bundle / 'chat-source-manifest.json').write_text(json.dumps(report, indent=2))
    return report


def analyze_chat(bundle, manifest):
    """Tokenize every chat conversation and save lengths, never truncate turns.

    Raw messages remain in source Parquet. Full IDs are transient for this audit
    because the final SFT template/masking is not chosen yet. Assistant content
    lengths exclude role headers; conversation lengths include the provisional
    headers and one final EOS. The official test split remains separate.
    """
    tokenizer = load_tokenizer(bundle / 'tokenizer')
    output = bundle / 'analysis/chat'
    output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for split, expected in CHAT_COUNTS.items():
        conversation_lengths, assistant_lengths = [], []
        sources, source_counts = {}, {}
        writer = None
        counter = 0
        next_progress = 16384
        try:
            for entry in manifest['files']:
                if entry['split'] != split:
                    continue
                for batch in pq.ParquetFile(bundle / entry['path']).iter_batches(batch_size=64):
                    rows = batch.to_pylist()
                    texts = [render_conversation(r['messages']) for r in rows]
                    # Index individual assistant texts separately from the full
                    # conversation to report supervision volume without guessing
                    # how a future trainer will mask template boundary tokens.
                    assistants = [[m['content'] for m in r['messages'] if m['role'] == 'assistant'] for r in rows]
                    texts += [text for group in assistants for text in group]
                    encoded = tokenizer(texts, add_special_tokens=False, padding=False, truncation=False,
                                        return_attention_mask=False, return_token_type_ids=False,
                                        verbose=False)['input_ids']
                    cursor = len(rows)
                    records = []
                    for i, row in enumerate(rows):
                        length = len(encoded[i]) + 1
                        group = encoded[cursor:cursor+len(assistants[i])]
                        cursor += len(assistants[i])
                        assistant = sum(map(len, group))
                        conversation_lengths.append(length)
                        assistant_lengths.append(assistant)
                        source = row['source']
                        sources.setdefault(source, []).append(length)
                        source_counts[source] = source_counts.get(source, 0) + 1
                        records.append(dict(row=counter, source=source, conversation_tokens=length,
                                            assistant_content_tokens=assistant, messages=len(row['messages']),
                                            fits_4096=length <= CONTEXT))
                        counter += 1
                    table = pa.Table.from_pylist(records)
                    if writer is None:
                        writer = pq.ParquetWriter(output / f'{split}-lengths.parquet', table.schema, compression='zstd')
                    writer.write_table(table)
                    # Shard sizes need not divide the batch size. Threshold
                    # crossings still log progress after a partial last batch.
                    if counter >= next_progress:
                        print(json.dumps({'chat_split': split, 'tokenized_rows': counter}), flush=True)
                        next_progress = (counter // 16384 + 1) * 16384
        finally:
            if writer is not None:
                writer.close()
        if counter != expected:
            raise ValueError('Chat analysis omitted or repeated rows')
        reports[split] = dict(rows=counter, conversation=describe(conversation_lengths),
                             assistant_content=describe(assistant_lengths),
                             fits_4096=sum(n <= CONTEXT for n in conversation_lengths),
                             over_4096=sum(n > CONTEXT for n in conversation_lengths),
                             source_counts=source_counts,
                             by_source={k: describe(v) for k, v in sources.items()})
    result = dict(dataset=CHAT_REPO, revision=CHAT_REVISION, splits=reports,
                  template='Provisional Role:\ncontent headers separated by two newlines; one final EOS',
                  limitation='Length audit only; no final chat template, assistant masks, splits or training. Raw data preserved.')
    (output / 'chat-statistics.json').write_text(json.dumps(result, indent=2))
    return result
