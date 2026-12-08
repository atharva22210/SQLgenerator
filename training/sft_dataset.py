"""Read finalized SFT shards and form batches for the existing Transformer."""
import json
from pathlib import Path

import pyarrow.parquet as pq

from pretraining_experiments.sft_data_analysis.analyze import CONTEXT, TOKENIZER_SHA256
from pretraining_experiments.sft_data_analysis.chat import digest
from pretraining_experiments.sft_data_analysis.tokenize import FORMAT, IGNORE, validate_encoded


def iter_examples(directory, bucket):
    """Yield unpacked example dictionaries from a published, checksum-bound bucket.

    directory is the final tokenized/ folder. bucket is a manifest key such as
    sql/train/low, abstention/val/medium, or chat/train. Reading chat/test must be
    an explicit evaluation choice; it is never silently mixed into training.
    """
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if not manifest['ready'] or manifest['format'] != FORMAT or manifest['labels_shifted']:
        raise ValueError('Expected finalized, unshifted SFT examples')
    if manifest['tokenizer_sha256'] != TOKENIZER_SHA256:
        raise ValueError('Unexpected SFT tokenizer identity')
    for relative in manifest['buckets'][bucket]['files']:
        path, meta = directory / relative, manifest['files'][relative]
        if path.stat().st_size != meta['bytes'] or digest(path) != meta['sha256']:
            raise ValueError('SFT shard checksum differs')
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            for row in batch.to_pylist():
                validate_encoded(row, manifest['eos_token_id'])
                yield row


def collate_examples(rows, pad_id):
    """Right-pad complete examples; return model kwargs with [batch, time] tensors.

    Padding targets are -100. No attention mask is needed for right padding with
    causal attention: real positions precede padding and cannot attend to it.
    Rows are not concatenated, preventing attention between unrelated examples.
    The model performs the next-token shift, so labels must remain unshifted.
    """
    import torch
    if not rows:
        raise ValueError('Cannot collate an empty SFT batch')
    length = max(len(row['input_ids']) for row in rows)
    if not 2 <= length <= CONTEXT:
        raise ValueError('SFT batch exceeds context or has no next-token target')
    ids = torch.full((len(rows), length), pad_id, dtype=torch.long)
    labels = torch.full_like(ids, IGNORE)
    for index, row in enumerate(rows):
        size = len(row['input_ids'])
        if size != len(row['labels']) or row['labels'][0] != IGNORE:
            raise ValueError('Expected aligned, unshifted labels')
        ids[index, :size] = torch.tensor(row['input_ids'], dtype=torch.long)
        labels[index, :size] = torch.tensor(row['labels'], dtype=torch.long)
    count = int((labels[:, 1:] != IGNORE).sum().item())
    if count == 0:
        raise ValueError('SFT batch has no supervised assistant tokens')
    return dict(input_ids=ids, labels=labels, valid_target_count=count)
