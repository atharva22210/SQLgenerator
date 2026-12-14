"""Extract a bounded, tokenizer-bound TRAIN-only pool from the source workspace."""
import hashlib
import json
from pathlib import Path
import zlib
import modal
from SFT.sql_finetuning.qwen_sft.train import image

app = modal.App('sqlgen-original-pretraining-replay-pool')
source = modal.Volume.from_name('sqlgen-data')


@app.function(image=image, volumes={'/source':source}, cpu=2, memory=4096, timeout=1800)
def sample():
    """Return compressed JSON containing ~1M original, training-only token IDs.

    Read bounded contiguous slices, not entire corpora or validation examples.
    A slice begins at the next document boundary where available; long documents
    may contribute a bounded continuation. No synthetic EOS or chat tags are
    inserted. The first token is masked because it has no preceding context.
    """
    import numpy as np
    import random
    from data.grouped_corpus import resolve_grouped_sql
    from pretraining_experiments.sft_data_analysis.analyze import TOKENIZER_SHA256
    directory = Path('/source/bpe_tokenization/pretrain_data')
    english = json.loads((directory/'metadata.json').read_text())
    sql_dir, sql = resolve_grouped_sql(directory)
    if any(meta['tokenizer_sha256'] != TOKENIZER_SHA256 for meta in (english,sql)):
        raise ValueError('Original pretraining tokenizer differs from the final model')
    paths = dict(english=directory/'english_train.bin', sql=sql_dir/'sql_train.bin')
    arrays = {}
    for kind,path in paths.items():
        metadata = english if kind=='english' else sql
        expected = metadata['token_counts'][kind+'_train']
        if path.stat().st_size != expected*4:
            raise ValueError('Original training file does not match its metadata')
        arrays[kind] = np.memmap(path, dtype='<u4', mode='r')
    rng = random.Random(4217)
    rows, seen, tokens = [], set(), 0
    while tokens < 1_000_000:
        kind = 'sql' if rng.random()<.4 else 'english'
        ids = arrays[kind]
        start = rng.randrange(max(1,len(ids)-4096))
        window = ids[start:start+4096]
        ends = np.flatnonzero(window==0)
        if len(ends):
            start += int(ends[0])+1
        if start >= len(ids)-2 or (kind,start) in seen:
            continue
        seen.add((kind,start))
        values = ids[start:start+1024].astype(np.int64).tolist()
        if 0 in values:
            values = values[:values.index(0)+1]
        if len(values)<2:
            continue
        row = dict(example_id=f'pretrain:{kind}:{start}', source_id=f'{kind}:{start}',
                   kind='pretrain', budget='raw', split='train', input_ids=values,
                   labels=[-100]+values[1:], sequence_length=len(values),
                   supervised_tokens=len(values)-1)
        rows.append(row)
        tokens += len(values)
    provenance = dict(tokenizer_sha256=TOKENIZER_SHA256, split='train',
        source_paths={k:str(p) for k,p in paths.items()}, input_tokens=tokens,
        example_sql_probability=.4, seed=4217, slice_policy='bounded_contiguous_no_inserted_tokens',
        english_metadata_sha256=hashlib.sha256((directory/'metadata.json').read_bytes()).hexdigest())
    return zlib.compress(json.dumps(dict(rows=rows, provenance=provenance)).encode(), level=6)


@app.local_entrypoint()
def extract(output: str):
    """Write a local transfer artifact; upload separately using the destination profile."""
    packed = sample.remote()
    Path(output).write_bytes(packed)
    report = json.loads(zlib.decompress(packed))
    print(json.dumps(dict(compressed_bytes=len(packed), rows=len(report['rows']), **report['provenance'])))
