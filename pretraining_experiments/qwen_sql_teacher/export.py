"""Manifest-bound inference prompts and independent final SFT export checks."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import pyarrow.parquet as pq

from pretraining_experiments.sft_data_analysis.analyze import CONTEXT, TOKENIZER_SHA256
from pretraining_experiments.sft_data_analysis.tokenize import FORMAT, prompt_ids, validate_encoded
from .core import parse_response, student_user
from .pipeline import atomic_json, verify


def inference_messages(directory, *, budget, schema, question):
    """Build a user-only prompt using THIS export's finalized token ceilings.

    directory is the new tokenized/ root. Do not use the legacy dataset's global
    400/450/1024 defaults with new budget bins. Pass these messages to the shared
    prompt_ids encoder, preserving the exact training/inference token boundary.
    Teacher-only system instructions are never inserted into student prompts.
    """
    manifest = json.loads((Path(directory)/'manifest.json').read_text())
    return _inference_messages(manifest,budget=budget,schema=schema,question=question)


def _inference_messages(manifest, *, budget, schema, question):
    """Use an already-read manifest when validating many saved examples."""
    if not manifest['ready'] or manifest['format'] != FORMAT or manifest['tokenizer_sha256'] != TOKENIZER_SHA256:
        raise ValueError('Expected a ready export from the exact student tokenizer')
    if budget not in manifest['thresholds']:
        raise ValueError('Unknown finalized budget')
    return [dict(role='user',content=student_user(dict(schema=schema,question=question),budget,manifest['thresholds']))]


def verify_export(output, tokenizer):
    """Check EVERY saved row against source text, thresholds, masks and splits.

    This validates the dataset format, not the semantic correctness of teacher
    SQL. Each example must appear once, inherit its frozen split/family, preserve
    the full teacher body, end in supervised EOS, and use the NEW budget prompt.
    Save min/median/max human-readable examples in each of the six buckets.
    """
    output = Path(output)
    directory = output/'tokenized'
    manifest = json.loads((directory/'manifest.json').read_text())
    analysis_path = output/'analysis/manifest.json'
    stats = json.loads(analysis_path.read_text())
    from pretraining_experiments.sft_data_analysis.chat import digest
    if (not manifest['ready'] or manifest['labels_shifted'] or manifest['format'] != FORMAT or
            manifest['tokenizer_sha256'] != TOKENIZER_SHA256 or
            manifest['source_analysis_sha256'] != digest(analysis_path)):
        raise ValueError('Final manifest provenance/format differs')
    low,medium,high = (manifest['thresholds'][k] for k in ('low','medium','high'))
    if not 0 < low < medium < high <= CONTEXT:
        raise ValueError('Invalid finalized threshold ordering')
    expected = {}
    for name,meta in stats['files'].items():
        path = output/'analysis'/name;verify(path,meta)
        columns = ['source_id','schema_group','split','schema','question','assistant_body','reasoning_tokens']
        for row in pq.read_table(path,columns=columns).to_pylist():
            if row['source_id'] in expected:
                raise ValueError('Duplicate retained source ID')
            expected[row['source_id']] = row
    seen,counts,examples = set(),Counter(),defaultdict(list)
    families,domains = defaultdict(set),defaultdict(set)
    # Domain metadata is retained in the analysis; this second small read avoids
    # depending on the original source-group labels when checking new bins.
    for name in stats['files']:
        for row in pq.read_table(output/'analysis'/name,columns=['source_id','domain']).to_pylist():
            domains[expected[row['source_id']]['split']].add(row['domain'])
    declared = []
    for bucket,meta in manifest['buckets'].items():
        for name in meta['files']:
            declared.append(name)
            path = directory/name;verify(path,manifest['files'][name])
            actual_rows = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    actual_rows += 1
                    validate_encoded(row,tokenizer.eos_token_id)
                    key = row['source_id'];source = expected[key]
                    if key in seen or row['split'] != source['split'] or row['source_group'] != source['schema_group']:
                        raise ValueError('Source split/family changed or example duplicated')
                    seen.add(key);families[row['split']].add(row['source_group'])
                    n = source['reasoning_tokens']
                    budget = 'low' if n <= low else 'medium' if n <= medium else 'high'
                    if not 1 <= n <= high or row['budget'] != budget or bucket != 'sql/'+row['split']+'/'+budget:
                        raise ValueError('Saved row assigned to wrong finalized bin')
                    reasoning,_,_ = parse_response(source['assistant_body'])
                    if len(tokenizer.encode(reasoning,add_special_tokens=False)) != n:
                        raise ValueError('Saved reasoning token count differs')
                    messages = _inference_messages(manifest,budget=budget,schema=source['schema'],question=source['question'])
                    span = row['assistant_spans']
                    if len(span) != 1:
                        raise ValueError('Expected exactly one assistant turn')
                    start,stop = span[0]['start'],span[0]['stop']
                    if prompt_ids(tokenizer,messages) != row['input_ids'][:start]:
                        raise ValueError('New inference prompt differs from masked training prefix')
                    body = tokenizer.decode(row['input_ids'][start:stop-1],skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False)
                    if body != '<budget>'+budget+'</budget>\n'+source['assistant_body']:
                        raise ValueError('Teacher response was rewritten during export')
                    counts[bucket] += 1
                    examples[bucket].append(dict(source_id=key,reasoning_tokens=n,
                        messages=messages+[dict(role='assistant',content=body)]))
            if actual_rows != manifest['files'][name]['rows']:
                raise ValueError('Shard row count differs')
    if len(declared) != len(set(declared)) or set(declared) != set(manifest['files']):
        raise ValueError('Manifest has duplicate or unreferenced shards')
    if families['train'] & families['val'] or domains['train'] & domains['val']:
        raise ValueError('Train/validation family or domain overlap')
    if any(counts[b] != m['rows'] for b,m in manifest['buckets'].items()):
        raise ValueError('Bucket row counts differ')
    required = {'sql/'+s+'/'+b for s in ('train','val') for b in ('low','medium','high')}
    if set(counts) != required:
        raise ValueError('Expected all six finalized bins')
    missing = set(expected)-seen
    if len(missing) != sum(manifest['excluded'].values()):
        raise ValueError('Unexplained loss of retained source examples')
    # Each published omission must independently fail an approved length rule.
    for key in missing:
        row = expected[key];n = row['reasoning_tokens']
        if n <= high:
            budget = 'low' if n <= low else 'medium' if n <= medium else 'high'
            messages = _inference_messages(manifest,budget=budget,schema=row['schema'],question=row['question'])
            size = len(prompt_ids(tokenizer,messages))+len(tokenizer.encode('<budget>'+budget+'</budget>\n'+row['assistant_body'],add_special_tokens=False))+1
            if size <= CONTEXT:
                raise ValueError('A usable example was omitted')
    for bucket,records in examples.items():
        records.sort(key=lambda row:row['reasoning_tokens'])
        chosen = [records[i] for i in sorted({0,len(records)//2,len(records)-1})]
        atomic_json(directory/'examples'/bucket/'examples.json',chosen)
    report = dict(passed=True,verified_rows=len(seen),source_rows=len(expected),
        bins=dict(counts),thresholds=manifest['thresholds'],excluded=manifest['excluded'],
        checked_every_row=True,exact_teacher_body_preserved=True,new_prompt_prefix_verified=True,
        assistant_only_masks_verified=True,student_system_messages=0,
        family_overlap=0,domain_overlap=0,tokenizer_sha256=TOKENIZER_SHA256)
    atomic_json(directory/'verification.json',report)
    return report
