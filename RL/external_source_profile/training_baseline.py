"""Replay the historical SFT-1 sampler without a model or optimizer."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp
from tokenizers import Tokenizer

from RL.data_preparation.final_export import describe
from RL.gretel_rl_final.selection import operation_flags
from RL.verifier.policy import extract_sql


def checksum(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_bucket(release, manifest, bucket, fields):
    """Read checksum-bound shards listed under this manifest bucket."""
    for name in manifest['buckets'][bucket]['files']:
        source = release/name
        if checksum(source) != manifest['files'][name]['sha256']:
            raise ValueError(f'Checksum mismatch for {source}')
        for batch in pq.ParquetFile(source).iter_batches(columns=fields, batch_size=1024):
            yield from batch.to_pylist()


def measures(schema, sql, tokenizer, prompt_tokens, schema_tokens=None):
    """Measure schema width and clause presence once per prompt population member."""
    trees = sqlglot.parse(schema, read='mysql')
    tables = [node for node in trees if isinstance(node, exp.Create) and node.kind == 'TABLE']
    columns = sum(sum(isinstance(field, exp.ColumnDef) for field in node.this.expressions)
                  for node in tables)
    try:
        flags = operation_flags(sql) if sql else None
    except sqlglot.errors.SqlglotError:
        flags = None
    return dict(tables=len(tables), columns=columns, prompt_tokens=prompt_tokens,
                schema_tokens=schema_tokens if schema_tokens is not None else len(tokenizer.encode(schema).ids),
                operation_flags=flags)


def summarize(rows):
    """Operation percentages use parsable SQL as their denominator."""
    counted = [row['operation_flags'] for row in rows if row['operation_flags'] is not None]
    operations = {key: sum(flags[key] for flags in counted) for key in counted[0]} if counted else {}
    return dict(rows=len(rows), parsed_sql=len(counted),
                sizes={key: describe([row[key] for row in rows])
                       for key in ('tables', 'columns', 'schema_tokens', 'prompt_tokens')},
                operations=operations)


def replay(checkpoint, bundle):
    """Verify the actual draw order against all archived optimizer steps.

    Comparing only the eligible pool would omit repeated presentations and
    ignore the historical allocation of input tokens across budgets.
    """
    from training.token_share_data import build_sampler

    run = checkpoint.parent
    config = json.loads((run/'config.json').read_text())
    expected = json.loads((run/'full-verification.json').read_text())
    history = [json.loads(line) for line in (run/'history.jsonl').read_text().splitlines()]
    release = bundle/'qwen_teacher/qwen-coder7b-full-c200-plus-zero-v2/tokenized'
    other = bundle/'tokenized'
    for path, key in [(release, 'sql_manifest'), (other, 'other_manifest')]:
        if checksum(path/'manifest.json') != config[key]:
            raise ValueError(f'Original training manifest changed: {path}')
    sql_manifest = json.loads((release/'manifest.json').read_text())
    other_manifest = json.loads((other/'manifest.json').read_text())
    columns = ['example_id', 'source_id', 'sequence_length', 'supervised_tokens', 'budget']
    direct = {r['source_id']:r for r in read_bucket(release, sql_manifest, 'sql/train/zero', columns)}
    traces = [r for budget in ('low', 'medium', 'high')
              for r in read_bucket(release, sql_manifest, 'sql/train/'+budget, columns)]
    abstention = {('abstention', budget):
                  {r['source_id']:r for r in read_bucket(other, other_manifest, 'abstention/train/'+budget, columns)}
                  for budget in ('zero', 'low', 'medium')}
    sampler, evidence = build_sampler(config['token_mixture'], release, traces, direct, abstention)
    if evidence != config['token_mixture_evidence']:
        raise ValueError('Historical sampler or pool differs from SFT-1')
    draws = Counter()
    for step in history:
        target = step['non_padding_tokens']
        while sum(sampler.tokens.values()) < target:
            row = sampler.next()
            if row['mixture_bucket'].startswith('sql/'):
                draws[row['mixture_bucket'], row['example_id']] += 1
        if sum(sampler.tokens.values()) != target:
            raise ValueError('SFT-1 replay crossed an archived update boundary')
        for name in sampler.names:
            prefix = 'mixture/'+name.replace('/', '_')
            for values, suffix in [(sampler.tokens, 'input_tokens'),
                                   (sampler.examples, 'examples'),
                                   (sampler.supervised, 'supervised_tokens')]:
                if values[name] != step[prefix+'/'+suffix]:
                    raise ValueError(f'Replay differs at {step["optimizer_update"]}: {name}/{suffix}')
    if expected['tokens'] != 8_000_025 or sum(sampler.tokens.values()) != expected['tokens']:
        raise ValueError('Archived final training token count differs')

    tokenizer = Tokenizer.from_file(str(bundle/'tokenizer/tokenizer.json'))
    observations = []
    errors = Counter()
    for budget in ('zero', 'low', 'medium', 'high'):
        bucket = 'sql/train/'+budget
        for row in read_bucket(release, sql_manifest, bucket,
                               ['example_id', 'input_ids', 'assistant_spans']):
            repeats = draws['sql/'+budget, row['example_id']]
            if not repeats:
                continue
            ids = row['input_ids']
            [span] = row['assistant_spans']
            if span['stop'] != len(ids) or ids[-1] != sql_manifest['eos_token_id']:
                raise ValueError('Invalid archived assistant boundary')
            start = span['start']
            prefix = tokenizer.decode(ids[:start], skip_special_tokens=False)
            schema = prefix.split('\n\nSchema:\n', 1)[1].rsplit('\n\nQuestion:\n', 1)[0]
            response = tokenizer.decode(ids[start:-1], skip_special_tokens=False)
            try:
                query, _ = extract_sql(response)
            except ValueError:
                query = ''
            try:
                measured = measures(schema, query, tokenizer, start)
            except sqlglot.errors.SqlglotError:
                errors['schema_parse_failed'] += repeats
                continue
            observations.extend([measured]*repeats)
    if len(observations) + sum(errors.values()) != sum(draws.values()) or not observations:
        raise ValueError('SQL comparison did not account for all replayed presentations')
    return dict(summarize(observations), sampler=evidence, archived_updates=len(history),
                final_training_tokens=expected['tokens'], sql_presentations=sum(draws.values()),
                unique_sql_variants=len(draws), schema_measurement_errors=dict(errors),
                excluded_abstention_presentations=sum(v for k,v in sampler.examples.items()
                                                      if k.startswith('abstention/')),
                tokenizer_sha256=checksum(bundle/'tokenizer/tokenizer.json'))
