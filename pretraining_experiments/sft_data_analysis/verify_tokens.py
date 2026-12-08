"""Independent persisted-file checks for final SFT identities, masks and splits."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import pyarrow.parquet as pq

from .analyze import CONTEXT, load_tokenizer
from .chat import digest
from .tokenize import FORMAT, validate_encoded


def verify_tokenized_dataset(bundle):
    """Audit saved shards against source IDs/groups and decode stored examples.

    This reads persisted output rather than generator buffers. It checks all
    metadata rows and file hashes, and full token/label lists for saved examples
    from every bucket. The build already decode-checks and reads back every row.
    Return only safe metrics and artifact identities; no credentials are used.
    """
    bundle = Path(bundle)
    output = bundle / 'tokenized'
    manifest = json.loads((output / 'manifest.json').read_text())
    progress = json.loads((output / 'progress.json').read_text())
    if not manifest['ready'] or manifest['format'] != FORMAT or len(manifest['buckets']) != 17:
        raise ValueError('Final tokenized manifest is incomplete')
    for relative, checksum in manifest['sources'].items():
        if digest(bundle / relative) != checksum:
            raise ValueError('Source manifest changed after tokenization')
    tokenizer = load_tokenizer(bundle / 'tokenizer')
    groups = defaultdict(lambda: defaultdict(set))
    summaries, samples = {}, {}
    for bucket, summary in manifest['buckets'].items():
        kind, split, *budget_part = bucket.split('/')
        budget = budget_part[0] if budget_part else 'zero'
        source = bundle / summary['source']
        if digest(source) != summary['source_sha256']:
            raise ValueError('Source file changed')
        if kind == 'chat':
            rows = pq.read_table(source, columns=['source_split', 'source_row', 'group_id']).to_pylist()
            expected = {f"{kind}:{split}:{budget}:{r['source_split']}:{r['source_row']}": r['group_id'] for r in rows}
        else:
            group_field = 'schema_group' if kind == 'sql' else 'source_schema_group'
            rows = pq.read_table(source, columns=['source_id', group_field, 'split', 'budget']).to_pylist()
            if any(r['split'] != split or r['budget'] != budget for r in rows):
                raise ValueError('Source record differs from its bucket assignment')
            expected = {f"{kind}:{split}:{budget}:{r['source_id']}": r[group_field] for r in rows}
        seen, excluded, reasons, token_total, supervised_total = set(), set(), Counter(), 0, 0
        selected = []
        for relative in summary['files']:
            path, meta = output / relative, manifest['files'][relative]
            if path.stat().st_size != meta['bytes'] or digest(path) != meta['sha256']:
                raise ValueError('Stored shard checksum differs')
            columns = ['example_id', 'source_group', 'split', 'kind', 'budget', 'sequence_length', 'supervised_tokens']
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns):
                for row in batch.to_pylist():
                    identity = row['example_id']
                    if identity in seen or identity not in expected or row['source_group'] != expected[identity]:
                        raise ValueError('Saved example identity/group differs from source')
                    if (row['kind'], row['split'], row['budget']) != (kind, split, budget):
                        raise ValueError('Saved split or budget differs')
                    if not 0 < row['supervised_tokens'] < row['sequence_length'] <= CONTEXT:
                        raise ValueError('Invalid persisted token counts')
                    seen.add(identity)
                    groups['sql_family' if kind in ('sql', 'abstention') else 'chat'][split].add(row['source_group'])
                    token_total += row['sequence_length']
                    supervised_total += row['supervised_tokens']
            audit_meta = progress['shards'][relative]['audit_file']
            audit_path = output / audit_meta['path']
            if digest(audit_path) != audit_meta['sha256']:
                raise ValueError('Shard audit checksum differs')
            audit = json.loads(audit_path.read_text())
            for record in audit['excluded']:
                if record['example_id'] in excluded or record['example_id'] not in expected:
                    raise ValueError('Invalid exclusion identity')
                excluded.add(record['example_id'])
                reasons[record['reason']] += 1
            if audit['examples']:
                wanted = {r['example_id']: r for r in audit['examples']}
                # Read actual stored lists, not only the diagnostic JSON copy.
                for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                    for row in batch.to_pylist():
                        if row['example_id'] not in wanted:
                            continue
                        example = wanted.pop(row['example_id'])
                        validate_encoded(row, tokenizer.eos_token_id)
                        if any(row[key] != example[key] for key in row):
                            raise ValueError('Saved example differs from its tokenized preview')
                        decoded = tokenizer.decode(row['input_ids'], skip_special_tokens=False,
                                                   clean_up_tokenization_spaces=False)
                        if decoded != example['decoded_text']:
                            raise ValueError('Stored token decode differs from message text')
                        answers = [m['content'] for m in example['messages'] if m['role'] == 'assistant']
                        if len(answers) != len(row['assistant_spans']):
                            raise ValueError('Assistant turn count differs from supervised spans')
                        for answer, span in zip(answers, row['assistant_spans']):
                            text = tokenizer.decode(row['labels'][span['start']:span['stop']],
                                                    clean_up_tokenization_spaces=False)
                            if text != answer + tokenizer.eos_token:
                                raise ValueError('Loss labels supervise text outside the assistant response')
                        selected.append(example)
                    if not wanted:
                        break
                if wanted:
                    raise ValueError('Preview example is missing from stored shard')
        if seen & excluded or seen | excluded != set(expected):
            raise ValueError('Source examples lost, duplicated or moved')
        if (len(seen), dict(reasons), token_total, supervised_total) != (
                summary['rows'], summary['excluded'], summary['input_tokens'], summary['supervised_tokens']):
            raise ValueError('Persisted bucket totals differ from manifest')
        summaries[bucket] = dict(rows=len(seen), excluded=len(excluded), sampled_decodes=len(selected))
        samples[bucket] = selected
    overlaps = {}
    for kind, splits in groups.items():
        names = sorted(splits)
        for index, left in enumerate(names):
            for right in names[index + 1:]:
                overlaps[f'{kind}/{left}/{right}'] = len(splits[left] & splits[right])
    if any(overlaps.values()):
        raise ValueError('Tokenized train/validation/test groups overlap')
    report = dict(manifest_sha256=digest(output / 'manifest.json'), source_hashes_verified=True,
                  all_shard_hashes_verified=True, all_saved_example_ids_and_groups_verified=True,
                  exclusions_cover_remaining_source_ids=True, sampled_labels_and_decodes_verified=True,
                  overlaps=overlaps, buckets=summaries)
    (output / 'verification.json').write_text(json.dumps(report, indent=2))
    for bucket, examples in samples.items():
        (output / bucket / 'examples.json').write_text(json.dumps(examples, indent=2))
    return report
