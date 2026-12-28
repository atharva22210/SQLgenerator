"""Bound candidate validation, retain provenance, and prepare the source audit."""
from collections import Counter, defaultdict
import heapq
import json
from pathlib import Path
import time
import pyarrow.parquet as pq
import sqlglot
from .sources import adapt, record, rows, save, jsonl, digest
from .validation import validate, normalized_question, fingerprint, schema_definitions
from .dedup import deduplicate, order, split

LIMITS = dict(spiderman=3500, nvidia=3000, dataframer=500, logiccat=600)


def candidates(root):
    """Uniform deterministic min-hash sample from TRAIN only, before costly parsing.

    All original files remain saved. This scans records to count/select them but
    does not validate every downloaded query. Official dev/test remain external.
    """
    heaps = defaultdict(list)
    external = []
    counts = Counter()
    for index, row in enumerate(adapt(root, counts)):
        counts[row['source']+'/'+row['original_split']] += 1
        if row['original_split'] != 'train':
            external.append(row)
            continue
        heap = heaps[row['source']]
        entry = (-int(order(row), 16), index, row)
        if len(heap) < LIMITS[row['source']]:
            heapq.heappush(heap, entry)
        elif entry[0] > heap[0][0]:
            heapq.heapreplace(heap, entry)
    selected = [entry[2] for heap in heaps.values() for entry in heap]
    return sorted(selected, key=order), external, dict(counts)


def historical_keys(candidate_rows, root):
    """Index available original SFT/evaluation records without claiming pretrain coverage.

    Gretel original questions cover its later Qwen answer replacements as well.
    All available original train/test files are conservatively excluded. Only
    short matching questions need a schema parse, keeping this pass inexpensive.
    """
    candidates_by_question = {fingerprint(normalized_question(r['question'])) for r in candidate_rows}
    specific, tasks, files, errors = set(), set(), [], 0
    folder = Path('/vol/sft/sft-prep-20261206-v1/sources/gretel')
    for path in sorted(folder.glob('*.parquet')):
        count = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=['sql_prompt','sql_context']):
            for row in batch.to_pylist():
                count += 1
                q = normalized_question(row['sql_prompt'])
                qkey = fingerprint(q)
                if len(q.split()) >= 8:
                    specific.add(qkey)
                elif qkey in candidates_by_question:
                    try:
                        _, _, schema = schema_definitions(row['sql_context'])
                        skey = fingerprint(repr(sorted((name, sorted(cols.items())) for name, cols in schema.items())))
                        tasks.add(fingerprint(qkey+skey))
                    except (ValueError, sqlglot.errors.SqlglotError):
                        errors += 1
        files.append(dict(path=str(path), rows=count, sha256=digest(path)))
    if not files:
        raise RuntimeError('Original SFT provenance is unavailable; do not claim historical deduplication')
    report = dict(files=files, specific_question_keys=len(specific), short_question_schema_keys=len(tasks),
                  short_schema_parse_errors=errors,
                  coverage='Original Gretel train/test, including source tasks later relabeled by Qwen',
                  pretraining_coverage='Unavailable in this workspace: sqlgen-data contains checkpoints only',
                  limitations=['Full SynSQL and StarCoder training manifests/records are not mounted here.',
                    'Paraphrased historical tasks and transformed schemas may remain.',
                    'SpiderMan derives from Spider, which may overlap upstream SynSQL. Novelty against pretraining is not certified.'])
    save(Path(root)/'historical-overlap.json', report)
    return specific, tasks, report


def prepare(root, commit=lambda: None):
    """Produce static candidates and 100 random audit cases per available source.

    The semantic sample is drawn after static and overlap filtering. Its error
    rate estimates quality in that surviving candidate pool, not the raw source.
    No unreviewed row receives a semantic-correct label.
    """
    root = Path(root)
    started = time.monotonic()
    selected, official, collected_counts = candidates(root)
    jsonl(root/'official/sources.jsonl', official)
    schemas = json.loads((root/'raw/bird/baseline_inference/schemas/mysql.json').read_text())
    bird = []
    for index, row in rows(root/'raw/bird/data/mini_dev_mysql.jsonl'):
        item = record('bird', row.get('question_id', index), row['db_id'], row['question'],
                      schemas.get(row['db_id'], ''), row['SQL'], 'external_eval',
                      source_difficulty=row.get('difficulty'))
        item['evidence'] = row.get('evidence', '')
        bird.append(item)
    # External benchmark records retain the author's reference and split. Static
    # failures are annotated but never silently remove benchmark questions.
    external_valid = []
    for item in official + bird:
        try:
            external_valid.append(validate(item))
        except (ValueError, sqlglot.errors.SqlglotError):
            pass
    jsonl(root/'external_eval/bird_mini_dev_mysql.jsonl', bird)
    qhistory, thistory, coverage = historical_keys(selected, root)
    valid, rejected = [], []
    for i, item in enumerate(selected):
        try:
            candidate = validate(item)
            if candidate['source']=='logiccat' and candidate['complexity_score'] > 4:
                raise ValueError('logiccat_excessive_structural_complexity')
            valid.append(candidate)
        except (ValueError, sqlglot.errors.SqlglotError) as exc:
            rejected.append(dict(example_id=item['example_id'], source=item['source'],
                                 reason=str(exc), stage='static_validation', record=item))
        if (i+1) % 500 == 0:
            print(f'Static checks {i+1}/{len(selected)}', flush=True)
    retained, duplicates = deduplicate(valid, qhistory, thistory, external_valid+official+bird)
    audit = []
    for source in LIMITS:
        source_rows = [r for r in retained if r['source']==source]
        if source == 'dataframer':
            source_rows = [r for r in external_valid if r['source']==source]
        # Independent seeded order avoids selecting simply the first source rows.
        audit.extend(sorted(source_rows, key=lambda r: order(r, 1907))[:100])
    jsonl(root/'prepared/candidates.jsonl', retained)
    jsonl(root/'audit/examples.jsonl', audit)
    jsonl(root/'rejected/static.jsonl', rejected)
    jsonl(root/'rejected/duplicates.jsonl', duplicates)
    report = dict(collected_counts=collected_counts, candidate_counts=dict(Counter(r['source'] for r in selected)),
        static_pass_counts=dict(Counter(r['source'] for r in valid)),
        static_rejection_counts=dict(Counter(r['source'] for r in rejected)),
        static_reasons=dict(Counter(r['reason'] for r in rejected)),
        duplicate_reasons=dict(Counter(r['reason'] for r in duplicates)),
        retained_counts=dict(Counter(r['source'] for r in retained)),
        audit_counts=dict(Counter(r['source'] for r in audit)),
        external_bird=len(bird), official_other=len(official),
        historical_overlap=coverage, source_status=json.loads((root/'sources.json').read_text()),
        seconds=time.monotonic()-started,
        status='awaiting_sample_semantic_audit')
    save(root/'preparation.json', report)
    commit()
    return report
