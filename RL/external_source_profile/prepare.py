"""Apply historical SFT overlap screening before the costly validation gates."""

from collections import Counter
import json
from pathlib import Path
import time

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from RL.data_preparation.final_export import load_student_configuration, prompt_record
from RL.gretel_rl_final.selection import CandidateOverlap, SCAN_COLUMNS, historical_values, normalize

from .sources import ordered_examples
from .training_baseline import measures, summarize

SOURCES = ('wikisql', 'verified_sql_rewards')
TRAINING_JSON_ARTIFACTS = {'adaptation.json', 'adaptation-tokenized.json',
                           'easy-tokenized.json', 'medium-tokenized.json', 'replay-tokenized.json'}
BUNDLE = Path('/vol/sft/sft-prep-20261206-v1')


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


HOLDOUT_ARTIFACTS = {
    'archived-panel.json','eval-panel.json','selected-panel.json','validation.json',
    'test.json','validation.jsonl','test.jsonl','heldout.json','heldout.jsonl','profile-panel.json',
}


def training_paths(roots, *, include_holdouts=False):
    """Inventory mounted SFT records and members of manifest training buckets."""
    required = set()
    inspected = []
    discovered = set()
    for root in roots:
        for path in root.rglob('*'):
            if path.suffix not in ('.json', '.jsonl', '.parquet'):
                continue
            lower = str(path).lower()
            if any(part in lower for part in ('/sources/', '/fixture', '/predictions/')):
                continue
            if '/chat/' in lower and not include_holdouts:
                continue
            if path.name == 'manifest.json':
                data = json.loads(path.read_text())
                artifacts = data.get('artifacts', {})
                if isinstance(artifacts, dict):
                    named = TRAINING_JSON_ARTIFACTS | (HOLDOUT_ARTIFACTS if include_holdouts else set())
                    required.update(path.parent/name for name in named.intersection(artifacts))
                buckets = data.get('buckets', {})
                if not isinstance(buckets, dict):
                    continue
                for key, bucket in buckets.items():
                    training_only = '/train' in key and not key.startswith('chat/')
                    if not isinstance(bucket,dict) or not (include_holdouts or training_only):
                        continue
                    for member in bucket.get('files', []):
                        if isinstance(member, str):
                            required.add(path.parent/member)
                inspected.append(str(path))
            elif include_holdouts and (
                    path.name in HOLDOUT_ARTIFACTS
                    or path.name in ('val.parquet','validation.parquet','test.parquet','heldout.parquet')
                    or (path.parent.name in ('val','validation','test','heldout') and path.suffix=='.parquet')):
                discovered.add(path)
            elif path.name in ('inputs.parquet', 'mysql-candidates.parquet') or (
                    any(word in path.name.lower() for word in ('train', 'pool', 'exposure', 'selected', 'replay'))
                    and not path.name.startswith(('training-metrics', 'trainer_state'))):
                discovered.add(path)
            elif any(part in ('target_domain_adaptation', 'easy_medium_curriculum', 'distillation')
                     for part in path.parts) and path.suffix in ('.parquet', '.jsonl'):
                discovered.add(path)
    return required, discovered, inspected


def overlap_report(candidates, deadline, *, include_holdouts=False, extra_required=(), only_paths=None):
    """Exclude exact IDs/text and established lexical near-duplicates.

    Encoded Parquet members recover original question text from token IDs
    whenever no plaintext question is present. Candidate aliases include the
    source's original wording as well as the released paraphrase.
    """
    questions = {}
    for row in candidates:
        for i, q in enumerate(dict.fromkeys([row['question'], row.get('question_original', row['question'])])):
            questions[f'{row["source_id"]}#{i}'] = q
    overlap = CandidateOverlap(questions)
    candidate_ids = {row['source_id'] for row in candidates}
    for row in candidates:
        if row['source'] == 'wikisql':
            index = row['source_id'].rsplit(':', 1)[-1]
            candidate_ids.add(row['source_id'].replace(':train:', ':'))
            candidate_ids.add('wikisql-train-'+index)

    tokenizer = Tokenizer.from_file(str(BUNDLE/'tokenizer/tokenizer.json'))
    paths, discovered, manifests = training_paths([Path('/vol/sft'), Path('/historical/sft'),
                                                   Path('/posttrain/sft'), Path('/posttrain/posttrain_data')],
                                                  include_holdouts=include_holdouts)
    paths.update(extra_required)
    if only_paths is not None:
        paths.intersection_update(only_paths)
        discovered.intersection_update(only_paths)
    covered = []
    unresolved = []
    exact_ids = {}
    recognized = set()

    def observe_prompt(ids, path):
        text = tokenizer.decode(list(ids), skip_special_tokens=False)
        if 'Question:' in text:
            question = text.rsplit('Question:', 1)[1].split('\n\nAssistant:', 1)[0]
            overlap.observe(question.strip(), path)
        elif include_holdouts and text.startswith('User:'):
            overlap.observe(text[len('User:'):].split('\n\nAssistant:',1)[0].strip(),path)

    def consume(row, path):
        for kind, value in historical_values(row):
            if kind == 'id' and value in candidate_ids:
                exact_ids[value] = str(path)
            if kind == 'question':
                overlap.observe(value, path)
        if not isinstance(row, dict):
            return
        if str(row.get('example_id')) in candidate_ids:
            exact_ids[str(row['example_id'])] = str(path)
        for key in ('instruction', 'question_original', 'natural_language', 'user_prompt'):
            if isinstance(row.get(key), str):
                overlap.observe(row[key], path)
        messages = row.get('messages')
        # The chats also have analysis Parquets with a scalar count named
        # messages. Those rows still contribute any available ID fields.
        for message in messages if isinstance(messages, list) else []:
            if isinstance(message, dict) and message.get('role') == 'user':
                value = message.get('content')
                if isinstance(value, str):
                    overlap.observe(value.rsplit('Question:', 1)[-1].strip(), path)

    for path in sorted(paths | discovered, key=lambda p: (p not in paths, str(p))):
        if time.time() >= deadline:
            unresolved.append(dict(path=str(path), required=path in paths, reason='deadline'))
            continue
        try:
            if path.suffix == '.parquet':
                parquet = pq.ParquetFile(path)
                names = set(parquet.schema_arrow.names)
                columns = sorted(names & (SCAN_COLUMNS | {'instruction', 'question_original',
                                                          'natural_language', 'user_prompt', 'example_id'}))
                decode = ('input_ids' in names and 'assistant_spans' in names and
                          not (names & {'question', 'sql_prompt', 'messages'}))
                if decode:
                    columns += ['input_ids', 'assistant_spans']
                if not columns and path in paths:
                    raise ValueError('training member has no supported identity or question fields')
                count = 0
                if columns:
                    for batch in parquet.iter_batches(columns=columns, batch_size=512):
                        if time.time() >= deadline:
                            raise TimeoutError('partial file')
                        for row in batch.to_pylist():
                            if decode and row['assistant_spans']:
                                start = row['assistant_spans'][0]['start']
                                encoded = tuple(row['input_ids'][:start])
                                # Repeated budget variants may share the same encoded prefix.
                                fingerprint = hash(encoded)
                                if fingerprint not in recognized:
                                    recognized.add(fingerprint)
                                    observe_prompt(encoded, path)
                            consume(row, path)
                            count += 1
            else:
                data = read_rows(path) if path.suffix == '.jsonl' else json.loads(path.read_text())
                for row in data if isinstance(data, list) else [data]:
                    if isinstance(row, dict):
                        if row.get('prompt_ids'):
                            observe_prompt(row['prompt_ids'], path)
                        elif row.get('input_ids') and row.get('assistant_spans'):
                            start = row['assistant_spans'][0]['start']
                            observe_prompt(row['input_ids'][:start], path)
                    consume(row, path)
                count = len(data) if isinstance(data, list) else 1
            covered.append(dict(path=str(path), records=count, required=path in paths))
            if include_holdouts and len(covered)%250==0:
                print(f'SFT provenance: {len(covered)} files checked, {len(overlap.hits)} text hits',
                      flush=True)
        except (OSError, ValueError, TypeError, KeyError) as error:
            unresolved.append(dict(path=str(path), required=path in paths, reason=str(error)[:200]))
    excluded = {key.rsplit('#', 1)[0] for key in overlap.hits}
    for row in candidates:
        sid = row['source_id']
        if sid in exact_ids or any(alias in exact_ids for alias in
                                   (sid.replace(':train:', ':'), 'wikisql-train-'+sid.rsplit(':', 1)[-1])):
            excluded.add(sid)
    return dict(manifests=manifests, covered=covered, unresolved=unresolved,
                excluded_source_ids=sorted(excluded), hits=overlap.hits, exact_ids=exact_ids,
                unique_historical_questions=len(overlap.seen),
                scan_policy='source ID, normalized question, literal template, and trigram Jaccard >= .80')


def prepare(inputs, deadline):
    """Measure downloaded populations, then select at most 100 novel prompts per source."""
    tokenizer, _ = load_student_configuration(BUNDLE/'tokenizer')
    raw = [row for source in SOURCES for row in read_rows(inputs/(source+'.jsonl'))]
    tokenized = []
    rejected = Counter()
    for row in raw:
        row['example_id'] = row['source_id']
        row['verifier_split'] = 'validation'
        try:
            packed = prompt_record(row, tokenizer)
            metric = measures(row['mysql_schema'], row['reference_sql'], tokenizer,
                              packed['prompt_tokens'], packed['schema_tokens'])
            packed.update(metric)
            tokenized.append(packed)
        except ValueError:
            rejected[row['source']] += 1
    audit = overlap_report(tokenized, deadline)
    excluded = set(audit['excluded_source_ids'])
    selected = {}
    source_stats = {}
    for source in SOURCES:
        pool = [r for r in tokenized if r['source'] == source]
        source_stats[source] = dict(summarize(pool), downloaded=sum(r['source'] == source for r in raw),
                                    static_failures=rejected[source],
                                    overlaps=sum(r['source_id'] in excluded for r in pool))
        eligible = [r for r in pool if r['source_id'] not in excluded
                    and r['context_eligible'] and r['operation_flags'] is not None]
        seen_questions = set()
        seen_sql = set()
        kept = []
        for row in ordered_examples(eligible, lambda r: (r.get('family', ''),
                                                        tuple(r['operation_flags'].values()))):
            question = normalize(row['question'])
            task = (row['fixture'], row['reference_sql'])
            if question in seen_questions or task in seen_sql:
                continue
            seen_questions.add(question)
            seen_sql.add(task)
            kept.append(row)
            if len(kept) == 100:
                break
        selected[source] = kept
        source_stats[source]['selected'] = summarize(kept)
    return selected, source_stats, audit
