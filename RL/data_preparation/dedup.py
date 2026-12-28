"""Conservative task deduplication and deterministic schema-separated sampling."""
from collections import defaultdict
import hashlib
import random
from .validation import normalized_question, fingerprint

TARGETS = dict(spiderman=2000, nvidia=1200, dataframer=500, logiccat=300)


def order(row, seed=42):
    return hashlib.sha256(f"{seed}:{row['example_id']}".encode()).hexdigest()


def deduplicate(rows, historical_question_keys=(), historical_task_keys=(), evaluation=()):
    """Same query in the same schema is the same verification task.

    A common SQL pattern in unrelated schemas is retained. Question-only historical
    matching applies to reasonably specific wording (at least eight words).
    Paraphrases with the same schema and exact normalized SQL are grouped even
    when wording differs. Similar wording with different SQL is retained unless
    the normalized questions are identical, which indicates conflicting labels.
    """
    seen = {}
    schemas = defaultdict(list)
    qhist, thist = set(historical_question_keys), set(historical_task_keys)
    evaluation_keys = {(r['schema_fingerprint'], r['sql_fingerprint']) for r in evaluation
                       if 'schema_fingerprint' in r and 'sql_fingerprint' in r}
    evaluation_questions = {fingerprint(normalized_question(r['question'])) for r in evaluation
                            if len(normalized_question(r['question']).split())>=8}
    accepted, rejected = [], []
    for row in sorted(rows, key=order):
        words = set(normalized_question(row['question']).split())
        key = (row['schema_fingerprint'], row['sql_fingerprint'])
        reason = duplicate_of = None
        if row['question_fingerprint'] in qhist and len(words) >= 8:
            reason = 'historical_exact_specific_question'
        elif row['task_fingerprint'] in thist or fingerprint(row['question_fingerprint']+row['schema_fingerprint']) in thist:
            reason = 'historical_exact_task'
        elif key in evaluation_keys:
            reason = 'official_evaluation_task_overlap'
        elif row['question_fingerprint'] in evaluation_questions:
            reason = 'official_evaluation_specific_question_overlap'
        elif key in seen:
            reason, duplicate_of = 'same_schema_and_reference_query', seen[key]
        else:
            for other, tokens in schemas[row['schema_fingerprint']]:
                if normalized_question(row['question']) == normalized_question(other['question']):
                    reason, duplicate_of = 'conflicting_sql_same_question_schema', other['example_id']
                    break
        if reason:
            rejected.append(dict(example_id=row['example_id'], source=row['source'], reason=reason,
                                 duplicate_of=duplicate_of, record=row))
        else:
            accepted.append(row)
            seen[key] = row['example_id']
            schemas[row['schema_fingerprint']].append((row, words))
    return accepted, rejected


def select_diverse(rows, count):
    """Approximate 35/45/20 complexity shares without inventing missing examples."""
    by = {d: sorted([r for r in rows if r['difficulty']==d], key=order) for d in ('easy','medium','hard')}
    chosen = []
    for d, fraction in zip(by, (.35, .45, .20), strict=True):
        chosen.extend(by[d][:round(count*fraction)])
    ids = {r['example_id'] for r in chosen}
    chosen.extend(sorted([r for r in rows if r['example_id'] not in ids], key=order)[:max(0,count-len(chosen))])
    return chosen[:count]


def split(rows, validation_target=450, training_target=4000):
    """Assign a global schema family once, before source/difficulty subsampling.

    Validation uses whole groups, stopping nearest the target. This prevents one
    schema from reaching both splits even when its records come from two sources.
    Source quotas are soft and shortages are filled from other eligible sources.
    """
    groups = defaultdict(list)
    for row in rows:
        if row.get('original_split') != 'train':
            raise ValueError('Official evaluation records must never enter RL train/validation splitting')
        groups[row['schema_fingerprint']].append(row)
    keys = sorted(groups, key=lambda k: hashlib.sha256(('42:'+k).encode()).hexdigest())
    val_keys, n = set(), 0
    for key in keys:
        size = len(groups[key])
        if abs(n+size-validation_target) < abs(n-validation_target):
            val_keys.add(key)
            n += size
    validation = [r for k in val_keys for r in groups[k]]
    available = [r for k in keys if k not in val_keys for r in groups[k]]
    training = []
    for source, count in TARGETS.items():
        training.extend(select_diverse([r for r in available if r['source']==source], count))
    ids = {r['example_id'] for r in training}
    training.extend(select_diverse([r for r in available if r['example_id'] not in ids], max(0, training_target-len(training))))
    training = sorted(training[:training_target], key=order)
    validation = sorted(validation, key=order)
    assert not ({r['schema_fingerprint'] for r in training} & {r['schema_fingerprint'] for r in validation})
    assert not ({r['example_id'] for r in training} & {r['example_id'] for r in validation})
    return training, validation
