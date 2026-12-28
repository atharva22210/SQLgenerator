"""Pure split, schedule and sampling rules, independently testable on CPU."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import random
import re
import unicodedata


def normalize(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def keys(row):
    """A database, equivalent schema, or repeated question joins one component.

    Connecting repeated questions as well as database IDs prevents a duplicate
    question in two different databases from leaking across the new split.
    """
    values = [('schema', normalize(row['mysql_schema'])), ('question', normalize(row['question']))]
    if row.get('database_id'):
        values.append(('database', str(row['database_id']).casefold()))
    return values


def split_databases(train, validation, fraction=.6, seed=42):
    """Assign entire connected database components to adaptation or GRPO.

    Validation is fixed and cannot move. If its identities overlap training,
    fail before creating a training plan rather than silently weakening the
    requested disjointness guarantee. A greedy balance objective includes
    source and difficulty, subject to indivisible database components.
    """
    blocked = {k for row in validation for k in keys(row)}
    overlap = [r['example_id'] for r in train if blocked.intersection(keys(r))]
    if overlap:
        raise ValueError('Existing train/validation identity overlap: '+str(overlap[:12]))
    parent = list(range(len(train)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(train):
        for key in keys(row):
            if key in seen: parent[root(i)] = root(seen[key])
            seen[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(train): groups[root(i)].append(row)
    def features(rows):
        result = Counter(total=len(rows))
        for r in rows:
            result['difficulty:'+r['difficulty']] += 1
            result['source:'+r['source']] += 1
            for operation,present in r.get('operation_flags',{}).items():
                if present:result['operation:'+operation]+=1
        return result
    total = features(train)
    ordered = list(groups.items()); random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda item: -len(item[1]))
    def distance(c):
        return sum(((c[k]-fraction*v)/max(v, 1))**2 for k,v in total.items() if k!='total')
    # Subset-sum makes the60:40 size target primary, subject to indivisible
    # components. Keep the most balanced known assignment for each attainable
    # size; this is a deterministic heuristic for source/difficulty diversity,
    # not a claim of globally optimal multivariate stratification.
    states={0:(0,Counter())}
    for index,(group,rows) in enumerate(ordered):
        add=features(rows)
        for n,(mask,counter) in list(states.items()):
            new=n+len(rows); candidate=counter+add
            if new not in states or distance(candidate)<distance(states[new][1]):
                states[new]=(mask | (1<<index),candidate)
    best=min((n for n in states if 0<n<len(train)),key=lambda n:(abs(n-fraction*len(train)),distance(states[n][1])))
    mask=states[best][0]
    chosen={group for index,(group,_) in enumerate(ordered) if mask & (1<<index)}
    a = [r for group, rows in groups.items() if group in chosen for r in rows]
    b = [r for group, rows in groups.items() if group not in chosen for r in rows]
    if not a or not b: raise ValueError('Cannot create two nonempty database-disjoint splits')
    if {k for r in a for k in keys(r)} & {k for r in b for k in keys(r)}:
        raise AssertionError('Database/question split leaked')
    return a, b, dict(components=len(groups), adaptation_features=dict(features(a)),
                      grpo_features=dict(features(b)), target_fraction=fraction)


def epoch_plan(adaptation_count, replay_count, epoch, seed=42):
    """One pass over adaptation, plus 20% replay by EXAMPLE presentations.

    Replay sampling is with replacement; its token share is measured, not
    forced to20%. The source choice/order is frozen by epoch for exact resume.
    """
    if adaptation_count < 2 or replay_count < 1: raise ValueError('Empty training source')
    rng = random.Random(f'{seed}:sft2:{epoch}')
    rows = [('adaptation', i) for i in range(adaptation_count)]
    rows += [('replay', rng.randrange(replay_count)) for _ in range(round(adaptation_count/4))]
    rng.shuffle(rows)
    return rows


def batches(plan, size=16):
    """Never leave a one-row tail: both DDP ranks need a real microbatch."""
    result = [plan[i:i+size] for i in range(0, len(plan), size)]
    if len(result) > 1 and len(result[-1]) == 1: result[-2].extend(result.pop())
    return result


def learning_rate(update, total_updates, peak=2e-5):
    """3% linear warmup, then cosine to zero on the frozen three-epoch plan."""
    warm = max(1, math.ceil(total_updates*.03))
    if update <= warm: return peak*max(update, 0)/warm
    progress = min(1., (update-warm)/max(1, total_updates-warm))
    return peak*.5*(1+math.cos(math.pi*progress))


def plan_hash(plan):
    # JSON canonicalizes tuple/list representations across checkpoint reload.
    return hashlib.sha256(json.dumps(plan,separators=(',',':')).encode()).hexdigest()
