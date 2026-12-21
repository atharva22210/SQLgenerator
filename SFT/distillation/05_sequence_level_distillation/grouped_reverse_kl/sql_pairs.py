"""Audit the two original-panel scored.json files offline with sqlglot 30.31.0."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from sqlglot import exp, parse_one


def _load(path):
    rows = [r for r in json.loads(Path(path).read_text())
            if r['kind'] == 'sql' and r['budget'] in ('low', 'medium', 'high')]
    by_id = {r['id']: r for r in rows}
    if len(rows) != len(by_id) or Counter(r['budget'] for r in rows) != dict(low=1343, medium=973, high=745):
        raise ValueError('Expected the 3,061 unique main-panel SQL cases')
    return by_id


def _shape(query):
    # Only compare outer clauses. Keep literals intact and ignore output aliases.
    # Rewriting aliases or using a subquery can preserve meaning despite a change.
    def render(node):
        return node.sql(dialect='mysql', normalize=True) if node is not None else ''

    args = query.args
    fields = {'select': tuple(render(e.unalias()) for e in query.expressions),
              'joins': tuple(render(j) for j in args.get('joins', []))}
    for name in ('distinct', 'from_', 'where', 'group', 'having', 'order', 'limit',
                 'offset', 'with_', 'windows', 'qualify'):
        node = args.get(name)
        fields[name] = tuple(map(render, node)) if isinstance(node, list) else render(node)
    return fields


def _category(changes):
    # A grouping key commonly disappears from SELECT and GROUP BY together.
    if 'group' in changes and changes <= {'select', 'group'}:
        return 'grouping and/or its output'
    if len(changes) == 1:
        return next(iter(changes))
    return 'multiple clauses' if changes else 'other or normalized away'


def _state(row):
    if row['correct']:
        return 'C'
    return 'W' if row['runnable'] else 'F'


def audit(before, after, destination):
    """Pair two scored.json paths and write one CSV row per runnable correctness flip.

    Print transition counts by reference GROUP BY presence across the entire panel.
    C means correct, W ran with different results, F failed to run or was rejected.
    The CSV records query changes, not inferred causes of execution outcomes.
    """
    left, right = _load(before), _load(after)
    if left.keys() != right.keys():
        raise ValueError('Panel IDs differ')
    totals, categories = Counter(), Counter()
    records = []
    for key, a in left.items():
        b = right[key]
        if any(a[k] != b[k] for k in ('context', 'reference', 'budget')):
            raise ValueError(f'Panel mismatch for {key}')
        ref = parse_one(a['reference'], read='mysql')
        grouped = bool(ref.args.get('group'))
        transition = _state(a) + _state(b)
        totals[grouped, transition] += 1
        if transition not in ('CW', 'WC'):
            continue
        old, new = [parse_one(r['generated_sql'], read='mysql') for r in (a, b)]
        if not isinstance(old, exp.Select) or not isinstance(new, exp.Select):
            raise ValueError(f'Unclassified query shape for {key}')
        x, y = _shape(old), _shape(new)
        changes = {k for k in x if x[k] != y[k]}
        category = _category(changes)
        categories[category, transition] += 1
        records.append(dict(id=key, budget=a['budget'], transition=transition,
                            category=category, changed='|'.join(sorted(changes)),
                            ref_group=int(grouped), before_group=int(bool(x['group'])),
                            after_group=int(bool(y['group'])), before_fields=len(x['select']),
                            after_fields=len(y['select']), ref_fields=len(ref.expressions),
                            reference=a['reference'], before=a['generated_sql'], after=b['generated_sql']))
    with Path(destination).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(totals)
    print(categories)


if __name__ == '__main__':
    audit(*sys.argv[1:])
