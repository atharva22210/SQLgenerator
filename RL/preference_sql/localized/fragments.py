"""Locate unchanged fragments in the exact tokenized MySQL answers."""

from collections import defaultdict
import re

from RL.preference_sql.contrast.pairing import SQL, query_ast
from .pairs import MYSQL, common_prefix, token_key


def clause_indices(row, side, tree, tokenizer):
    """Find a unique clause's SQL token range, then align to model token IDs."""
    ids = row[side + '_ids'][:-1]
    text = tokenizer.decode(ids, skip_special_tokens=False)
    encoded = tokenizer.encode(text, add_special_tokens=False)
    match = SQL.search(text)
    if encoded.ids != ids or not match:
        return {}
    observed = MYSQL.tokenize(match[1])
    keys = list(map(token_key, observed))
    spans = {}
    for component in ('from_', 'where', 'group', 'having', 'order'):
        node = tree.args.get(component)
        if node is None:
            continue
        spelling = list(map(token_key, MYSQL.tokenize(node.sql(dialect='mysql'))))
        offsets = [i for i in range(len(keys) - len(spelling) + 1)
                   if keys[i:i + len(spelling)] == spelling]
        if len(offsets) != 1:
            continue
        i = offsets[0]
        start = match.start(1) + observed[i].start
        end = match.start(1) + observed[i + len(spelling) - 1].end + 1
        aligned = [(k, lo, hi) for k, (lo, hi) in enumerate(encoded.offsets)
                   if lo < end and hi > start]
        if not aligned:
            continue
        if text[aligned[0][1]:start].strip() or text[end:aligned[-1][2]].strip():
            continue
        offset = row[side + '_start']
        spans[component] = (text[start:end], [k - offset for k, _, _ in aligned])
    return spans


def shared_clauses(row, tokenizer, boundaries):
    """Find useful whole clauses after the boundary, with the same bindings."""
    sides = ('chosen', 'rejected')
    chosen, rejected = (query_ast(row[side + '_sql']) for side in sides)
    bindings = ('from_', 'joins')
    same_binding = all(chosen.args.get(k) == rejected.args.get(k) for k in bindings)
    spans = [clause_indices(row, side, ast, tokenizer)
             for side, ast in zip(sides, (chosen, rejected), strict=True)]
    for component in sorted(spans[0].keys() & spans[1].keys()):
        if component != 'from_' and not same_binding:
            continue
        if component == 'order' and [p.alias_or_name for p in chosen.selects] != [p.alias_or_name for p in rejected.selects]:
            continue
        text, left = spans[0][component]
        _, right = spans[1][component]
        if left[0] < boundaries[0] or right[0] < boundaries[1]:
            continue
        ids = [[row[side + '_ids'][row[side + '_start'] + i] for i in positions]
               for side, positions in zip(sides, (left, right), strict=True)]
        if ids[0] == ids[1]:
            yield dict(example=row['example_id'], component=component, text=text, positions=[left, right])


def probes(rows, tokenizer, *, localized):
    """Keep the fixed original whole-clause check and a matched new suffix check."""
    output = defaultdict(list)
    rows = [r for r in rows if r['bucket'] != 'replay']
    for row in rows:
        left, right = [row[k + '_ids'][row[k + '_start']:] for k in ('chosen', 'rejected')]
        if localized:
            boundaries = [row['decision_spans'][k][1] for k in ('chosen', 'rejected')]
            size = common_prefix(left[::-1], right[::-1])
            indices = [(len(left) - i, len(right) - i) for i in range(size, 0, -1)
                       if len(left) - i >= boundaries[0] and len(right) - i >= boundaries[1]]
            indices = [(a, b) for a, b in indices
                       if re.search(r'[A-Za-z0-9_]', tokenizer.decode([left[a]], skip_special_tokens=False))
                       and '<' not in tokenizer.decode([left[a]], skip_special_tokens=False)]
            if indices:
                output['new_shared_suffix'].append(dict(example=row['example_id'],
                                                       positions=list(map(list, zip(*indices)))))
            output['local_decision'].append(dict(example=row['example_id'],
                                                positions=[list(range(*row['decision_spans'][k]))
                                                           for k in ('chosen', 'rejected')]))
        else:
            boundaries = [common_prefix(left, right)] * 2
        name = 'new_whole_clauses' if localized else 'old_whole_clauses'
        output[name].extend(shared_clauses(row, tokenizer, boundaries))
    return rows, dict(output)
