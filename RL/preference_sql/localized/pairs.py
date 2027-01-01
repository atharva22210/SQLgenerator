"""Build a localized decision from a verified, executable model near miss."""

from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path

from sqlglot import Dialect, exp
from tokenizers import Tokenizer

from RL.full_cycle.plan import CAPS
from RL.preference_sql.contrast.pairing import SQL, query_ast, repair_pair

MYSQL = Dialect.get_or_raise('mysql')
REPAIR_COMPONENTS = {
    'expressions', 'distinct', 'where', 'group', 'having', 'joins', 'order', 'limit'
}


def token_key(token):
    """Ignore case on identifiers and keywords, and preserve it in literals."""
    return token.token_type, token.text if token.token_type.name == 'STRING' else token.text.casefold()


def preserve_text(sql, target):
    """Apply lexical edits to SQL, retaining the original spelling and trivia.

    Equal tokens remain byte-for-byte from the sampled query. The parsed result
    is checked against the intended AST by the caller, because some MySQL
    rewrites require different whitespace or bind identifiers differently.
    """
    old, new = MYSQL.tokenize(sql), MYSQL.tokenize(target)
    if old and old[-1].text == ';':
        old = old[:-1]
    matcher = SequenceMatcher(None, list(map(token_key, old)), list(map(token_key, new)),
                              autojunk=False)
    patches = []
    for kind, a, b, c, d in matcher.get_opcodes():
        if kind == 'equal':
            continue
        patch = target[new[c].start:new[d - 1].end + 1] if c < d else ''
        if a == b:
            left = old[a - 1].end + 1 if a else 0
            right = old[a].start if a < len(old) else left
            target_left = target[new[c - 1].end + 1:new[c].start] if c else ''
            target_right = target[new[d - 1].end + 1:new[d].start] if d < len(new) else ''
            if a < len(old) and target_left:
                # Preserve the whitespace before the next original token.
                edge = right
                patch = (target_left if left == right else '') + patch + target_right
            elif a < len(old):
                edge = left
                patch += target_right if left == right else ''
            else:
                edge = left
                patch = target_left + patch
            patches.append((edge, edge, patch))
        else:
            patches.append((old[a].start, old[b - 1].end + 1, patch))
    for start, stop, patch in reversed(patches):
        sql = sql[:start] + patch + sql[stop:]
    return sql


def minimal_sql(negative, reference):
    """Return a one-component repair, or None if the case needs broader edits.

    Compare top-level MySQL clauses once explicit, unreferenced projection
    aliases have been carried over to the target query. Require the repaired
    query to parse to that exact target, in addition to the native checks.
    """
    rejected, target = query_ast(negative), query_ast(reference)
    if not isinstance(rejected, exp.Select) or not isinstance(target, exp.Select):
        return None
    if any(node.comments for tree in (rejected, target) for node in tree.walk()):
        return None
    if len(rejected.selects) == len(target.selects):
        # With no references to the alias elsewhere, the output label has no
        # semantic effect. A namesake column or alias dependency is ambiguous.
        other_nodes = [node for name, nodes in target.args.items() if name != 'expressions'
                       for node in (nodes if isinstance(nodes, list) else [nodes])
                       if isinstance(node, exp.Expression)]
        reserved_names = {col.name.casefold() for node in other_nodes for col in node.find_all(exp.Column)}
        target_aliases = {col.alias.casefold() for col in target.selects if col.alias}
        for i, (old, new) in enumerate(zip(rejected.selects, target.selects, strict=True)):
            if isinstance(old, exp.Alias) and not new.alias:
                name = old.alias.casefold()
                if name in reserved_names or name in target_aliases:
                    return None
                target.set('expressions', exp.Alias(this=new.copy(), alias=old.args['alias'].copy()), index=i)
                target_aliases.add(name)

    # AST normalization only removes case differences in identifiers. String
    # comparisons and all structural operations stay part of the audit.
    def normalized(tree):
        return tree.sql(dialect='mysql', normalize=True)

    def arguments(tree):
        # Reparse the normalized query to compare a consistent AST per clause.
        return query_ast(normalized(tree)).args

    old, new = arguments(rejected), arguments(target)
    changed = [name for name in old.keys() | new.keys() if old.get(name) != new.get(name)]
    if len(changed) != 1 or changed[0] not in REPAIR_COMPONENTS:
        return None
    edited = preserve_text(negative, target.sql(dialect='mysql'))
    if normalized(query_ast(edited)) != normalized(target):
        return None
    return edited, changed[0]


def common_prefix(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                min(len(left), len(right)))


def decision_spans(chosen, rejected):
    """Return nonempty [start, stop) offsets in the scored SQL response.

    After the common token prefix, score the changed tokens up to the common
    suffix. On the empty side of an insertion/deletion, score the actual next
    token from its stored continuation (for example LIMIT or </sql>). No
    manufactured stop token is inserted into either sequence.
    """
    start = common_prefix(chosen, rejected)
    if chosen == rejected:
        raise ValueError('Preference needs two distinct token branches')
    suffix = common_prefix(chosen[start:][::-1], rejected[start:][::-1])
    ends = [len(branch) - suffix for branch in (chosen, rejected)]
    for i, branch in enumerate((chosen, rejected)):
        if ends[i] == start:
            if start == len(branch):
                raise ValueError('Insertion/deletion requires a real competing token')
            ends[i] += 1
    return {name: [start, end] for name, end in zip(('chosen', 'rejected'), ends, strict=True)}


def edit_pair(row, tokenizer):
    """Keep the original thinking, SQL envelope, and unmodified rejected IDs."""
    rejected = row['rejected_ids']
    text = tokenizer.decode(rejected[:-1], skip_special_tokens=False)
    match = SQL.search(text)
    if not match or match[1].strip() != row['rejected_sql']:
        raise ValueError('Stored rejected text does not match the sampled token IDs')
    repair = minimal_sql(row['rejected_sql'], row['chosen_sql'])
    if repair is None:
        return None
    edited, component = repair
    edge = match.start(1) + len(match[1]) - len(match[1].lstrip())
    ending = match.start(1) + len(match[1].rstrip())
    encoded = tokenizer.encode(text[:edge] + edited + text[ending:], add_special_tokens=False)
    start = next(i for i, (_, stop) in enumerate(encoded.offsets) if stop > edge)
    chosen = encoded.ids + [rejected[-1]]
    if start != row['rejected_start'] or chosen[:start] != rejected[:start]:
        return None
    if len(chosen) > CAPS[row['budget']]:
        return None
    spans = decision_spans(chosen[start:], rejected[start:])
    # A span touching the terminal sequence ID would score envelope behavior
    # outside the intended SQL decision. A real SQL closing delimiter is fine.
    if any(end > len(ids) - start - 1
           for (_, end), ids in zip(spans.values(), (chosen, rejected), strict=True)):
        return None
    return dict(row, chosen_ids=chosen, chosen_start=start, chosen_sql=edited,
                decision_spans=spans, decision_component=component)


def cached_supplement(archive, tokenizer, used, candidate_sha):
    """Recover underrepresented decisions from existing contrast mining."""
    from collections import defaultdict
    from hashlib import sha256
    from sqlglot.errors import SqlglotError

    raw = (archive / 'candidates.json').read_bytes()
    if sha256(raw).hexdigest() != candidate_sha:
        raise ValueError('The supplement requires the original disjoint candidate release')
    cases = {r['example_id']: r for r in json.loads(raw)['rows']
             if r['split'] == 'train' and r['bucket'] == 'contrast'
             and r['family'] in ('ranking', 'grouping', 'count_grain', 'joins', 'where_having')
             and r['example_id'] not in used}
    groups = {}
    for phase in ('mined', 'conditioned', 'refined'):
        for path in sorted((archive / phase).glob('lane-*/part-*.json')):
            for group in json.loads(path.read_text()):
                eid = group['example']
                if eid in cases:
                    if phase == 'mined':
                        groups[eid] = group
                    else:
                        groups[eid]['answers'].extend(group['answers'])
    options = defaultdict(list)
    for eid, group in groups.items():
        for draw, answer in enumerate(group['answers']):
            pair = repair_pair(tokenizer, cases[eid], group, dict(answer, draw=draw))
            if pair is None:
                continue
            try:
                row = edit_pair(pair, tokenizer)
            except SqlglotError:
                continue
            if row and row['decision_component'] != 'where':
                options[eid].append(row)
    # At most one example per database family from the supplement, and favor
    # scarce budget/decision cells before expanding an already frequent cell.
    counts, families, result = Counter(), set(), []
    while options and len(result) < 16:
        choices = [row for rows in options.values() for row in rows if row['family_id'] not in families]
        if not choices:
            break
        def priority(row):
            return (counts[row['family']], counts[row['budget']], row['budget'] == 'zero',
                    -row['similarity'], row['example_id'], row['rank_source'])
        best = min(choices, key=priority)
        del options[best['example_id']]
        result.append(best)
        families.add(best['family_id'])
        counts.update([best['family'], best['budget']])
    return result


def prepare(selection_path, tokenizer_path, output_path, archive=None):
    """Create the candidate payload from the locked training selection."""
    from hashlib import sha256
    from sqlglot.errors import SqlglotError

    raw = selection_path.read_bytes()
    original = json.loads(raw)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows, excluded = [], {}
    for row in original['rows']:
        if row['bucket'] == 'replay':
            rows.append(row)
            continue
        try:
            candidate = edit_pair(row, tokenizer)
        except SqlglotError:
            candidate = None
        if candidate is None:
            excluded[row['example_id']] = 'Requires multiple changes or cannot preserve the sampled SQL envelope'
        else:
            rows.append(candidate)
    supplement = cached_supplement(archive, tokenizer, {r['example_id'] for r in original['rows']},
                                   original['audit']['candidate_sha256']) if archive else []
    rows.extend(supplement)
    pairs = [r for r in rows if r['bucket'] != 'replay']
    audit = dict(base_selection_sha256=sha256(raw).hexdigest(), excluded=excluded,
                 pairs=len(pairs), replay=len(rows) - len(pairs),
                 supplemental=[r['example_id'] for r in supplement],
                 by_component=dict(Counter(row['decision_component'] for row in pairs)))
    payload = dict(rows=rows, audit=audit, development=original['development'])
    output_path.write_text(json.dumps(payload, separators=(',', ':')) + '\n')
    print(json.dumps({key: value for key, value in audit.items() if key != 'excluded'}))


if __name__ == '__main__':
    import sys

    prepare(*map(Path, sys.argv[1:]))
