"""Counterfactual question families with Python answer oracles."""

from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from random import Random

from RL.balanced_opd.build import fixture_insert

SKILLS = ('ranking', 'dates', 'predicates', 'joins', 'count_grain', 'grouping', 'where_having')
DOMAINS = {
    'gretel_style': (
        'buoy surveys', 'sluice inspections', 'reed harvests', 'dune readings', 'canopy scans',
        'culvert checks', 'retort trials', 'tidal measurements', 'levee patrols', 'slope surveys',
        'marsh censuses', 'harvest inspections', 'canal dredgings', 'quarry samples', 'aerial surveys',
        'casing tests', 'pressure trials', 'watershed counts', 'tannin batches', 'soil transects',
        'turbine readings', 'lock inspections', 'weir checks', 'nozzle tests', 'kiln firings',
        'nursery inspections', 'basalt samples', 'ferry inspections', 'trench surveys', 'dock censuses',
        'slab tests', 'calibration checks', 'antenna surveys', 'thermal readings', 'aquifer checks',
        'spindle trials', 'meadow censuses', 'pipeline surveys', 'silt inspections', 'rivet tests',
        'sediment assays', 'clearing scans',
    ),
    'shop_style': (
        'map shipments', 'loom purchases', 'kettle returns', 'stencil sales', 'chess rentals',
        'hamper deliveries', 'buckle sales', 'radio repairs', 'flask orders', 'quill shipments',
        'crate rentals', 'telescope sales', 'easel returns', 'pendant orders', 'apron sales',
        'ribbon shipments', 'lantern purchases', 'ceramic returns', 'caddy rentals', 'mug deliveries',
        'visor orders', 'jug purchases', 'leash returns', 'comet telescope orders', 'vinyl sales',
        'anvil rentals', 'plaque deliveries', 'gong orders', 'token sales', 'notebook returns',
        'ladle purchases', 'curtain rentals', 'pouch shipments', 'tap orders', 'badge returns',
        'fiddle bookings', 'fountain sales', 'chart deliveries', 'frame returns', 'wax orders',
        'bead purchases', 'ink deliveries',
    ),
}
FAMILY_MEMBERS = 4


def population(index, variant):
    """Give both fixtures differences at boundaries, joins, and counting grain."""
    rng = Random(106019 + 57 * index + 11 * variant)
    start = date(2029 + index % 3, 3 + index % 5, 10 + index % 4)
    # Row and group sizes are deliberately different. One owner has no events.
    records = [
        (i, 5 + 2 * i + rng.randrange(2), (start + timedelta(days=offset)).isoformat(),
         region, status, owner)
        for i, (offset, region, status, owner) in enumerate((
            (-3, 'north', 'closed', 2), (-1, 'south', 'open', 1),
            (0, 'north', 'closed', 1), (0, 'south', 'open', 2),
            (1, 'north', 'open', 3), (2, 'north', 'closed', 1),
            (3, 'east', 'closed', 2), (4, 'south', 'closed', 3),
            (5, 'north', 'open', 1), (6, 'east', 'open', 4),
        ), 1)
    ]
    if variant:
        # Change counts as well as values, while preserving all contrasts.
        records.append((11, 29, (start + timedelta(days=9)).isoformat(), 'south', 'closed', 2))
    rng.shuffle(records)
    return start, records


def describe(skill, table, owners, label, rows, start, columns, wording):
    """Yield four closely related requests, each with SQL and its own oracle."""
    key, metric, day, area, state, owner = columns
    src = f' FROM {table}'
    c = 'closed'
    closed = [r for r in rows if r[4] == c]
    north = [r for r in rows if r[3] == 'north']
    scalar = lambda value: [(value,)]
    groups = defaultdict(list)
    for row in rows:
        groups[row[3]].append(row)
    if skill == 'ranking':
        if wording:
            word = lambda n, direction: f'Sort {label} {direction} by {metric}, returning the ID and {metric}' + (f' for the first {n} rows.' if n else ' for every row.')
        else:
            word = lambda n, direction: f'Give the ID and {metric} for the {n or "full list of"} {label}, ordered by {metric} {direction}.'
        for num, reverse in ((5, True), (3, True), (5, False), (0, True)):
            direction = 'DESC' if reverse else 'ASC'
            ordered = sorted(rows, key=lambda r: r[1], reverse=reverse)
            yield (word(num, 'descending' if reverse else 'ascending'),
                   f'SELECT {key}, {metric}{src} ORDER BY {metric} {direction}, {key} ASC' + (f' LIMIT {num}' if num else ''),
                   [(r[0], r[1]) for r in (ordered[:num] if num else ordered)])
        yield f'How many {label} have {metric} above 18?', f'SELECT COUNT(*){src} WHERE {metric} > 18', scalar(sum(r[1] > 18 for r in rows))
    elif skill == 'dates':
        lower = start.isoformat()
        upper = (start + timedelta(days=3)).isoformat()
        for lo, hi, phrase in (
            ('>=', '<=', f'on or after {lower} through {upper} inclusive'),
            ('>=', '<', f'on or after {lower} but strictly before {upper}'),
            ('>', '<', f'strictly after {lower} and strictly before {upper}'),
        ):
            predicate = lambda d: (d >= lower if lo == '>=' else d > lower) and (d <= upper if hi == '<=' else d < upper)
            question = (f'Tally {label} dated {phrase}.' if wording else f'How many {label} occurred {phrase}?')
            yield question, f"SELECT COUNT(*){src} WHERE {day} {lo} '{lower}' AND {day} {hi} '{upper}'", scalar(sum(predicate(r[2]) for r in rows))
        yield f'Give one count for {label} across the entire date range, including every day.', f'SELECT COUNT(*){src}', scalar(len(rows))
    elif skill == 'predicates':
        for clause, subset, phrase in (
            (f" WHERE {area} = 'north' AND {state} = '{c}'", [r for r in north if r[4] == c], 'both northern and closed'),
            (f" WHERE {area} = 'north'", north, 'northern records of every status'),
            (f" WHERE {state} = '{c}'", closed, 'closed records in any region'),
            ('', rows, 'every record, without a region or status restriction'),
        ):
            question = (f'Return the sum of {metric} for {phrase} among {label}.' if wording else f'What is the total {metric} for {label}, counting {phrase}?')
            yield question, f'SELECT SUM({metric}){src}{clause}', scalar(sum(r[1] for r in subset))
    elif skill == 'joins':
        matches = defaultdict(list)
        for row in rows:
            matches[row[5]].append(row)
        for all_owners, only_closed in ((False, False), (True, False), (False, True), (True, True)):
            join = 'LEFT JOIN' if all_owners else 'JOIN'
            scoped = f" AND e.{state} = '{c}'" if only_closed else ''
            activity = 'closed entries' if only_closed else 'entries of any status'
            scope = 'every account including those with zero matches' if all_owners else 'only accounts with at least one match'
            question = f'For {label}, list account ID and the count of {activity} for {scope}.'
            if wording:
                question = f'Tally {activity} per account for {label}. Show account IDs and counts for {scope}.'
            counts = [(i, sum(not only_closed or r[4] == c for r in matches[i])) for i in range(1, 6)]
            sql = f'SELECT a.{owner}, COUNT(e.{key}) FROM {owners} AS a {join} {table} AS e ON a.{owner} = e.{owner}{scoped} GROUP BY a.{owner}'
            yield question, sql, [r for r in counts if all_owners or r[1]]
    elif skill == 'count_grain':
        for unique, only_closed in ((False, False), (True, False), (False, True), (True, True)):
            expr = f'COUNT(DISTINCT {owner})' if unique else 'COUNT(*)'
            subset = closed if only_closed else rows
            noun = 'distinct accounts' if unique else 'individual entries'
            status = 'among closed records' if only_closed else 'across all statuses'
            clause = f" WHERE {state} = '{c}'" if only_closed else ''
            question = f'For {label}, how many {noun} are there {status}?'
            if wording:
                question = f'Among {label} {status}, give one count of {noun}.'
            count = len({r[5] for r in subset}) if unique else len(subset)
            yield question, f'SELECT {expr}{src}{clause}', scalar(count)
    elif skill == 'grouping':
        total = sum(r[1] for r in rows)
        for grouped, average in ((True, False), (False, False), (True, True), (False, True)):
            expr = f'ROUND(AVG({metric}), 2)' if average else f'SUM({metric})'
            projection = f'{area}, {expr}' if grouped else expr
            scope = f'separately for each {area}' if grouped else 'for the whole table as a single value'
            action = 'average rounded to two decimal places' if average else 'total'
            question = f'For {label}, compute the {action} {metric} {scope}.'
            if wording:
                question = f'Report the {action} of {metric} in {label}, {scope}.'
            def count(seq):
                amount = sum(r[1] for r in seq)
                return float((Decimal(amount)/len(seq)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)) if average else amount
            expected = sorted((g, count(s)) for g, s in groups.items()) if grouped else scalar(count(rows) if average else total)
            yield question, f'SELECT {projection}{src}' + (f' GROUP BY {area}' if grouped else ''), expected
    elif skill == 'where_having':
        # An individual metric threshold and a minimum group total have
        # different meanings even with the same number in the question.
        row_cutoff = 16
        group_cutoff = 45
        for row_filter, group_filter in ((True, False), (False, True), (True, True), (False, False)):
            sql = f'SELECT {area}, SUM({metric}){src}'
            sql += (f' WHERE {metric} > {row_cutoff}' if row_filter else '') + f' GROUP BY {area}'
            sql += f' HAVING SUM({metric}) > {group_cutoff}' if group_filter else ''
            where = (f'Use only individual records with {metric} above {row_cutoff}. ' if row_filter else 'Use individual records of every value. ')
            having = (f'Show only regions whose resulting total is above {group_cutoff}.' if group_filter else 'Keep every region that has records included in the calculation.')
            q = f'For {label}, return the region and its total {metric}. {where}{having}'
            expected = []
            for g, seq in groups.items():
                values = [r[1] for r in seq if not row_filter or r[1] > row_cutoff]
                if values and (not group_filter or sum(values) > group_cutoff):
                    expected.append((g, sum(values)))
            yield q, sql, sorted(expected)
    else:
        raise ValueError(f'Unknown contrast decision {skill}')


def build_families():
    """Reserve whole domains for development and share a schema within each family."""
    for source_index, (style, names) in enumerate(DOMAINS.items()):
        for index, label in enumerate(names):
            skill = SKILLS[index % len(SKILLS)]
            split = 'development' if index // len(SKILLS) >= 4 else 'train'
            table = label.replace(' ', '_')
            owners = table + '_accounts'
            cols = (
                ('entry_id','charge','recorded_on','region','status','account_id'),
                ('record_id','amount','event_date','district','record_status','account_key'),
                ('line_id','value','logged_on','zone','stage','client_id'),
            )[(index + source_index) % 3]
            key, metric, day, area, state, owner = cols
            types = ('INT PRIMARY KEY','INT','DATE','VARCHAR(12)','VARCHAR(12)','INT')
            fields = ', '.join(f'{col} {kind}' for col,kind in zip(cols,types,strict=True))
            ddl = f'CREATE TABLE {table} ({fields});'
            if skill == 'joins':
                ddl += f'\nCREATE TABLE {owners} ({owner} INT PRIMARY KEY);'
            copies = []
            for variant in range(2):
                start, data = population(index + source_index * 100, variant)
                if skill == 'predicates':
                    data = [(r[0], r[1] + 100*(r[3]=='north'), *r[2:]) for r in data]
                if skill == 'where_having':
                    amounts = (3, 2, 8, 11, 10, 18, 22, 19, 35, 28, 9)
                    data = [(r[0], amounts[r[0]-1] + variant, *r[2:]) for r in data]
                inserts = [fixture_insert(table,data)]
                if skill == 'joins':
                    inserts.append(fixture_insert(owners,[(i,) for i in range(1,6)]))
                tasks = describe(skill, table, owners, label, data, start, cols, split == 'development' or index % 2)
                copies.append([dict(question=q, reference_sql=sql, expected=expected,
                                    fixture_inserts=inserts) for q,sql,expected in tasks])
            if len(copies[0]) != FAMILY_MEMBERS + (skill == 'ranking'):
                raise ValueError('Every contrast family needs four members')
            for i, (a, b) in enumerate(zip(*copies,strict=True)):
                if (a['question'],a['reference_sql']) != (b['question'],b['reference_sql']):
                    raise ValueError('Fixture variants changed the question')
                meta = dict(example_id=f'contrast-rpo:{table}:{i}', domain=table, style=style, family=skill,
                            family_id=table, bucket='contrast', split=split, verifier_split='train',
                            fixture='contrast-rpo:'+table, database_id='contrast-rpo:'+table,
                            mysql_schema=ddl, rl_eligible=False)
                yield dict(meta, **a), dict(meta, **b, example_alt=True) | {'example_id':meta['example_id']+':alt'}
