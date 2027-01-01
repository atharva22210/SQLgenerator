"""Build counterfactual candidates with an independent answer for each fixture."""

from collections import Counter
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

from RL.balanced_opd.build import fixture_insert
from RL.balanced_opd.dataset import Encoder, jsonl, prompt_ids, user_messages
from RL.full_cycle.plan import BUDGETS, cycle_plan
from RL.preference_sql.build import audit_pairs, official_rows
from RL.preference_sql.contrast.build import check_families, filter_conflicts
from RL.preference_sql.contrast.cases import DOMAINS, SKILLS
from RL.preference_sql.localized.pairs import common_prefix
from .settings import LOCAL, PAYLOAD, SEED

COLUMNS = (
    ('entry_id', 'amount', 'logged_on', 'region', 'status', 'account_id'),
    ('record_id', 'charge', 'event_date', 'district', 'phase', 'client_id'),
    ('line_id', 'value', 'recorded_on', 'zone', 'state', 'member_id'),
    ('ref_id', 'units', 'activity_date', 'area', 'stage', 'owner_id'),
    ('event_id', 'cost', 'entry_date', 'sector', 'condition_code', 'profile_id'),
)
SCOPES = ('daily', 'regional', 'contract', 'scheduled', 'remote', 'quarterly', 'wholesale', 'field',
          'partner', 'service', 'routine', 'seasonal', 'network', 'district', 'branch', 'central',
          'local', 'direct', 'standard', 'special', 'internal', 'annual', 'active', 'reserve',
          'commercial', 'archived', 'public', 'coastal', 'rural', 'urban', 'west', 'east')
FAMILIES_PER_CELL = 112


def descriptions(skill, table, labels, rows, start, names, variation, status_labels, regions):
    """Return related requests, checked SQL, and Python answers for a family."""
    key, metric, day, area, state, owner = names
    label, owner_label = labels
    owner_table = table + '_accounts'
    closed, opened = status_labels
    north, south, _ = regions
    base = f' FROM {table}'
    total = lambda seq: sum(r[1] for r in seq)
    verb = ('Find', 'Report', 'Show', 'Return', 'Calculate', 'List')[variation % 6]
    mask = ('during the whole period', 'with all dates included', 'without a date restriction')[variation % 3]
    n = 2 + (variation % 3)
    amount = 10 + variation % 8
    active = lambda row: row[4] == closed
    northern = lambda row: row[3] == north
    participants = range(1, 6)

    if skill == 'ranking':
        project = ((key, metric), (metric,), (metric, key))[variation % 3]
        visible = ', '.join(project)
        values = lambda rs: [tuple(r[(key, metric).index(col)] for col in project) for r in rs]
        for i, (reverse, limit) in enumerate(((True, n), (False, n), (True, n + 1), (True, None))):
            ranked = sorted(rows, key=lambda r: (-r[1] if reverse else r[1], r[0]))
            direction = 'DESC' if reverse else 'ASC'
            tie = f', {key} ASC' if key in project else ''
            sql = f'SELECT {visible}{base} ORDER BY {metric} {direction}{tie}'
            if limit:
                sql += f' LIMIT {limit}'
            if limit and variation % 2:
                request = f'{verb} {visible} for the {limit} {label} with the {"greatest" if reverse else "smallest"} {metric}, in that order.'
            else:
                scope = f'the first {limit}' if limit else 'every one'
                request = f'For {scope} of the {label}, {verb.lower()} {visible} after sorting by {metric} {"high to low" if reverse else "low to high"}.'
            if tie:
                request += f' Use {key} ascending to break ties.'
            yield request, sql, values(ranked[:limit])
        yield (f'{verb} the number of {label} whose {metric} exceeds {amount}.',
               f'SELECT COUNT(*){base} WHERE {metric} > {amount}',
               [(sum(r[1] > amount for r in rows),)])
    elif skill == 'dates':
        end = start + timedelta(days=3)
        lo, hi = start.isoformat(), end.isoformat()
        for inf, sup, phrase in (
            (True, True, f'from {lo} through {hi}, including both dates'),
            (True, False, f'beginning {lo} and ending before {hi}'),
            (False, False, f'after {lo} and before {hi}, excluding both dates'),
            (None, None, mask),
        ):
            selected = rows if inf is None else [
                r for r in rows if (r[2] >= lo if inf else r[2] > lo) and (r[2] <= hi if sup else r[2] < hi)]
            count = variation % 3 != 0
            agg = 'COUNT(*)' if count else f'SUM({metric})'
            scope = 'a record count' if count else f'the total {metric}'
            clause = ('' if inf is None else
                      f" WHERE {day} {'>=' if inf else '>'} '{lo}' AND {day} {'<=' if sup else '<'} '{hi}'")
            yield f'{verb} {scope} for {label} {phrase}.', f'SELECT {agg}{base}{clause}', [(len(selected) if count else total(selected),)]
    elif skill == 'predicates':
        variants = (
            (f" WHERE {area} = '{north}' AND {state} = '{closed}'", lambda r: northern(r) and active(r),
             f'{closed} entries from {north} only'),
            (f" WHERE {area} = '{north}'", northern, f'all entries from {north}, whatever their {state}'),
            (f" WHERE {state} = '{closed}'", active, f'{closed} entries across all values of {area}'),
            ('', lambda r: True, f'all entries, without excluding any {area} or {state}'),
            (f" WHERE {area} = '{north}' OR {state} = '{closed}'", lambda r: northern(r) or active(r),
             f'entries that are from {north}, are {closed}, or meet both conditions'),
        )
        for clause, predicate, scope in variants:
            selected = [r for r in rows if predicate(r)]
            if variation % 3:
                yield f'For {label}, {verb.lower()} total {metric} over {scope}.', f'SELECT SUM({metric}){base}{clause}', [(total(selected),)]
            else:
                yield f'{verb} one count of {label}, using {scope}.', f'SELECT COUNT(*){base}{clause}', [(len(selected),)]
    elif skill == 'joins':
        for all_owners, only_closed in ((False, False), (True, False), (False, True), (True, True)):
            join = 'LEFT JOIN' if all_owners else 'JOIN'
            extra = f" AND e.{state} = '{closed}'" if only_closed else ''
            clause = f' FROM {owner_table} AS a {join} {table} AS e ON a.{owner} = e.{owner}{extra}'
            scope = (f'all {owner_label}, even those with no matching event' if all_owners
                     else f'{owner_label} with one or more matching events')
            status = f'{closed} events only' if only_closed else 'events of every status'
            results = [(i, sum(r[5] == i and (not only_closed or active(r)) for r in rows)) for i in participants]
            sql = f'SELECT a.{owner}, COUNT(e.{key}){clause} GROUP BY a.{owner}'
            question = f'{verb} {owner} and the number of {label} per account for {scope}. Count {status}.'
            yield question, sql, [r for r in results if all_owners or r[1]]
    elif skill == 'count_grain':
        for distinct, only_closed in ((False, False), (True, False), (False, True), (True, True)):
            selected = [r for r in rows if not only_closed or active(r)]
            clause = f" WHERE {state} = '{closed}'" if only_closed else ''
            expr = f'COUNT(DISTINCT {owner})' if distinct else 'COUNT(*)'
            target = f'unique {owner_label}' if distinct else 'individual records'
            scope = f'for {closed} events' if only_closed else 'regardless of event status'
            yield f'In {label}, {verb.lower()} the count of {target} {scope}.', f'SELECT {expr}{base}{clause}', [
                (len({r[5] for r in selected}) if distinct else len(selected),)]
    elif skill == 'grouping':
        # Leave labels out of the projection so moving between grouped and
        # global totals is one SQL edit. Use ordered group values only where
        # the question explicitly asks for sorting.
        for col, text in ((area, f'one value per {area}'), (state, f'one value per {state}'),
                          (owner, f'one value per {owner}'), (None, 'one value for the entire table')):
            groups = {r[names.index(col)] for r in rows} if col else {None}
            project = 'COUNT(*)' if variation % 2 else f'SUM({metric})'
            request = 'entry count' if variation % 2 else f'total {metric}'
            results = []
            for group in groups:
                selected = [r for r in rows if col is None or r[names.index(col)] == group]
                results.append((len(selected) if variation % 2 else total(selected),))
            sql = f'SELECT {project}{base}' + (f' GROUP BY {col}' if col else '')
            yield f'{verb} the {request} for {label}, with {text}. Return only the computed values, without labels.', sql, sorted(results)
    elif skill == 'where_having':
        individual, grouped = 15 + variation % 3, 45 + variation % 5
        for row_filter, group_filter in ((True, False), (False, True), (True, True), (False, False)):
            sql = f'SELECT {area}, SUM({metric}){base}'
            sql += (f' WHERE {metric} > {individual}' if row_filter else '') + f' GROUP BY {area}'
            sql += f' HAVING SUM({metric}) > {grouped}' if group_filter else ''
            rows_text = f'Include records whose {metric} exceeds {individual}.' if row_filter else 'Include records of every value.'
            group_text = f'Keep {area} values with totals over {grouped}.' if group_filter else f'Keep every {area} that has included records.'
            result = []
            for group in regions:
                chosen = [r for r in rows if r[3] == group and (not row_filter or r[1] > individual)]
                if chosen and (not group_filter or total(chosen) > grouped):
                    result.append((group, total(chosen)))
            yield f'{verb} each {area} and the summed {metric} for {label}. {rows_text} {group_text}', sql, sorted(result)


def family(style, skill, variation):
    """Build two independently populated versions of one compact business schema."""
    source = int(style == 'shop_style')
    sidx = SKILLS.index(skill)
    noun = DOMAINS[style][(variation + sidx * 7) % len(DOMAINS[style])]
    scope = SCOPES[(variation // 4 + sidx * 3) % len(SCOPES)]
    season = ('spring', 'summer', 'autumn', 'winter')[variation % 4]
    table = f'{scope}_{season}_{noun.replace(" ", "_")}'
    label, owner_label = f'{scope} {season} {noun}', ('customers' if source else 'accounts')
    names = COLUMNS[(source + variation + sidx) % len(COLUMNS)]
    key, metric, day, area, state, owner = names
    types = ('INT PRIMARY KEY', 'INT NOT NULL', 'DATE NOT NULL', 'VARCHAR(20)', 'VARCHAR(20)', 'INT')
    ddl = 'CREATE TABLE ' + table + ' (' + ', '.join(' '.join(x) for x in zip(names, types)) + ');'
    if skill == 'joins':
        ddl += f'\nCREATE TABLE {table}_accounts ({owner} INT PRIMARY KEY);'
    start = date(2028 + variation % 5, 1 + variation % 12, 9 + (variation // 9) % 6)
    status = (('closed','open'), ('paid','pending'), ('complete','queued'), ('settled','active'))[(variation // 3 + source) % 4]
    regions = (('north','south','east'), ('central','coastal','inland'), ('metro','rural','suburban'),
               ('local','remote','regional'))[(variation + source) % 4]
    pattern = (
        (-3, 0, 0, 2), (-1, 1, 1, 1), (0, 0, 0, 1), (0, 1, 1, 2),
        (1, 0, 1, 3), (2, 0, 0, 1), (3, 2, 0, 2), (4, 1, 0, 3),
        (5, 0, 1, 1), (6, 2, 1, 4), (9, 1, 0, 2),
    )
    baseline = (3, 2, 8, 11, 10, 18, 22, 19, 35, 28, 9)
    datasets = []
    for variant in (0, 1):
        rng = Random(SEED + source * 100_000 + sidx * 5000 + variation * 3 + variant)
        values = list(range(5, 45, 3))
        rng.shuffle(values)
        if skill == 'where_having':
            values = [v + variant for v in baseline]
        rows = [(i, values[i - 1], (start + timedelta(days=delta)).isoformat(), regions[r], status[z], who)
                for i, (delta, r, z, who) in enumerate(pattern[:10+variant], 1)]
        if skill == 'predicates':
            # Count variants also need unequal sets for the region-only and
            # status-only conditions, independently on both fixtures.
            a,b,c,d,_,f = rows[1]
            rows[1]=(a,b,c,d,status[0],f)
        if skill == 'grouping':
            # Deliberately separate each grouping key's sums and row counts.
            rows[2] = (*rows[2][:4], status[1], 2)
        inserts = [fixture_insert(table, rows)]
        if skill == 'joins':
            inserts += [fixture_insert(table+'_accounts', [(i,) for i in range(1,6)])]
        tasks = list(descriptions(skill, table, (label, owner_label), rows, start, names, variation, status, regions))
        datasets.append((inserts, tasks))
    family_id = f'scale:{style}:{skill}:{variation}'
    for i, (a, b) in enumerate(zip(datasets[0][1], datasets[1][1], strict=True)):
        if a[:2] != b[:2]:
            raise ValueError('Fixture changed a question or reference')
        example = family_id + f':{i}'
        meta = dict(example_id=example, family_id=family_id, family=skill, style=style, domain=table,
                    database_id=family_id, fixture=family_id, bucket='contrast', split='train',
                    verifier_split='train', mysql_schema=ddl, rl_eligible=False)
        row, twin = [dict(meta, question=task[0], reference_sql=task[1], expected=task[2], fixture_inserts=inserts)
                     for task, (inserts, _) in zip((a, b), datasets, strict=True)]
        twin.update(example_id=example + ':alt', example_alt=True)
        yield row, twin


def anchor(reference, neighbors, tokenizer):
    """Reuse only SQL tokens that both correct and counterfactual branches share."""
    prefix = '<sql>\n'
    ids = tokenizer.encode(prefix + reference + '\n</sql>',add_special_tokens=False).ids
    lengths = [common_prefix(ids, tokenizer.encode(prefix + item + '\n</sql>',add_special_tokens=False).ids)
               for item in neighbors if item != reference]
    text = tokenizer.decode(ids[:max(lengths, default=0)],skip_special_tokens=False)
    return text[len(prefix):] if text.startswith(prefix) else ''


def build():
    """Write the screened candidate families and hash their held-out inputs."""
    frozen = Path('/private/tmp/sqlgen-final-business')
    train, held = [jsonl(frozen/'results'/'frozen'/(split+'.jsonl')) for split in ('train','validation')]
    archive = json.loads(Path('/private/tmp/sqlgen-contrast-rpo/candidates.json').read_text())
    old_dev = [r for r in archive['rows'] if r['split']=='development']
    official = list(official_rows([frozen/'shop-official-validation.jsonl', frozen/'shop-official-test.jsonl']))
    encoder = Encoder('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    protected = train + held + old_dev + official
    all_families = []
    dropped = Counter()
    tables = set()
    for style in DOMAINS:
        for skill in SKILLS:
            for i in range(FAMILIES_PER_CELL):
                group = list(family(style,skill,i))
                ddl = group[0][0]['mysql_schema']
                if ddl in tables:
                    dropped['duplicate_schema']+=1
                    continue
                tables.add(ddl)
                try:
                    check_families([row for pair in group for row in pair])
                except ValueError:
                    dropped[skill]+=1
                    continue
                all_families.extend(group)
    retained, clashes = filter_conflicts(all_families, protected)
    rows, alternates, prompts = [], [], []
    refs = {}
    for row, _ in retained:
        refs.setdefault(row['family_id'],[]).append(row['reference_sql'])
    for row, twin in retained:
        index, member = map(int,row['example_id'].split(':')[-2:])
        budget = BUDGETS[(index + member) % len(BUDGETS)]
        ids = prompt_ids(encoder,user_messages(row,budget))
        row.update(prompt_ids=ids,schema_fingerprint=sha256(row['mysql_schema'].encode()).hexdigest())
        selected_anchor = anchor(row['reference_sql'], refs[row['family_id']], encoder.tokenizer)
        if len(ids)>512 or re.search(r'[\x00-\x08]',selected_anchor):
            raise ValueError('Invalid compact training prompt')
        wave = 0 if index < 64 else 1
        prompts.append(dict(example=row['example_id'],budget=budget,source=row['style'],seed=SEED+len(rows),
                            ids=ids,sql_anchor=selected_anchor,wave=wave))
        rows.append(row)
        alternates.append(twin)
    overlap = audit_pairs(rows,protected,encoder)
    coverage = Counter('/'.join((r['style'],r['family'],p['budget'],str(p['wave'])))
                       for r,p in zip(rows,prompts,strict=True))
    audit = dict(overlap=overlap,dropped_oracle_families=dict(dropped),dropped_overlap_families=clashes,
                 candidate_counts=dict(sorted(coverage.items())),fixture_pairs=len(refs))
    payload=dict(rows=rows,alternates=alternates,prompts=prompts,audit=audit,rl_digest=cycle_plan(train,held)['digest'],
                 validation_sha=archive['validation_sha'])
    LOCAL.mkdir(parents=True,exist_ok=True)
    PAYLOAD.write_text(json.dumps(payload,separators=(',', ':'))+'\n')
    print('CANDIDATES',len(rows),'FAMILIES',len(refs),'DROPPED',dict(dropped),'OVERLAP_FAMILIES',clashes,flush=True)
    for wave in (0,1):
        print('WAVE',wave,dict(Counter(row['family'] for row,p in zip(rows,prompts,strict=True) if p['wave']==wave)))


if __name__ == '__main__':
    build()
