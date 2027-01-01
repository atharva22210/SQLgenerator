"""Select a broad and reproducible 1,000-pair curriculum."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from random import Random

from RL.full_cycle.plan import BUDGETS
from RL.preference_sql.contrast.cases import SKILLS
from .settings import SEED, TARGET


def balance(candidates, target=TARGET):
    """Round-robin the semantic/source/budget cells and cap schema repetitions."""
    rng = Random(SEED)
    cells = defaultdict(list)
    for row in sorted(candidates, key=lambda r:r['example_id']):
        cells[row['family'],row['style'],row['budget']].append(row)
    for rows in cells.values():
        rng.shuffle(rows)
    family_use = Counter()
    skill_use = Counter()
    skill_dirs = Counter()
    style_use = Counter()
    budget_use = Counter()
    cell_use = Counter()
    output = []
    while len(output)<target:
        options = []
        for cell, rows in cells.items():
            skill, style, budget = cell
            viable = [row for row in rows if family_use[row['family_id']]<3]
            if not viable:
                continue
            def rank(row):
                direction = row['decision_direction']
                return (family_use[row['family_id']],skill_dirs[skill,direction],
                        row['sample_mode']!='free')
            best = min(viable,key=rank)
            priority=(skill_use[skill],style_use[style],budget_use[budget],cell_use[cell],rank(best),cell)
            options.append((priority,cell,best))
        if not options:
            break
        _,cell,row = min(options,key=lambda item:item[0])
        cells[cell].remove(row)
        skill,style,budget = cell
        skill_use[skill]+=1
        style_use[style]+=1
        budget_use[budget]+=1
        cell_use[cell]+=1
        family_use[row['family_id']]+=1
        skill_dirs[skill,row['decision_direction']]+=1
        output.append(row)
    return output


def decision_direction(row):
    """Distinguish restraint from added clauses and altered parameters."""
    import sqlglot
    from sqlglot import exp

    left,right = [sqlglot.parse_one(row[k+'_sql'],read='mysql') for k in ('rejected','chosen')]
    key = row['decision_component']
    for part in ('limit','where','group','having','distinct','joins'):
        a,b = bool(left.args.get(part)),bool(right.args.get(part))
        if a != b:
            return ('add_' if b else 'remove_')+part
    left_distinct = bool(left.find(exp.Distinct))
    right_distinct = bool(right.find(exp.Distinct))
    if left_distinct != right_distinct:
        return 'add_distinct' if right_distinct else 'remove_distinct'
    if key=='where':
        def predicates(tree):
            return 1+sum(isinstance(n,(exp.And,exp.Or)) for n in tree.args['where'].walk())
        a,b = predicates(left),predicates(right)
        if a!=b:
            return 'add_predicate' if b>a else 'remove_predicate'
    if key=='joins':
        a,b = [any(j.side=='LEFT' for j in tree.find_all(exp.Join)) for tree in (left,right)]
        if a!=b:
            return 'include_unmatched' if b else 'exclude_unmatched'
    return 'change_'+key


def selection(root, original, bundle, digest, through_wave):
    """Validate native receipts, expand the archived replay stream and freeze it."""
    planned = {p['example']:p for p in bundle['prompts'] if p['wave']<=through_wave}
    cases = {r['example_id']:r for r in bundle['rows'] if r['example_id'] in planned}
    candidates = {}
    seen = set()
    mining = Counter()
    for wave in range(through_wave+1):
        for part in sorted((root/f'wave-{wave}').glob('lane-*/part-*.json')):
            item = json.loads(part.read_text())
            if item['candidate_sha256']!=digest:
                raise ValueError('Mined shard was scored against a different fixture manifest')
            if seen.intersection(item['panel']) or not set(item['panel'])<=planned.keys():
                raise ValueError('Mined prompts are duplicated or outside their assigned wave')
            seen.update(item['panel'])
            mining.update(item['counts'])
            for row in item['pairs']:
                eid = row['example_id']
                p = planned[eid]
                original_case = cases[eid]
                if (eid not in item['panel'] or eid in candidates or p['ids']!=row['prompt_ids']
                        or p['budget']!=row['budget'] or row['family']!=original_case['family']
                        or row['native_proof']['chosen']!=[1,1]
                        or not row['rejected_ids'] or row['rejected_ids'][-1]!=0
                        or row['native_proof']['rejected'] not in ([0,0],[0,1],[1,0])):
                    raise ValueError(f'Bad mined pair or pair provenance for {eid}')
                candidates[eid]=dict(row,decision_direction=decision_direction(row))
    if seen!=planned.keys():
        raise ValueError('Mining has missing candidate prompts')
    selected = balance(candidates.values())
    skills = Counter(r['family'] for r in selected)
    styles = Counter(r['style'] for r in selected)
    budgets = Counter(r['budget'] for r in selected)
    audit = dict(candidate_sha256=digest,screened_questions=len(planned),eligible_pairs=len(candidates),
                 selected_pairs=len(selected),eligible_skills=dict(Counter(r['family'] for r in candidates.values())),
                 selected_skills=dict(skills),selected_styles=dict(styles),selected_budgets=dict(budgets),
                 selected_components=dict(Counter(r['decision_component'] for r in selected)),
                 selected_directions=dict(Counter(r['decision_direction'] for r in selected)),
                 selected_modes=dict(Counter(r['sample_mode'] for r in selected)),
                 selected_cells={'/'.join(key):v for key,v in
                                 sorted(Counter((r['family'],r['style'],r['budget']) for r in selected).items())},
                 schema_families=len({r['family_id'] for r in selected}),mining_counts=dict(mining),
                 source_candidate_audit=bundle['audit'])
    audit['launchable'] = (len(selected)==TARGET and all(skills[k]>=72 for k in SKILLS)
                           and min(styles.values(),default=0)>=420 and len(styles)==2
                           and all(budgets[b]>=155 for b in BUDGETS))
    replay = [r for r in original['rows'] if r['bucket']=='replay']
    old_pairs = len(original['rows'])-len(replay)
    count = round(len(replay)*len(selected)/old_pairs)
    rng = Random(SEED)
    anchors = []
    while len(anchors)<count:
        cycle = replay.copy()
        rng.shuffle(cycle)
        anchors.extend(cycle[:count-len(anchors)])
    audit.update(replay_contexts=len(replay),replay_draws=len(anchors),comparison_preference_pairs=old_pairs)
    return dict(rows=selected+anchors, audit=audit,development=original['development'])
