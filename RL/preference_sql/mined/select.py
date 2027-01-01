"""Select authentic, verified failure pairs and stable positives without using holdout outputs."""
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

import sqlglot
from sqlglot import exp
from tokenizers import Tokenizer

from RL.preference_sql.build import shape
from RL.full_cycle.plan import CAPS
from .settings import SEED

ROOT=Path('/private/tmp/sqlgen-mined-preference')
STYLES=('gretel_style','shop_style')
FILTERS=('add_filter','remove_filter','replace_filter')
SQL=re.compile(r'<sql>(.*?)</sql>',re.S)
THINK=re.compile(r'<think>(.*?)</think>',re.S)


def pack(tok,case,group,answer,authored):
    """Keep the sampled negative bytes and give both answers one verified left context."""
    ids=answer['ids']
    if not ids or ids[-1]!=0 or answer['truncated']:
        return None
    text=tok.decode(ids[:-1],skip_special_tokens=False)
    found=list(SQL.finditer(text))
    if len(found)!=1:
        return None
    match=found[0]
    body=match[1]
    edge=match.start(1)+len(body)-len(body.lstrip())
    prefix=text[:edge]
    decoded=tok.encode(text,add_special_tokens=False)
    if decoded.ids!=ids[:-1]:
        return None
    start=next(i for i,(_,end) in enumerate(decoded.offsets) if end>edge)
    budget=group['budget']
    person=dict(example_id=case['example_id'],style=case['style'],family=case['family'],budget=budget,
                prompt_ids=case['prompt_variants'][budget]['prompt_ids'],domain=case['domain'],
                rank_source=[group['budget'],answer['draw']])
    if not authored:
        if not answer['formatted'] or not answer['adherent']:
            return None
        return dict(person,role='retention',chosen_ids=ids,chosen_start=start,chosen_sql=body.strip())
    if budget!='zero':
        reasoning=THINK.search(prefix)
        if not reasoning or not answer['adherent']:
            return None
        # Conservative automatic acceptance for neutral model-generated
        # context only. Route statements of any concrete filter, column,
        # aggregate or join decision to a real zero-budget failure instead.
        if re.search(r'\d|[\x27"`]|\b(?:from|where|join|order|distinct|count|sum|min|max|average|group|all|only|without|exclude|previous|last|none|not|column|table)\b',reasoning[1],re.I):
            return None
    elif THINK.search(prefix):
        return None
    chosen=tok.encode(prefix+case['reference_sql']+'\n</sql>',add_special_tokens=False)
    pos=next(i for i,(_,end) in enumerate(chosen.offsets) if end>edge)
    prompt=person['prompt_ids']
    if (decoded.ids[:start]!=chosen.ids[:pos] or len(chosen.ids)+1>CAPS[budget]
        or len(prompt)+len(chosen.ids)+1>4096 or body.strip()==case['reference_sql'].strip()):
        return None
    return dict(person,role='repair',chosen_ids=chosen.ids+[0],chosen_start=pos,rejected_ids=ids,
                rejected_start=start,chosen_sql=case['reference_sql'],rejected_sql=body.strip(),
                wrong_reason=answer['reason'],fixture_rewards=answer['fixture_rewards'])


def terms(expr):
    if expr is None:
        return []
    expr=expr.unnest()
    if isinstance(expr,exp.And):
        return terms(expr.left)+terms(expr.right)
    if isinstance(expr,exp.Between):
        return [exp.GTE(this=expr.this.copy(),expression=expr.args['low'].copy()),
                exp.LTE(this=expr.this.copy(),expression=expr.args['high'].copy())]
    return [expr]


def query_info(sql):
    t=sqlglot.parse_one(sql,read='mysql')
    if not isinstance(t,exp.Select):
        return None
    for column in t.find_all(exp.Column):
        if column.table:
            column.set('table',None)
    where=t.args.get('where')
    predicates=Counter(x.sql(dialect='mysql').casefold() for x in terms(where.this if where else None))
    aggregates=Counter(x.sql(dialect='mysql').casefold() for x in t.find_all(exp.AggFunc))
    tables={x.name.casefold() for x in t.find_all(exp.Table)}
    return dict(tables=tables,filters=predicates,metric=aggregates,group=bool(t.args.get('group')),projection=len(t.selects))


def classify(row):
    """Attach measured SQL directions, independent of the author’s family label."""
    try:
        a,b=map(query_info,(row['chosen_sql'],row['rejected_sql']))
    except (sqlglot.errors.SqlglotError,AttributeError,ValueError,RecursionError):
        return 'syntax',[]
    if a is None or b is None:
        return 'syntax',[]
    labels=[]
    if a['tables']!=b['tables']:
        labels.append('add_relationship' if a['tables']>b['tables'] else 'remove_relationship' if a['tables']<b['tables'] else 'replace_relationship')
    if a['group']!=b['group']:
        labels.append('add_grouping' if a['group'] else 'remove_grouping')
    if a['metric']!=b['metric']:
        labels.append('metric')
    if a['projection']!=b['projection']:
        labels.append('projection')
    d1=a['filters']-b['filters'];d2=b['filters']-a['filters']
    if d1 or d2:
        labels.append('replace_filter' if d1 and d2 else 'add_filter' if d1 else 'remove_filter')
    if row['wrong_reason'] in {'mysql_error_1054','mysql_error_1052'}:
        return 'grounding',labels
    if a['tables']==b['tables'] and any(x in FILTERS for x in labels):
        return next(x for x in labels if x in FILTERS),labels
    return (labels[0] if labels else 'other_semantic'),labels


def choose(pool,n,limits):
    """Round-robin observed errors, then cap repeated schemas and query shapes."""
    remaining=defaultdict(list)
    inventory=defaultdict(set)
    for row in pool:
        direction=next((k for k in FILTERS if k in row.get('observed_edits',[])),None)
        bucket=direction or row.get('primary',row['family'])
        remaining[bucket].append(row)
        if direction:
            inventory[direction].add(row['example_id'])
    floor=min((len(inventory[k]) for k in FILTERS),default=0)
    direction_cap=max(4,min(16,2*floor))
    by_domain=Counter(); by_shape=Counter(); by_direction=Counter(); chosen=[]; seen=set()
    for r in remaining.values():
        r.sort(key=lambda x:(x['budget']!='zero',x.get('edit_distance',0),x['random_order']))
    while len(chosen)<n:
        changed=False
        for family in sorted(remaining):
            while remaining[family]:
                row=remaining[family].pop(0)
                if (row['example_id'] in seen or by_domain[row['domain']]>=limits[0] or by_shape[row['shape']]>=limits[1]
                    or (family in FILTERS and by_direction[family]>=direction_cap)):
                    continue
                by_domain[row['domain']]+=1;by_shape[row['shape']]+=1;by_direction[family]+=1
                seen.add(row['example_id'])
                chosen.append(row);changed=True;break
            if len(chosen)==n:
                break
        if not changed:
            break
    return chosen



TARGETS={
    'gretel_style':(
        ('date_windows',4,{'date_window'}),('averages',7,{'metric'}),
        ('grouping_and_having',8,{'grouping','having','no_grouping'}),
        ('projection',7,{'projection','distinct_projection'}),
    ),
    'shop_style':(
        ('calendar_windows',8,{'date_window'}),('date_restraint',4,{'date_restraint'}),
        ('multi_table',7,{'join_needed','entity_grain','join_three','existence','relational_grouping'}),
        ('join_restraint',4,{'join_restraint'}),('grouping_and_metrics',6,{'grouping','metric','no_grouping'}),
    ),
}


def choose_repairs(pool,n,style, *, development=False):
    """Reserve real failures by skill and direction before filling the repair quota."""
    inventory=sorted(pool,key=lambda x:(x['budget']!='zero',x['edit_distance'],x['random_order']))
    chosen=[]; used=set(); domains=Counter(); shapes=Counter(); directions=Counter(); reasons=Counter()
    def direction(row):
        return next((k for k in FILTERS if k in row['observed_edits']),None)
    def extend(eligible,needed):
        for row in inventory:
            if len(chosen)>=n or needed<=0:
                break
            key=row['example_id']; d=direction(row)
            if (key in used or domains[row['domain']]>=8 or shapes[row['shape']]>=14 or
                (d and directions[d]>=14) or not eligible(row)):
                continue
            chosen.append(row); used.add(key)
            domains[row['domain']]+=1; shapes[row['shape']]+=1; reasons[row['primary']]+=1
            if d:
                directions[d]+=1
            needed-=1
    # Reserve the rarer deliberate skills while all their mined alternatives
    # are still available. Direction quotas then account for those rows.
    for _,needed,families in TARGETS[style]:
        quota=max(1,round(needed*.32)) if development else needed
        extend(lambda r:r['family'] in families,quota-sum(r['family'] in families for r in chosen))
    for key in FILTERS:
        extend(lambda r:direction(r)==key,(1 if development else 8)-directions[key])
    for key in ('syntax','grounding','metric','projection'):
        extend(lambda r:r['primary']==key,(1 if development else 6)-reasons[key])
    observed_types=sorted({r['primary'] for r in inventory})
    while len(chosen)<n:
        before=len(chosen)
        for key in observed_types:
            extend(lambda r:r['primary']==key,1)
        if len(chosen)==before:
            break
    return chosen


def load_round(raw,source):
    """Read one completed round with immutable candidate and shard identities."""
    cases=json.loads(raw)
    identity=sha256(raw).hexdigest()
    rows={r['example_id']:r for r in cases['rows']}
    mined=defaultdict(list)
    for lane in range(2):
        receipt=json.loads((source/'mining'/f'finished-{lane:02}.json').read_text())
        if receipt['sha256']!=identity:
            raise ValueError('Mined negatives belong to a different corpus')
        for stem,qty in [('lane','primary'),('zero','fallback')]:
            groups=[]
            for path in sorted((source/'mining').glob(f'{stem}-{lane:02}-*.json')):
                groups.extend(json.loads(path.read_text()))
            if len(groups)!=receipt[qty]:
                raise ValueError('Mining shards are incomplete')
            for group in groups:
                mined[group['example']].append(group)
    if set(mined)!=set(rows):
        raise ValueError('Mining is missing one or more candidate questions')
    return identity,rows,mined


def selection(root=ROOT):
    identity,rows,mined=load_round((root/'candidates.json').read_bytes(),root)
    extension=root/'retention-extension'
    extension_id=None
    anchor_ids=set()
    if (extension/'mining/finished-00.json').is_file():
        extension_id,anchors,extra=load_round((root/'anchors.json').read_bytes(),extension)
        anchor_ids=set(anchors)
        if set(rows)&anchor_ids:
            raise ValueError('Replay extension duplicated existing candidate IDs')
        rows.update(anchors)
        mined.update(extra)
    tok=Tokenizer.from_file('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    pool=defaultdict(list); dev=defaultdict(list)
    rng=Random(SEED)
    evidence=Counter()
    for eid,groups in mined.items():
        case=rows[eid];style=case['style']
        best=next((g for g in groups if sum(a['reward']==1 for a in g['answers'])>=6),None)
        selected=[]
        if best:
            for i,a in enumerate(best['answers']):
                a.update(draw=i)
                if a['reward']==1 and (result:=pack(tok,case,best,a,False)):
                    selected.append(result)
                    break
        if not selected and eid not in anchor_ids:
            repaired=defaultdict(list)
            for g in sorted(groups,key=lambda r:r['budget']!='zero'):
                for i,left in enumerate(g['answers']):
                    if not left['both_wrong']:
                        continue
                    ans=dict(left,draw=i)
                    candidate=pack(tok,case,g,ans,True)
                    if candidate is None:
                        continue
                    label,flags=classify(candidate)
                    similarity=SequenceMatcher(None,candidate['chosen_ids'][candidate['chosen_start']:],
                        candidate['rejected_ids'][candidate['rejected_start']:],autojunk=False).ratio()
                    candidate.update(primary=label,observed_edits=flags,edit_distance=1-similarity)
                    repaired[label].append(candidate)
            if repaired:
                # Pick the strongest relevant real failure. Prefer a direct
                # correction over a degenerate long answer, preserving syntax examples.
                alternatives={}
                for items in repaired.values():
                    for item in items:
                        key=next((k for k in FILTERS if k in item['observed_edits']),item['primary'])
                        old=alternatives.get(key)
                        if old is None or item['edit_distance']<old['edit_distance']:
                            alternatives[key]=item
                selected.extend(alternatives.values())
        if not selected:
            evidence[f'{case["split"]}/{style}/unusable']+=1
            continue
        role=selected[0]['role']
        evidence[f'{case["split"]}/{style}/{role}']+=1
        for result in selected:
            result.update(shape=str(shape(case['reference_sql'])),random_order=rng.random(),reference_sql=case['reference_sql'])
            (pool if case['split']=='train' else dev)[style,role].append(result)
    repairs=min(80,*(len(choose_repairs(pool[s,'repair'],80,s)) for s in STYLES))
    retention=min(40,*(len(choose(pool[s,'retention'],40,(8,14))) for s in STYLES))
    selected=[]; development=[]
    for style in STYLES:
        selected.extend(choose_repairs(pool[style,'repair'],repairs,style))
        selected.extend(choose(pool[style,'retention'],retention,(8,14)))
        for kind in ('repair','retention'):
            dev_rows=choose_repairs(dev[style,kind],16,style,development=True) if kind=='repair' else choose(dev[style,kind],16,(8,5))
            for row in dev_rows:
                development.append(dict(example=row['example_id'],source=style,role=kind,budget=row['budget'],split='train',
                    ids=row['prompt_ids'],seed=SEED+40000+len(development)))
    counts={style:dict(Counter(r['primary'] for r in selected if r['style']==style and r['role']=='repair')) for style in STYLES}
    directions={style:dict(Counter(x for r in selected if r['style']==style and r['role']=='repair' for x in r['observed_edits'])) for style in STYLES}
    # These are practical minimums for a modest controlled pilot, not a claim
    # that any specific balance guarantees held-out transfer.
    issues=[]
    skill_coverage={}
    for style in STYLES:
        skill_coverage[style]={}
        for key,minimum,families in TARGETS[style]:
            actual=sum(r['style']==style and r['role']=='repair' and r['family'] in families for r in selected)
            skill_coverage[style][key]=actual
            if actual<minimum:
                issues.append(f'{style} has {actual} {key} repairs, needs {minimum}')
    if repairs<48 or retention<24:
        issues.append('Too few balanced verified repair or stable retention rows')
    for style in STYLES:
        for kind in FILTERS:
            if directions[style].get(kind,0)<4:
                issues.append(f'{style} has fewer than four {kind} corrections')
        if max(directions[style].get(k,0) for k in FILTERS)>2*max(1,min(directions[style].get(k,0) for k in FILTERS)):
            issues.append(f'{style} filter directions exceed a 2:1 imbalance')
        if any(sum(r['source']==style and r['role']==role for r in development)<8 for role in ('repair','retention')):
            issues.append(f'{style} has too little independent development coverage')
    audit=dict(candidate_sha256=identity,retention_extension_sha256=extension_id,
        extension_retention_counts=dict(Counter(r['style'] for r in selected if r['example_id'] in anchor_ids)),train_per_style=dict(repair=repairs,retention=retention),
        eligible=dict(evidence),primary_counts=counts,directions=directions,skill_coverage=skill_coverage,development=len(development),
        budgets=dict(Counter(r['budget'] for r in selected)),issues=issues)
    selected_ids={r['example_id'] for r in selected}
    if len(selected_ids)!=len(selected) or selected_ids&{r['example'] for r in development}:
        raise ValueError('Selection is not unique and split-disjoint')
    for r in selected:
        for key in ('shape','random_order','edit_distance'):
            r.pop(key,None)
    (root/'selection-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (root/'training-pool.json').write_text(json.dumps(dict(rows=selected,development=development,audit=audit),sort_keys=True)+'\n')
    print('MINED_SELECTION',json.dumps(audit),flush=True)


if __name__=='__main__':
    selection()
