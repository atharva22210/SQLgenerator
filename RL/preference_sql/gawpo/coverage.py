"""Count changed SQL decisions, with the outermost edit taking precedence."""

from collections import Counter, defaultdict
from datetime import date
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import re

from sqlglot import exp
from sqlglot.errors import SqlglotError

from RL.preference_sql.build import schema_shape, shape
from RL.preference_sql.contrast.pairing import query_ast

CLAUSES = dict(where='WHERE', having='HAVING', joins='JOIN', group='GROUP BY',
               order='ORDER BY', limit='LIMIT', distinct='DISTINCT', qualify='QUALIFY',
               offset='OFFSET', with_='WITH')
COMPARISONS = {
    exp.EQ:'=', exp.NEQ:'<>', exp.GT:'>', exp.GTE:'>=', exp.LT:'<', exp.LTE:'<=',
    exp.Between:'BETWEEN', exp.In:'IN', exp.Is:'IS', exp.Like:'LIKE', exp.ILike:'ILIKE',
    exp.NullSafeEQ:'<=>', exp.NullSafeNEQ:'IS DISTINCT FROM',
}
LOGIC = {exp.And:'AND',exp.Or:'OR',exp.Not:'NOT'}
ARITHMETIC = {exp.Add:'+',exp.Sub:'-',exp.Mul:'*',exp.Div:'/',exp.Mod:'%',exp.Neg:'NEGATE'}
PREDICATES = ('where','having','on','qualify')
CLAUSE_TYPES = dict(where=exp.Where,having=exp.Having,joins=exp.Join,group=exp.Group,
                    order=exp.Order,limit=exp.Limit,distinct=exp.Distinct,qualify=exp.Qualify,
                    offset=exp.Offset,with_=exp.With)
PRIMARY = ('clause_keywords','comparison_operators','logical_operators','identifiers',
           'expressions_aggregations_joins','predicate_values','syntax','multiple_families')


def normalized(node):
    if isinstance(node,exp.Expression):
        return node.sql(dialect='mysql',normalize=True,comments=False)
    if isinstance(node,list):
        return tuple(map(normalized,node))
    return node


def length_distance(a,b):
    """Levenshtein edit distance over the exact scored model token IDs."""
    last = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current = [i]
        for j,y in enumerate(b,1):
            current.append(min(last[j]+1,current[-1]+1,last[j-1]+(x!=y)))
        last = current
    return last[-1]


def operator(node):
    cls = type(node)
    return COMPARISONS.get(cls) or LOGIC.get(cls) or ARITHMETIC.get(cls)


def direction(a,b):
    return 'add' if not a else 'remove' if not b else 'replace'


def event(family,subtype,old,new,context):
    return (family,subtype,str(old or ''),str(new or ''),context)


def literal_kind(node):
    if isinstance(node,exp.Null):
        return 'null'
    if isinstance(node,exp.Boolean):
        return 'boolean'
    text = str(node.this)
    if not node.is_string:
        return 'numeric'
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}',text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return 'string'
        return 'date'
    return 'string'


def join_kind(node):
    return ' '.join(word for word in (node.side,node.kind) if word).upper() or 'INNER'


def structural(old,new,context='query'):
    """Yield decisions from an AST diff without counting unchanged keywords.

    An inserted WHERE is an inclusion decision. Its new literal is not also
    treated as a wrong value replacement. Siblings can still contain several
    independent decisions, recorded separately rather than counted as pairs.
    """
    if normalized(old)==normalized(new):
        return
    if isinstance(old,list) or isinstance(new,list):
        a,b = old or [],new or []
        if not isinstance(a,list) or not isinstance(b,list):
            yield event('expressions_aggregations_joins','structural_expression',type(old).__name__,type(new).__name__,context)
            return
        matcher = SequenceMatcher(None,list(map(normalized,a)),list(map(normalized,b)),autojunk=False)
        for tag,i,j,k,l in matcher.get_opcodes():
            if tag=='equal':
                continue
            for offset in range(max(j-i,l-k)):
                x = a[i+offset] if i+offset<j else None
                y = b[k+offset] if k+offset<l else None
                yield from structural(x,y,context)
        return

    if old is None or new is None:
        node = new if old is None else old
        if context in CLAUSE_TYPES and isinstance(node,CLAUSE_TYPES[context]):
            label=CLAUSES[context]
            yield event('clause_keywords',f'{label}.{direction(old,new)}',
                        label if old else '',label if new else '',context)
        elif context=='on':
            yield event('expressions_aggregations_joins','join_condition.'+direction(old,new),
                        'ON' if old else '','ON' if new else '',context)
        elif context in ('group','order'):
            yield event('expressions_aggregations_joins',
                        ('grouping_key' if context=='group' else 'ordering_key')+'.'+direction(old,new),
                        normalized(old),normalized(new),context)
        elif isinstance(node,exp.Subquery):
            yield event('expressions_aggregations_joins','subquery.'+direction(old,new),
                        'SUBQUERY' if old else '','SUBQUERY' if new else '',context)
        else:
            yield event('expressions_aggregations_joins','expression.'+direction(old,new),
                        type(old).__name__ if old else '',type(new).__name__ if new else '',context)
        return

    if isinstance(old,exp.Alias) or isinstance(new,exp.Alias):
        # A changed label is incidental unless it is referenced elsewhere.
        yield from structural(old.unalias(),new.unalias(),context)
        return
    if isinstance(old,exp.Table) and isinstance(new,exp.Table):
        if old.name.casefold()!=new.name.casefold():
            yield event('identifiers','table',old.name,new.name,context)
        return
    if isinstance(old,exp.Column) and isinstance(new,exp.Column):
        if old.name.casefold()!=new.name.casefold() or old.table.casefold()!=new.table.casefold():
            subtype = 'join_key' if context=='on' else 'grouping_column' if context=='group' else 'ordering_column' if context=='order' else 'column'
            yield event('identifiers',subtype,normalized(old),normalized(new),context)
        return
    if isinstance(old,exp.Literal) and isinstance(new,exp.Literal):
        if context in PREDICATES:
            family,subtype = 'predicate_values',literal_kind(new)
        else:
            family,subtype = 'expressions_aggregations_joins','limit_value' if context=='limit' else 'expression_value'
        yield event(family,subtype,normalized(old),normalized(new),context)
        return
    if isinstance(old,(exp.Null,exp.Boolean)) and isinstance(new,(exp.Null,exp.Boolean,exp.Literal)):
        yield event('predicate_values','null_or_boolean',normalized(old),normalized(new),context)
        return
    if isinstance(old,exp.Ordered) and isinstance(new,exp.Ordered):
        if bool(old.args.get('desc'))!=bool(new.args.get('desc')):
            yield event('expressions_aggregations_joins','order_direction',
                        'DESC' if old.args.get('desc') else 'ASC','DESC' if new.args.get('desc') else 'ASC',context)
        yield from structural(old.this,new.this,'order')
        return
    if isinstance(old,exp.Join) and isinstance(new,exp.Join):
        if join_kind(old)!=join_kind(new):
            yield event('expressions_aggregations_joins','join_type',join_kind(old),join_kind(new),context)
        for name,where in (('this','joins'),('on','on')):
            yield from structural(old.args.get(name),new.args.get(name),where)
        return

    cls_a,cls_b = type(old),type(new)
    if cls_a!=cls_b:
        if cls_a in LOGIC or cls_b in LOGIC:
            label = operator(new) if cls_b in LOGIC else operator(old)
            yield event('logical_operators',label+'.'+direction(cls_a in LOGIC,cls_b in LOGIC),
                        operator(old) if cls_a in LOGIC else '',operator(new) if cls_b in LOGIC else '',context)
            return
        if cls_a in COMPARISONS and cls_b in COMPARISONS:
            yield event('comparison_operators','comparison',operator(old),operator(new),context)
            # A change from BETWEEN to >= introduces new argument structure.
            # Audit same-role operands only, preserving a clean operator count.
            for key in ('this','expression','low','high'):
                if key in old.args and key in new.args:
                    yield from structural(old.args[key],new.args[key],context)
            return
        if isinstance(old,exp.Distinct) or isinstance(new,exp.Distinct):
            yield event('clause_keywords','DISTINCT.'+direction(isinstance(old,exp.Distinct),isinstance(new,exp.Distinct)),
                        'DISTINCT' if isinstance(old,exp.Distinct) else '',
                        'DISTINCT' if isinstance(new,exp.Distinct) else '',context)
            return
        if isinstance(old,exp.AggFunc) or isinstance(new,exp.AggFunc):
            yield event('expressions_aggregations_joins','aggregation_function',
                        old.sql_name() if isinstance(old,exp.AggFunc) else '',
                        new.sql_name() if isinstance(new,exp.AggFunc) else '',context)
            return
        if cls_a in ARITHMETIC or cls_b in ARITHMETIC:
            yield event('expressions_aggregations_joins','arithmetic',operator(old),operator(new),context)
            return
        if isinstance(old,exp.Subquery) or isinstance(new,exp.Subquery):
            yield event('expressions_aggregations_joins','subquery',
                        'SUBQUERY' if isinstance(old,exp.Subquery) else '',
                        'SUBQUERY' if isinstance(new,exp.Subquery) else '',context)
            return
        yield event('expressions_aggregations_joins','structural_expression',
                    cls_a.__name__,cls_b.__name__,context)
        return
    if not isinstance(old,exp.Expression):
        return
    for name in sorted(old.args.keys()|new.args.keys()):
        if name in ('alias','comments','quoted','db','catalog'):
            continue
        child_context = name if isinstance(old,exp.Select) else context
        yield from structural(old.args.get(name),new.args.get(name),child_context)


def classify(rejected,chosen):
    """Map one verified pair to a primary family plus the full change list."""
    if not isinstance(rejected,str) or not rejected.strip():
        return 'syntax',[event('syntax','missing_sql','','SQL','query')]
    target = query_ast(chosen)
    try:
        bad = query_ast(rejected)
    except (ValueError,SqlglotError,AttributeError,RecursionError):
        return 'syntax',[event('syntax','invalid_sql','','SQL','query')]
    changes = sorted(set(structural(bad,target)))
    if not changes:
        return 'unclassified',[]
    families = {e[0] for e in changes}
    return (next(iter(families)) if len(families)==1 else 'multiple_families'),changes


def observe(row, case):
    primary,changes = classify(row['rejected_sql'],row['chosen_sql'])
    left,right = [row[f'{side}_ids'][row[f'{side}_start']:] for side in ('rejected','chosen')]
    span = {side:row['decision_spans'][side][1]-row['decision_spans'][side][0]
            for side in ('chosen','rejected')}
    return dict(example_id=row['example_id'],primary=primary,changes=changes,
                component=row['decision_component'],sample_mode=row['sample_mode'],style=row['style'],budget=row['budget'],
                question=case['question'],schema=sha256(case['mysql_schema'].casefold().encode()).hexdigest(),
                layout=schema_shape(case['mysql_schema']),family_id=row['family_id'],shape=shape(row['chosen_sql']),
                shape_transition=(shape(row['rejected_sql']),shape(row['chosen_sql'])),
                model_token_edit_distance=length_distance(left,right),
                scored_chosen=span['chosen'],scored_rejected=span['rejected'])


def hist(rows,field):
    return dict(sorted(Counter(row[field] for row in rows).items()))


def metrics(rows):
    dist = sorted(row['model_token_edit_distance'] for row in rows)
    return dict(pairs=len(rows),questions=len({r['question'].casefold() for r in rows}),
                schemas=len({r['schema'] for r in rows}),schema_layouts=len({r['layout'] for r in rows}),
                query_structures=len({r['shape'] for r in rows}),
                structure_transitions=len({r['shape_transition'] for r in rows}),
                mining_modes=hist(rows,'sample_mode'),budgets=hist(rows,'budget'),
                edit_distance=dict(mean=mean(dist),median=median(dist),p90=dist[(len(dist)*90-1)//100],max=dist[-1]),
                scored_chosen_tokens=sum(r['scored_chosen'] for r in rows),
                scored_rejected_tokens=sum(r['scored_rejected'] for r in rows))


def audit():
    root = Path('artifacts/rl/localized-dpo-1000')
    destination = Path('artifacts/rl/semi-online-gawpo')
    selection = (root/'selection.json').read_bytes()
    verified = (root/'verified-fixtures.json').read_bytes()
    cases = {r['example_id']:r for r in json.loads(verified)['rows']}
    rows = [observe(r,cases[r['example_id']]) for r in json.loads(selection)['rows'] if r['bucket']!='replay']
    assert len(rows)==len(cases)==1000
    assert sum(r['scored_chosen'] for r in rows)==4979 and sum(r['scored_rejected'] for r in rows)==3476
    primary = {k:metrics([r for r in rows if r['primary']==k])
               for k in sorted({r['primary'] for r in rows})}
    by_name = defaultdict(list)
    operators = defaultdict(set)
    for row in rows:
        for family,subtype,a,b,context in row['changes']:
            by_name[(family,subtype)].append(row)
            if family in ('clause_keywords','comparison_operators','logical_operators') or subtype in ('order_direction','join_type','aggregation_function','arithmetic'):
                for side,word in (('rejected',a),('chosen',b)):
                    if word:
                        operators[side,word].add(row['example_id'])
    summaries = {}
    for (family,subtype),part in sorted(by_name.items()):
        unique = {r['example_id']:r for r in part}
        summaries[family+'/'+subtype] = metrics(list(unique.values()))
    prefix = json.loads((root/'prefix-diagnostic'/'metrics.json').read_text())
    diagnostic = {}
    for cohort,r in prefix.items():
        diagnostic[cohort] = r['decision_families']
    out = dict(selection_sha256=sha256(selection).hexdigest(),fixture_sha256=sha256(verified).hexdigest(),
               total=metrics(rows),dpo_window_distances=hist(rows,'model_token_edit_distance'),
               primary=primary,subcategories_overlapping=summaries,
               targeted_symbols={'/'.join(k):len(v) for k,v in sorted(operators.items())},
               components={k:metrics([r for r in rows if r['component']==k]) for k in sorted({r['component'] for r in rows})},
               prefix_diagnostic=diagnostic,rows=rows)
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'coverage.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,v in primary.items():
        print(k,v['pairs'],v['schemas'],v['query_structures'],v['scored_rejected_tokens'])
    print('TARGETS',{k:v['pairs'] for k,v in summaries.items()})
    print('DISTANCE',out['total']['edit_distance'])


if __name__=='__main__':
    audit()
