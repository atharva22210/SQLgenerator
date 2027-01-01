"""Build tokenized, disjoint preference pairs and check both synthetic fixtures."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import sqlglot
from sqlglot import exp

from RL.balanced_opd.build import lexical_overlaps
from RL.balanced_opd.dataset import Encoder,audit,jsonl,prompt_ids,user_messages
from RL.external_source_profile.final_business.export import templates
from RL.full_cycle.plan import BUDGETS,CAPS,cycle_plan
from RL.gretel_rl_final.selection import normalize,shingles
from RL.verifier.policy import guard,requires_result_order
from .settings import CONFIG
from .synthetic import build_cases


def require_fixture(row):
    """Check independent Python output and an executable negative locally."""
    chosen=guard(row['reference_sql'])
    guard(row['mutant'])
    with sqlite3.connect(':memory:') as conn:
        conn.executescript(row['mysql_schema'])
        conn.executescript(';'.join(row['fixture_inserts']))
        correct=conn.execute(row['reference_sql']).fetchall()
        wrong=conn.execute(row['mutant']).fetchall()
    ordered=requires_result_order(chosen,row['question'])
    def matching(left,right):
        return left==right if ordered else Counter(left)==Counter(right)
    if not correct or correct==[(0,)] or not matching(correct,row['expected']) or matching(correct,wrong):
        raise ValueError(f"Synthetic fixture lacks a clear witness for {row['example_id']}")


def serialize(row, meta, encoder):
    """Use the ordinary prompt and score only the SQL span after matching reasoning."""
    budget=BUDGETS[(meta['index']+meta['task_index'])%len(BUDGETS)]
    prefix=f'<budget>{budget}</budget>\n'
    if budget!='zero':
        prefix+=f'<think>\n{meta["reasoning"]}\n</think>\n'
    prefix+='<sql>\n'
    row['prompt_ids']=prompt_ids(encoder,user_messages(row,budget))
    row['budget']=budget
    row['reasoning']=meta['reasoning'] if budget!='zero' else ''
    row.update({k:meta[k] for k in ('style','domain','family')})
    pair=[]
    for slot,sql in [('chosen',row['reference_sql']),('rejected',row['mutant'])]:
        text=prefix+sql+'\n</sql>'
        code=encoder.tokenizer.encode(text,add_special_tokens=False)
        offset=next(i for i,(_,end) in enumerate(code.offsets) if end>len(prefix))
        ids=code.ids+[encoder.eos_token_id]
        if len(ids)>CAPS[budget] or len(row['prompt_ids'])+len(ids)>4096 or encoder.eos_token_id!=0:
            raise ValueError('Invalid completion length or tokenizer EOS')
        if encoder.tokenizer.decode(ids[:-1],skip_special_tokens=False)!=text:
            raise ValueError('Pair serialization lost SQL bytes')
        pair.append(ids[:offset])
        row[slot+'_ids']=ids
        row[slot+'_start']=offset
    if pair[0]!=pair[1] or not pair[0]:
        raise ValueError('The compared SQL answers need identical preceding tokens')
    row['schema_fingerprint']=sha256(normalize(row['mysql_schema']).encode()).hexdigest()
    row['fixture']='sql-pref:'+row['domain']
    row['rl_eligible']=False
    return row


def shape(sql):
    """Compare clause structure after replacing identifiers and data literals.

    Generic structures such as filtered counts are intentionally shared. We
    reject a matching abstract structure when the question wording is also
    close, in addition to the existing concrete-template checks.
    """
    tree=sqlglot.parse_one(sql,read='mysql')
    return tuple(type(node).__name__ for node in tree.walk()
                 if not isinstance(node,(exp.Identifier,exp.Alias,exp.TableAlias)))


def schema_shape(ddl):
    """A rename-invariant table layout expressed as field counts and types."""
    layouts=[]
    for tree in sqlglot.parse(ddl,read='mysql'):
        if isinstance(tree,exp.Create) and isinstance(tree.this,exp.Schema):
            fields=[col.kind.this.value for col in tree.this.expressions
                    if isinstance(col,exp.ColumnDef) and col.kind is not None]
            layouts.append(tuple(sorted(fields)))
    return tuple(sorted(layouts))


def audit_pairs(rows, protected, encoder):
    """Apply prior overlap rules plus a wording check under identifier renaming."""
    audit(rows,protected,encoder)
    if lexical_overlaps(rows,protected):
        raise ValueError('Near-duplicate preference prompt')
    if len({r['example_id'] for r in rows})!=len(rows):
        raise ValueError('Repeated preference ID')
    for field in ('fixture','schema_fingerprint','database_id'):
        blocked={r.get(field) for r in protected if r.get(field)}
        if blocked.intersection(r[field] for r in rows):
            raise ValueError(f'Preference data overlaps held-out {field}')
    ddl_hashes={normalize(r['mysql_schema']) for r in protected if r.get('mysql_schema')}
    if ddl_hashes.intersection(normalize(r['mysql_schema']) for r in rows):
        raise ValueError('Same SQL schema appeared in a protected split')
    text_by_shape=defaultdict(list)
    trial_shapes=Counter()
    for reserved in protected:
        if reserved.get('reference_sql'):
            # Some staged source rows have provider queries outside the
            # simple SELECT subset. Existing SQL template checks cover them.
            query=reserved['reference_sql']
            key=shape(query)
            question=templates(reserved)[0]
            text_by_shape[key].append(shingles(question))
    for row in rows:
        masked=templates(row)[0]
        key=shape(row['reference_sql'])
        trial_shapes[key]+=1
        grams=shingles(masked)
        for prior in text_by_shape[key]:
            if len(grams & prior)>=4 and len(grams & prior)/len(grams | prior)>=.60:
                raise ValueError(f"Identifier-renamed SQL with similar wording: {row['example_id']}")
    return dict(protected_rows=len(protected),overlaps=0,abstract_question_threshold=.60,
                concrete_sql_templates=len({templates(r)[1] for r in rows}),
                abstract_sql_shapes=len(trial_shapes),largest_abstract_shape=max(trial_shapes.values()),
                schema_layouts=dict(Counter(str(schema_shape(r['mysql_schema'])) for r in rows)))


def official_rows(paths):
    for path in paths:
        for index,r in enumerate(jsonl(path)):
            sql=sqlglot.transpile(r['sql'],read='sqlite',write='mysql')[0]
            yield dict(example_id=f'{path.stem}:{index}',question=r['question'],reference_sql=sql)


def build(args):
    encoder=Encoder(args.tokenizer)
    train,held=[jsonl(args.frozen/(split+'.jsonl')) for split in ('train','validation')]
    plan=cycle_plan(train,held)
    rows=[]
    twins=[]
    for row,twin,meta in build_cases():
        for candidate in (row,twin):
            require_fixture(candidate)
        rows.append(serialize(row,meta,encoder))
        twins.append(twin)
    if Counter(r['style'] for r in rows)!=CONFIG['style_counts']:
        raise ValueError('Source style composition changed')
    other=([r for path in args.staged for r in jsonl(path)] + list(official_rows(args.official)) +
           [r for path in args.previous for r in json.loads(path.read_text())['rows']])
    protected_by_split=dict(rl_train=len(train),rl_validation=len(held),staged_official_and_previous=len(other))
    overlap=audit_pairs(rows,train+held+other,encoder)
    overlap.update(protected_by_split=protected_by_split)
    manifest_bytes=args.validation.read_bytes()
    checked_panel=[dict(r,split='validation') for r in plan['held']]
    manifest=json.loads(manifest_bytes)
    if checked_panel!=manifest['panel'] or len(checked_panel)!=1000 or manifest['samples']!=8 or manifest['temperature']!=1:
        raise ValueError('Evaluation panel does not reproduce the frozen baseline')
    data=dict(rows=rows,alternate_fixtures=twins,rl_digest=plan['digest'],validation_sha256=sha256(manifest_bytes).hexdigest(),
              static_audit=overlap,config=CONFIG)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'experiment.json').write_text(json.dumps(data,sort_keys=True)+'\n')
    (args.output/'dataset-manifest.json').write_text(json.dumps(dict(overlap,by_style=CONFIG['style_counts'],
        by_style_family=dict(Counter(f"{r['style']}/{r['family']}" for r in rows)),budget_counts=dict(Counter(r['budget'] for r in rows)),
        local_alternate_fixture_checks=len(rows)+len(twins),dataset_sha256=sha256((args.output/'experiment.json').read_bytes()).hexdigest()),indent=2)+'\n')
    print('PREFERENCE_DATASET',len(rows),overlap,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer','frozen','validation','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('staged','official','previous'):
        parser.add_argument('--'+name,type=Path,nargs='+',required=True)
    build(parser.parse_args())
