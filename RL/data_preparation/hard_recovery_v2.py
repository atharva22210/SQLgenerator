"""Recover unchanged existing medium/hard references using cached native checks.

JEV remains a screening proxy. Each retained row additionally needs a meaningful
predicate/aggregation mutation to produce a different result on supplied data.
No held-out database/schema or prior training task may enter this extension.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import hashlib,json,time
from pathlib import Path
import sqlglot
from sqlglot import exp
from .jev_audit import api,MODEL,QUESTIONS,state_for
from .final_export import read_jsonl,save_json,save_jsonl
from .execution import load_fixture,remap_database
from .validation import normalized_question
from pretraining_experiments.qwen_sql_teacher.execution import mysql_server,compare_values,query_ordered

ROOT=Path('/vol/rl_data/rl-mysql-20261226-v1')
STOP=datetime(2026,12,26,19,3,6,tzinfo=timezone.utc).timestamp()


def structural(row):
    tree=sqlglot.parse_one(row['reference_sql'],read='mysql')
    f=dict(joins=len(list(tree.find_all(exp.Join))),subqueries=len(list(tree.find_all(exp.Subquery))),
           ctes=len(list(tree.find_all(exp.CTE))),windows=len(list(tree.find_all(exp.Window))),
           groups=len(list(tree.find_all(exp.Group))),having=len(list(tree.find_all(exp.Having))))
    return f


def mutations(sql):
    """Change actual predicates/aggregate operators, never merely LIMIT 0."""
    tree=sqlglot.parse_one(sql,read='mysql');out=[]
    for cls in (exp.Where,exp.Having):
        found=tree.find(cls)
        if found:
            copy=tree.copy();target=copy.find(cls)
            target.set('this',exp.Not(this=target.this.copy()))
            out.append((cls.__name__.lower()+'_negated',copy.sql(dialect='mysql')))
    for cls,replacement in [(exp.Sum,exp.Max),(exp.Avg,exp.Sum),(exp.Max,exp.Min),(exp.Min,exp.Max),(exp.Count,exp.Sum)]:
        found=tree.find(cls)
        if found is not None and not isinstance(found.this,exp.Star):
            copy=tree.copy();target=copy.find(cls);target.replace(replacement(this=target.this.copy()))
            out.append((cls.__name__.lower()+'_changed',copy.sql(dialect='mysql')))
    return out[:5]


def run(commit=lambda:None):
    start=time.time();base=ROOT/'finalization-20261226-v1';out=ROOT/'hard-extension-20261227-v2/recovery'
    out.mkdir(parents=True,exist_ok=True)
    frozen=base/'spiderman-15min-v1/frozen-verified'
    train=read_jsonl(frozen/'train.jsonl');held=read_jsonl(frozen/'validation.jsonl')+read_jsonl(frozen/'external_eval/official.jsonl')
    # Official raw records can omit fingerprints. Reuse their completed static
    # counterparts so cross-source schema exclusion is not silently weakened.
    held+=read_jsonl(base/'external_static.jsonl')
    blocked_db={str(r.get('database_id','')).casefold() for r in held if r.get('database_id')}
    blocked_schema={r.get('schema_fingerprint') for r in held if r.get('schema_fingerprint')}
    prior_q={normalized_question(r['question']) for r in train};prior_sql={r['reference_sql'].strip() for r in train}
    old={r['example_id']:r for r in read_jsonl(ROOT/'audit/jev-v1/results.jsonl')}
    native={}
    for i in range(4):native.update({r['example_id']:r for r in read_jsonl(base/f'execution-shards/shard-{i:02d}/results.jsonl')})
    rows=[];excluded=Counter()
    for r in read_jsonl(base/'candidates.jsonl'):
        n=native.get(r['example_id'],{})
        if r['source']!='nvidia':continue
        reason=None
        if str(r.get('database_id','')).casefold() in blocked_db or r.get('schema_fingerprint') in blocked_schema:reason='heldout_database_or_schema'
        elif normalized_question(r['question']) in prior_q or r['reference_sql'].strip() in prior_sql:reason='existing_training_task'
        elif n.get('execution_status')!='passed' or not n.get('adequate_populated_fixture'):reason='native_or_fixture_not_ready'
        elif old.get(r['example_id'],{}).get('response',{}).get('answers',{}).get('overall',{}).get('choice')=='incorrect':reason='previous_incorrect_judgment'
        if reason:excluded[reason]+=1;continue
        features=structural(r)
        if not (features['joins']>=2 or features['subqueries'] or features['ctes'] or features['windows'] or features['having']):excluded['not_structurally_medium_hard']+=1;continue
        r=dict(r,structural_features=features,execution_validation=n);rows.append(r)
    rows.sort(key=lambda r:(-sum(r['structural_features'].values()),r['example_id']));rows=rows[:1800]
    save_json(out/'settings.json',dict(model=MODEL,selected=len(rows),excluded=dict(excluded),workers=16,confidence=.8,probability=.8,deadline_utc='2026-12-26T19:03:06Z',source='existing NVIDIA only',no_weight_changes=True));commit()
    semstop=min(start+600,STOP-180);judged=[]
    def screen(row):
        path=out/'semantic-cases'/(hashlib.sha256(row['example_id'].encode()).hexdigest()+'.json')
        if path.exists():return row,json.loads(path.read_text())
        if time.time()>semstop:return row,dict(accepted=False,status='deadline_quarantine')
        try:
            response=api('systemone',dict(model=MODEL,state=state_for(row,ROOT),questions={'overall':QUESTIONS['overall']}))
            a=response['answers']['overall'];label=a['choice'];strong=a['confidence']>=.8 and a['probabilities'][label]>=.8
            accepted=label=='correct' and strong
            # A deterministic QC subset gets the complete aspect screen.
            if accepted and int(hashlib.sha256(row['example_id'].encode()).hexdigest(),16)%10==0:
                detail=api('systemone',dict(model=MODEL,state=state_for(row,ROOT),questions=QUESTIONS))
                accepted=accepted and all(x['choice']!='incorrect' for x in detail['answers'].values())
                response['quality_control']=detail
            value=dict(accepted=accepted,status='reviewed',response=response,protocol='recovery_overall_v2_qc10')
        except Exception as e:value=dict(accepted=False,status='infrastructure_quarantine',error_type=type(e).__name__)
        save_json(path,value);return row,value
    with ThreadPoolExecutor(max_workers=16) as pool:
        for future in as_completed([pool.submit(screen,r) for r in rows]):
            judged.append(future.result())
            if len(judged)%100==0:commit();print('Recovery semantic',len(judged),'/',len(rows),flush=True)
    records=[];rejections=Counter();tested=0
    with mysql_server() as (admin,reader):
        def fetch(sql):
            with reader.cursor() as cur:
                cur.execute('START TRANSACTION READ ONLY')
                try:
                    cur.execute(sql);columns=len(cur.description);data=cur.fetchmany(10001)
                    if len(data)>10000:raise ValueError('verification_row_cap')
                    return columns,data
                finally:reader.rollback()
        for row,sem in sorted(judged,key=lambda x:x[0]['example_id']):
            if not sem['accepted']:rejections[sem['status']]+=1;continue
            if time.time()>STOP-45:rejections['mutation_deadline']+=1;continue
            try:
                load_fixture(admin,row);reader.select_db('rl_fixture')
                ac,a=fetch(remap_database(row['reference_sql']));ordered=query_ordered(row['reference_sql']);passed=None
                for kind,sql in mutations(row['reference_sql']):
                    try:
                        bc,b=fetch(remap_database(sql))
                        if not compare_values(a,b,ordered=ordered,left_columns=ac,right_columns=bc):
                            passed=dict(kind=kind,mutation_sql=sql,reference_rows=len(a),mutant_rows=len(b),output_different=True);break
                    except Exception:continue
                tested+=1
                if passed:
                    records.append(dict(row,semantic_validation=sem,mutation_validation=passed,reward_verification_mode='native_mysql_execution',recovery_source='unchanged_existing_nvidia'))
                else:rejections['no_discriminating_mutation']+=1
            except Exception as exc:rejections['mutation_'+type(exc).__name__]+=1
            if tested%25==0:
                save_jsonl(out/'records.jsonl',records);commit();print('Recovery mutation',tested,'retained',len(records),flush=True)
    save_jsonl(out/'records.jsonl',records)
    tokens=sum(v.get('response',{}).get('usage',{}).get('input_tokens',0)+v.get('response',{}).get('quality_control',{}).get('usage',{}).get('input_tokens',0) for _,v in judged)
    summary=dict(selected=len(rows),judged=len(judged),semantic_accepted=sum(v['accepted'] for _,v in judged),mutation_tested=tested,new_records=len(records),excluded=dict(excluded),rejections=dict(rejections),input_tokens=tokens,estimated_API_USD=tokens*.021/1e6,seconds=time.time()-start,original_train_modified=False,heldout_exclusion='original validation/test database IDs globally and schema fingerprints',records_path=str(out/'records.jsonl'))
    save_json(out/'summary.json',summary);commit();return summary
