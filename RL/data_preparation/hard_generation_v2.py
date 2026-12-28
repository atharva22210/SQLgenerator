"""SQL-first generation over frozen TRAIN fixtures; no synthetic database rows.

Specs are procedural, not LLM generations. Native reference and meaningful
counterfactual execution precede calling the question renderer. JEV is an
independent screening proxy, not a proof. Every admitted row carries provenance.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time

ROOT=Path('/vol/rl_data/rl-mysql-20261226-v1')
FROZEN=ROOT/'finalization-20261226-v1/spiderman-15min-v1/frozen-verified'
OUT=ROOT/'hard-extension-20261227-v2/generation'
STOP=1798311600  # Replaced by launcher with explicit UTC hard cutoff.


def q(value):return '`'+value.replace('`','``')+'`'
def read(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s]
def dump(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False,default=str)+'\n' for r in rows));tmp.replace(path)


def specs(table,group,measure):
    """Eight useful analytical families; late renderers prevent question-first labels."""
    t,g,m=q(table),q(group),q(measure)
    prefix=f'WITH grouped AS (SELECT {g} AS category, COUNT(*) AS n, SUM({m}) AS total, AVG({m}) AS mean_value, MIN({m}) AS minimum_value, MAX({m}) AS maximum_value FROM {t} WHERE {m} IS NOT NULL GROUP BY {g} HAVING COUNT(*) >= 2)'
    text=f'In {table}, group rows by {group}, ignoring rows where {measure} is NULL and keeping groups with at least two such rows.'
    sql=prefix+', ranked AS (SELECT *, DENSE_RANK() OVER (ORDER BY total DESC) AS position FROM grouped) SELECT category,n,total FROM ranked WHERE position <= 3 ORDER BY position,category'
    yield 'rank_group_sum',sql,sql.replace('position <= 3','position <= 1'),lambda:text+f' Return each group, its row count and sum of {measure} for the top three dense ranks of that sum, including ties; order by rank then group.'
    sql=prefix+', ranked AS (SELECT *, DENSE_RANK() OVER (ORDER BY n DESC) AS position FROM grouped) SELECT category,n,mean_value FROM ranked WHERE position <= 3 ORDER BY position,category'
    yield 'rank_group_count',sql,sql.replace('position <= 3','position <= 1'),lambda:text+f' Return each group, count and average {measure} for the top three dense ranks by count, including ties; order by rank then group.'
    sql=prefix+', benchmark AS (SELECT AVG(total) AS threshold_value FROM grouped) SELECT category,n,total FROM grouped CROSS JOIN benchmark WHERE total > threshold_value ORDER BY total DESC,category'
    yield 'nested_group_sum_benchmark',sql,sql.replace('total > threshold_value','total < threshold_value'),lambda:text+f' Return groups whose sum of {measure} exceeds the average of these group sums, with group, count and sum; sort by sum descending then group.'
    sql=prefix+', benchmark AS (SELECT AVG(mean_value) AS threshold_value FROM grouped) SELECT category,n,mean_value FROM grouped WHERE mean_value > (SELECT threshold_value FROM benchmark) ORDER BY mean_value DESC,category'
    yield 'nested_group_mean_benchmark',sql,sql.replace('mean_value > (SELECT','mean_value < (SELECT'),lambda:text+f' Return groups whose average {measure} exceeds the unweighted average of these group averages, with group, count and average; sort by average descending then group.'
    sql=f'WITH ranked AS (SELECT {g} AS category,{m} AS value,ROW_NUMBER() OVER (PARTITION BY {g} ORDER BY {m} DESC) AS row_position,AVG({m}) OVER (PARTITION BY {g}) AS category_mean FROM {t} WHERE {m} IS NOT NULL) SELECT category,value,category_mean FROM ranked WHERE row_position <= 2 AND value > category_mean ORDER BY category,value DESC'
    yield 'partitioned_top_above_mean',sql,sql.replace('value > category_mean','value < category_mean'),lambda:f'For each {group} in {table}, ignore NULL {measure} values and take at most two rows ordered by {measure} descending. Return the group, value and group average only for those values strictly above their group average. Tied values may be chosen arbitrarily. Sort by group then value descending.'
    sql=f'WITH valid AS (SELECT {g} AS category,{m} AS value FROM {t} WHERE {m} IS NOT NULL) SELECT a.category,a.value FROM valid a WHERE a.value > (SELECT AVG(b.value) FROM valid b WHERE b.category <=> a.category) AND (SELECT COUNT(*) FROM valid c WHERE c.category <=> a.category AND c.value >= a.value) <= 2 AND (SELECT COUNT(*) FROM valid d WHERE d.category <=> a.category) >= 3 ORDER BY a.category,a.value DESC'
    yield 'correlated_top_above_mean',sql,sql.replace('a.value > (SELECT','a.value < (SELECT'),lambda:f'In {table}, ignore NULL {measure} values. Within each {group}, keep groups with at least three rows and values strictly above their group average for which at most two rows in that group have an equal or greater value. Return group and {measure}, ordered by group then value descending; NULL group keys form one group.'
    base=f'WITH above_global AS (SELECT {g} AS category FROM {t} WHERE {m} > (SELECT AVG({m}) FROM {t})), below_global AS (SELECT {g} AS category FROM {t} WHERE {m} < (SELECT AVG({m}) FROM {t})) SELECT category FROM above_global '
    sql=base+'INTERSECT SELECT category FROM below_global ORDER BY category'
    yield 'set_intersection_global_mean',sql,sql.replace('INTERSECT','EXCEPT'),lambda:f'List distinct {group} groups in {table} having both a {measure} value above the global non-NULL average and a value below it. Sort groups ascending, treating NULL group keys as one group.'
    sql=base+'EXCEPT SELECT category FROM below_global ORDER BY category'
    yield 'set_difference_global_mean',sql,sql.replace('EXCEPT','INTERSECT'),lambda:f'List distinct {group} groups in {table} having a {measure} value above the global non-NULL average but no value below it. Sort groups ascending, treating NULL group keys as one group.'


def run(shard,shards,commit,cutoff):
    import pymysql
    from RL.data_preparation.execution import load_fixture
    from RL.data_preparation.validation import validate
    from RL.data_preparation.jev_audit import api,MODEL,QUESTIONS
    from pretraining_experiments.qwen_sql_teacher.execution import mysql_server
    train=read(FROZEN/'train.jsonl');val=read(FROZEN/'validation.jsonl')
    test=read(FROZEN/'external_eval/spiderman.jsonl')
    banned_db={r['database_id'] for r in val+test}
    banned_schema=set()
    for r in val+test:
        if r.get('schema_fingerprint'):banned_schema.add(r['schema_fingerprint'])
        else:
            try:banned_schema.add(validate(dict(r,validation=r.get('validation',{})))['schema_fingerprint'])
            except Exception:
                # Official raw test rows may fail static checks. Their entire
                # source database remains excluded regardless of parser status.
                pass
    bases={}
    for row in train:
        if row['database_id'] not in banned_db and row['schema_fingerprint'] not in banned_schema:
            bases.setdefault(row['database_id'],row)
    bases={k:v for k,v in bases.items() if int(hashlib.sha256(k.encode()).hexdigest(),16)%shards==shard}
    existing_sql={r['reference_sql'].strip().casefold() for r in train+val+test}
    directory=OUT/f'shard-{shard:02d}';directory.mkdir(parents=True,exist_ok=True)
    accepted=read(directory/'records.jsonl') if (directory/'records.jsonl').exists() else []
    counts=Counter();failures=[];pending=[];seen={r['reference_sql'] for r in accepted}
    started=time.monotonic()
    def query(reader,sql):
        reader.select_db('rl_fixture')
        with reader.cursor() as cursor:
            cursor.execute('START TRANSACTION READ ONLY')
            try:
                cursor.execute(sql);values=cursor.fetchmany(10001)
                if len(values)>10000:raise ValueError('result_limit')
                return json.dumps(values,default=str,ensure_ascii=False),len(values)
            finally:reader.rollback()
    def judge(item):
        row=item
        state={k:row[k] for k in ['question','mysql_schema','reference_sql']}
        response=api('systemone',dict(model=MODEL,state=state,questions={'overall':QUESTIONS['overall']}))
        a=response['answers']['overall'];good=a['choice']=='correct' and a['confidence']>=.8 and a['probabilities']['correct']>=.8
        row['semantic_validation']=dict(status='approved' if good else 'quarantined',model=MODEL,response=response)
        row['accepted']=good
        return row
    def publish():
        dump(directory/'records.jsonl',accepted)
        dump(directory/'quarantine.jsonl',failures)
        (directory/'summary.json').write_text(json.dumps(dict(shard=shard,accepted=len(accepted),attempts=dict(counts),seconds=time.monotonic()-started),indent=2))
        commit();print('generation',shard,'accepted',len(accepted),'attempts',dict(counts),flush=True)
    with mysql_server() as (admin,reader),ThreadPoolExecutor(max_workers=8) as pool:
        for db,base in sorted(bases.items()):
            if time.time()>cutoff-30 or len(accepted)>=160:break
            used=Counter()
            try:load_fixture(admin,base)
            except Exception as exc:counts['fixture_failed']+=1;continue
            with admin.cursor() as cursor:
                cursor.execute('SHOW TABLES');tables=[r[0] for r in cursor.fetchall()]
            db_futures=[]
            for table in tables:
                if time.time()>cutoff-30:break
                with admin.cursor() as cursor:
                    cursor.execute('SHOW COLUMNS FROM '+q(table));cols=cursor.fetchall()
                groups=[c[0] for c in cols if any(t in c[1].lower() for t in ['char','text','enum'])][:8]
                measures=[c[0] for c in cols if any(t in c[1].lower() for t in ['int','float','double','decimal','real']) and not c[0].lower().endswith(('id','_id'))][:4]
                for group in groups:
                    for measure in measures:
                        if time.time()>cutoff-30:break
                        with admin.cursor() as cursor:
                            cursor.execute(f'SELECT COUNT(*),COUNT(DISTINCT {q(group)}),COUNT(DISTINCT {q(measure)}) FROM {q(table)}');n,ng,nm=cursor.fetchone()
                        if n<5 or ng<2 or nm<3:continue
                        for family,sql,mutant,renderer in specs(table,group,measure):
                            if used[family]>=2 or sql in seen or sql.strip().casefold() in existing_sql:continue
                            counts['proposed']+=1
                            try:
                                result,n=query(reader,sql)
                                if n==0:counts['empty_reference']+=1;continue
                                altered,mn=query(reader,mutant)
                                if result==altered:counts['indistinguishable_mutant']+=1;continue
                                executed_at=datetime.now(timezone.utc).isoformat()
                                # This is deliberately the first invocation of the
                                # question renderer: the SQL was executed above.
                                question=renderer()
                                origin={k:base[k] for k in ['database_id','mysql_schema','fixture_directory','fixture_inserts'] if k in base}
                                key=hashlib.sha256((db+sql).encode()).hexdigest()
                                row=validate(dict(**origin,example_id='generated:'+key,source='generated_sql_first',source_id=key,
                                    original_split='train',dialect='mysql',question=question,reference_sql=sql,evidence='',validation={}))
                                if row['difficulty']!='hard':counts['not_structurally_hard']+=1;continue
                                row.update(generation=dict(family=family,method='procedural_SQL_first_then_deferred_exact_NL_renderer',
                                    origin_example_id=base['example_id'],executed_before_question_at=executed_at,
                                    question_rendered_at=datetime.now(timezone.utc).isoformat(),no_LLM_generation_claim=True),
                                    execution_validation=dict(status='passed',execution_status='passed',adequate_populated_fixture=True,
                                        result_rows=n,reference_result_sha256=hashlib.sha256(result.encode()).hexdigest(),mysql_version='8.4.13'),
                                    mutation_validation=dict(status='passed',meaningful=True,reference_and_mutant_differ=True,
                                        mutant_sql=mutant,mutant_result_rows=mn,mutant_result_sha256=hashlib.sha256(altered.encode()).hexdigest()),
                                    reward_verification_mode='execution')
                                used[family]+=1;seen.add(sql);counts['executed_mutation_passed']+=1
                                db_futures.append(pool.submit(judge,row))
                            except Exception as exc:counts['execution_or_static_failed']+=1
            # Consume per database, allowing incremental exports and bounded memory.
            for future in db_futures:
                try:
                    row=future.result()
                    if row['accepted']:accepted.append(row);counts['jev_accepted']+=1
                    else:failures.append(row);counts['jev_quarantined']+=1
                except Exception as exc:counts['judge_failed']+=1
                if len(accepted)%20==0 and accepted:publish()
            publish()
    publish();return dict(shard=shard,accepted=len(accepted),attempts=dict(counts),source_databases=len(bases))
