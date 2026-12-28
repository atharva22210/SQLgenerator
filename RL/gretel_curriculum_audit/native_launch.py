"""A maximum-20 native fixture smoke check; no training or dataset mutation."""
import json
from pathlib import Path
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image as base

app=modal.App('sqlgen-gretel-native-curriculum-audit')
volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
image=base.add_local_python_source('RL')


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=4096,
              timeout=240,retries=0,scaledown_window=2)
def native_smoke(accepted_source_ids=None):
    """Execute 20 hash-ranked post-ingestion survivors on original fixtures.

    Restricting source_index >=67804 avoids the entire known earlier MySQL
    ingestion range, including the old RL identities whose parquet is absent.
    Running the same original reference twice uses the established guarded
    executor while providing no rewritten SQL or synthetic fixture rows.
    """
    from collections import Counter
    import hashlib
    import time
    import pyarrow.parquet as pq
    from pretraining_experiments.qwen_sql_teacher.execution import mysql_server,execute_pair

    accepted=set(accepted_source_ids) if accepted_source_ids is not None else None
    path=Path('/vol/sft/sft-prep-20261206-v1/sources/gretel/train.parquet')
    rows=[dict(row,source_index=index) for index,row in enumerate(pq.read_table(path).to_pylist())
          if index>=67804 and (str(row['id']) in accepted if accepted is not None else index<80000)]
    rows.sort(key=lambda row:hashlib.sha256(str(row['id']).encode()).hexdigest())
    if accepted is None:
        # This optional early smoke panel overlaps the ongoing audit's processed
        # prefix. Its identities must be checked against the completed audit
        # before treating it as a sample of that final survivor pool.
        from data.ingest_mysql_benchmarks import validate_sql
        from RL.data_preparation.validation import validate,normalized_question,schema_definitions
        from tokenizers import Tokenizer
        from sqlglot import exp
        bundle=path.parents[2]
        pool=pq.read_table(bundle/'prepared/mysql-candidates.parquet',columns=['id','sql_prompt']).to_pylist()
        test=pq.read_table(path.with_name('test.parquet'),columns=['id','sql_prompt']).to_pylist()
        excluded_ids={str(r['id']) for r in pool+test}
        excluded_questions={normalized_question(r['sql_prompt']) for r in pool+test}
        tokenizer=Tokenizer.from_file(str(bundle/'tokenizer/tokenizer.json'))
        selected=[]
        for row in rows:
            if str(row['id']) in excluded_ids or normalized_question(row['sql_prompt']) in excluded_questions:continue
            try:
                validate_sql(row['sql_context'],row['sql'])
                ds,inserts,schema=schema_definitions(row['sql_context'])
                populated={n.this.this.name.casefold() if isinstance(n.this,exp.Schema) else n.this.name.casefold()
                           for n in inserts if n.expression.expressions}
                ddl=';\n'.join(n.meta['source_sql'] for n in ds)+';'
                if (not set(schema).issubset(populated) or len(schema)>2 or sum(map(len,schema.values()))>12
                        or len(tokenizer.encode(ddl).ids)>512):continue
                validate(dict(question=row['sql_prompt'],mysql_schema=row['sql_context'],reference_sql=row['sql'],validation={}))
            except Exception:continue
            selected.append(row)
            if len(selected)==20:break
    else:selected=rows[:20]
    results=[];started=time.monotonic()
    with mysql_server() as (admin,reader):
        with admin.cursor() as cursor:
            cursor.execute('SELECT VERSION(),@@sql_mode')
            version,mode=cursor.fetchone()
        for row in selected:
            result=execute_pair(admin,reader,row['sql_context'],row['sql'],row['sql'])
            results.append(dict(source_id=str(row['id']),source_index=row['source_index'],
                                context_sha256=hashlib.sha256(row['sql_context'].strip().encode()).hexdigest(),
                                reference_sql_sha256=hashlib.sha256(row['sql'].encode()).hexdigest(),**result))
            print(json.dumps(results[-1]),flush=True)
    passed=[r for r in results if r['status']=='compared' and r['equal']]
    return dict(attempted=len(results),passed=len(passed),nonempty_passed=sum(r['reference_rows']>0 for r in passed),
                statuses=dict(Counter(r['status'] for r in results)),results=results,mysql_version=version,
                sql_mode=mode,seconds=time.monotonic()-started,
                selection=('First 20 SHA256(source_id)-ranked independently screened survivors at raw source_index 67804..79999.'
                           if accepted is None else 'First 20 SHA256(source_id)-ranked static survivors at raw source_index >=67804.'),
                provisional_membership=accepted is None,
                limitations=['20-case smoke sample only; no native label is extrapolated to the remaining static pool.',
                             'Original reference execution does not establish natural-language semantic correctness.'])


@app.local_entrypoint()
def main(provisional: bool = False):
    root=Path('RL/gretel_curriculum_audit')
    report=None if provisional else json.loads((root/'audit.json').read_text())
    result=native_smoke.remote(None if report is None else report['accepted_source_ids'])
    (root/'native-smoke.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='results'}))
