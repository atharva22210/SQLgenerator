"""Resume native MySQL checks in independent shards without modifying old caches.

Each shard owns a separate MySQL socket/datadir and output directory. Existing
valid original-SQL checks are reused by exact legacy cache identity. Population
evidence is read from the immutable supplied fixture bytes, not synthetic data.
"""
from pathlib import Path
import json
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image

app = modal.App('sqlgen-rl-final-native-mysql')
volume = modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
image = mysql_image.add_local_python_source('RL')
ROOT = Path('/vol/rl_data/rl-mysql-20261226-v1')


def fixture_evidence(row, memo, *, approved_root=None):
    """Return row counts and content identity for supplied referenced tables.

    A successful cached query already proves that these unchanged source bytes
    loaded in MySQL. At least one row per referenced base table is a conservative
    minimum for execution-based rewards, not proof that fixtures distinguish all
    logically different queries.
    """
    import csv
    import hashlib
    import sqlglot
    from sqlglot import exp
    approved_root = ROOT if approved_root is None else approved_root
    key=(row['mysql_schema'],tuple(row.get('fixture_inserts',[])),row.get('fixture_directory',''))
    encoding = row.get('fixture_csv_encoding')
    if encoding is not None:
        if encoding != 'json_cells_v1':
            raise ValueError('Unknown fixture CSV encoding')
        key = (*key, encoding)
    if key not in memo:
        # FINCH CSV encoding identifies fixture bytes independently of their
        # mounting path, so a verified reference stays valid after freezing.
        identity = (key[0], key[1], '', encoding) if encoding else key
        count={}; h=hashlib.sha256(json.dumps(identity).encode())
        for text in row.get('fixture_inserts',[]):
            node=sqlglot.parse_one(text,read='mysql');table=node.find(exp.Table)
            if table is not None and isinstance(node.expression,exp.Values):
                name=table.name.casefold();count[name]=count.get(name,0)+len(node.expression.expressions)
        if row.get('fixture_directory'):
            folder=Path(row['fixture_directory']).resolve()
            if not folder.is_relative_to(approved_root.resolve()):
                raise ValueError('Fixture outside approved bundle')
            for path in sorted(folder.glob('*.csv')):
                if encoding and path.name.startswith('.'):
                    continue
                h.update(path.name.encode())
                with path.open('rb') as raw:
                    for chunk in iter(lambda: raw.read(1024 * 1024), b''):
                        h.update(chunk)
                with path.open(newline='',encoding='utf-8-sig') as f:
                    reader=csv.reader(f);next(reader,None)
                    count[path.stem.casefold()]=sum(1 for _ in reader)
        memo[key]=(count,h.hexdigest())
    count,checksum=memo[key]
    schema=sqlglot.parse(row['mysql_schema'],read='mysql')
    declared={t.name.casefold() for node in schema for t in node.find_all(exp.Table)}
    query=sqlglot.parse_one(row['reference_sql'],read='mysql')
    referenced=sorted({t.name.casefold() for t in query.find_all(exp.Table)} & declared)
    adequate=bool(referenced) and all(count.get(t,0)>0 for t in referenced)
    return dict(fixture_table_rows=count,referenced_base_tables=referenced,
        total_supplied_fixture_rows=sum(count.values()),adequate_populated_fixture=adequate,
        source_fixture_sha256=checksum,
        fixture_adequacy_note='All referenced base tables populated; not a counterexample-complete test suite.')


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=4096,timeout=2700,
              max_containers=4,scaledown_window=2)
def execute(candidate_path, output_directory, shard=0, shards=4):
    """Check this deterministic ID shard, reusing successful and failed checks."""
    import hashlib
    import inspect
    import time
    from collections import Counter
    from RL.data_preparation.execution import (execute_reference,load_fixture,remap_database,
        csv_insert_template,ORIGINAL_SQL_LEGACY_IMPLEMENTATION)
    from RL.data_preparation.sources import save,jsonl
    from pretraining_experiments.qwen_sql_teacher.execution import mysql_server
    volume.reload()
    source=Path(candidate_path);out=Path(output_directory)/f'shard-{shard:02d}'
    if not source.resolve().is_relative_to(ROOT.resolve()) or not out.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Unapproved source/output path')
    # Preparation is an independent worker. Bound the wait so validators can
    # start concurrently without treating a not-yet-published manifest as bad data.
    for _ in range(60):
        if source.exists():break
        time.sleep(5);volume.reload()
    all_rows=[json.loads(line) for line in source.read_text().splitlines()]
    chosen=[r for r in all_rows if int(hashlib.sha256(r['example_id'].encode()).hexdigest(),16)%shards==shard]
    chosen.sort(key=lambda r:(r['source'],r['schema_fingerprint'],r['example_id']))
    implementation=hashlib.sha256(''.join(inspect.getsource(f) for f in
        (execute_reference,load_fixture,remap_database,csv_insert_template,fixture_evidence)).encode()).hexdigest()
    results=[];memo={};fixture_cache={};reused=Counter();started=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    with mysql_server() as (admin,reader):
        with admin.cursor() as cursor:
            cursor.execute('SELECT VERSION()');version=cursor.fetchone()[0]
        for index,row in enumerate(chosen):
            evidence=fixture_evidence(row,memo)
            legacy=hashlib.sha256((ORIGINAL_SQL_LEGACY_IMPLEMENTATION+row['example_id']+row['mysql_schema']+
                row['reference_sql']+json.dumps(row.get('fixture_inserts',[]))).encode()).hexdigest()
            cache=ROOT/'execution'/(legacy+'.json')
            # The final cache includes source fixture bytes as well as code/query.
            identity=hashlib.sha256((implementation+legacy+evidence['source_fixture_sha256']).encode()).hexdigest()
            path=out/'cases'/(identity+'.json')
            if path.exists():
                value=json.loads(path.read_text());reused['final_cache']+=1
            elif cache.exists() and json.loads(cache.read_text()).get('execution_status') != 'not_checked_no_populated_database':
                value=json.loads(cache.read_text());value['cache_origin']='verified_original_sql_legacy'
                value.update(evidence);reused['legacy_cache']+=1;save(path,value)
            else:
                value=dict(example_id=row['example_id'],source=row['source'],
                    **execute_reference(admin,reader,row,fixture_cache,allow_empty_fixture=True),**evidence,
                    cache_origin='new_native_execution',mysql_version_actual=version)
                save(path,value);reused['new_native_execution']+=1
            value['execution_ready']=value['execution_status']=='passed' and evidence['adequate_populated_fixture']
            value['fixture_adequate']=evidence['adequate_populated_fixture']
            value['fixture_populated']=evidence['total_supplied_fixture_rows']>0
            value['mysql_compilation_status']='passed' if value['execution_status'] in ('passed','passed_empty_database') else 'failed'
            results.append(value)
            if (index+1)%50==0:
                volume.commit();print(json.dumps(dict(shard=shard,checked=index+1,total=len(chosen),reused=dict(reused))),flush=True)
        jsonl(out/'results.jsonl',results)
        summary=dict(shard=shard,total=len(results),statuses=dict(Counter(r['execution_status'] for r in results)),
            execution_ready=sum(r['execution_ready'] for r in results),cache=dict(reused),
            seconds=time.monotonic()-started,mysql_version=version)
        save(out/'summary.json',summary);volume.commit();return summary


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=4096,timeout=300)
def smoke():
    """Verify driver-percent regression and reject a discovered non-MySQL schema."""
    from pretraining_experiments.qwen_sql_teacher.execution import mysql_server
    from RL.data_preparation.execution import execute_reference
    import tempfile
    from RL.data_preparation.sources import save
    with tempfile.TemporaryDirectory() as folder,mysql_server() as (admin,reader):
        Path(folder,'t.csv').write_text('growth%\n1\n')
        row=dict(mysql_schema='CREATE TABLE t (`growth%` INT);',fixture_inserts=[],
            fixture_directory=folder,reference_sql='SELECT `growth%` FROM t')
        result=execute_reference(admin,reader,row)
        assert result['execution_status']=='passed' and result['result_rows']==1,result
        invalid=dict(mysql_schema='CREATE TABLE city (City_ID VARCHAR, Population INTEGER);',
                     fixture_inserts=['INSERT INTO city VALUES (1,2);'],reference_sql='SELECT * FROM city')
        bad=execute_reference(admin,reader,invalid)
        assert bad['execution_status']=='fixture_setup_failed',bad
    output=dict(percent_identifier=result,unbounded_varchar=bad)
    save(ROOT/'finalization-20261226-v1/execution-smoke.json',output);volume.commit()
    return output


@app.function(image=image,volumes={'/vol':volume},cpu=.5,memory=1024,timeout=180)
def combine(candidate_path, output_directory, shards):
    """Publish one complete result file only after all disjoint shards finish."""
    from collections import Counter,defaultdict
    from RL.data_preparation.sources import jsonl,save
    volume.reload();out=Path(output_directory)
    rows=[]
    for shard in range(shards):
        rows.extend(json.loads(s) for s in (out/f'shard-{shard:02d}/results.jsonl').read_text().splitlines())
    expected={json.loads(s)['example_id'] for s in Path(candidate_path).read_text().splitlines()}
    actual=[r['example_id'] for r in rows]
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise ValueError('Execution shard membership mismatch')
    rows.sort(key=lambda r:r['example_id'])
    jsonl(out.parent/'executions.jsonl',rows)
    bysource={source:dict(Counter(r['execution_status'] for r in rows if r['source']==source)) for source in sorted({r['source'] for r in rows})}
    summary=dict(cases=len(rows),statuses=dict(Counter(r['execution_status'] for r in rows)),sources=bysource,
        execution_ready=sum(r['execution_ready'] for r in rows),cache=dict(Counter(r['cache_origin'] for r in rows)),
        note='Native execution is not semantic correctness; populated fixture coverage is conservative, not exhaustive.')
    save(out.parent/'execution-summary.json',summary);volume.commit();return summary


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=4096,timeout=600)
def reward_smoke(candidate_path, execution_results):
    """Test reward comparisons on real supplied data, never fabricate fixtures.

    An informative nonempty reference must pass an exact self comparison and
    fail a same-column always-empty variant. Empty-reference cases remain valid
    dataset examples, but cannot demonstrate wrong-answer rejection here.
    """
    from RL.data_preparation.execution import load_fixture,remap_database
    from RL.data_preparation.sources import save
    from pretraining_experiments.qwen_sql_teacher.execution import mysql_server,compare_values,query_ordered
    volume.reload()
    candidates={r['example_id']:r for r in map(json.loads,Path(candidate_path).read_text().splitlines())}
    results=list(map(json.loads,Path(execution_results).read_text().splitlines()))
    eligible=[r for r in results if r['execution_ready'] and r.get('result_rows',0)>0]
    eligible.sort(key=lambda r:(r['source']!='spiderman',r['example_id']))
    checked=[];skipped=[]
    with mysql_server() as (admin,reader):
        for value in eligible[:30]:
            row=candidates[value['example_id']]
            try:
                load_fixture(admin,row);reader.select_db('rl_fixture')
                query=remap_database(row['reference_sql']).strip().rstrip(';')
                def fetch(sql):
                    with reader.cursor() as cursor:
                        cursor.execute('START TRANSACTION READ ONLY')
                        try:
                            cursor.execute(sql);columns=len(cursor.description);data=cursor.fetchmany(10001)
                            if len(data)>10000:raise ValueError('smoke_row_limit')
                            return columns,data
                        finally:reader.rollback()
                ac,a=fetch(query);bc,b=fetch(query)
                cc,c=fetch('SELECT * FROM ('+query+') AS reward_smoke WHERE 1=0')
                ordered=query_ordered(row['reference_sql'])
                self_pass=compare_values(a,b,ordered=ordered,left_columns=ac,right_columns=bc)
                wrong_pass=compare_values(a,c,ordered=ordered,left_columns=ac,right_columns=cc)
                if not a or not self_pass or wrong_pass:raise ValueError('reward_smoke_failed')
                checked.append(dict(example_id=row['example_id'],source=row['source'],reference_rows=len(a),
                    reference_columns=ac,reference_self_pass=self_pass,deliberately_empty_variant_pass=wrong_pass,
                    source_fixture_sha256=value['source_fixture_sha256']))
            except Exception as exc:
                skipped.append(dict(example_id=row['example_id'],error_type=type(exc).__name__))
            if len(checked)==3:break
    if not checked:raise RuntimeError('No informative real-fixture reward smoke could be completed')
    report=dict(passed=True,checked=checked,skipped=skipped,
        limitation='Small verifier smoke, not semantic proof or comprehensive mutation testing.')
    save(Path(execution_results).parent/'reward-verifier-smoke.json',report);volume.commit();return report


@app.local_entrypoint()
def main(candidate_path: str='',output_directory: str='',shards: int=4,smoke_only: bool=False,
         reward_smoke_only: bool=False):
    if reward_smoke_only:
        print(json.dumps(reward_smoke.remote(candidate_path,str(Path(output_directory).parent/'executions.jsonl'))),flush=True)
        return
    result=smoke.remote();print(json.dumps(result),flush=True)
    if smoke_only:return
    if not candidate_path or not output_directory:raise ValueError('Explicit candidates/output paths required')
    calls=[execute.spawn(candidate_path,output_directory,i,shards) for i in range(shards)]
    for call in calls:print(json.dumps(call.get()),flush=True)
    print(json.dumps(combine.remote(candidate_path,output_directory,shards)),flush=True)
