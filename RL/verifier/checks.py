"""Native security/correctness tests and a representative batched benchmark."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import random
import resource
import tempfile
import time
import pymysql
from .service import Verifier,Limits,ResourceLimit


def native_tests():
    """Synthetic test fixtures live only in this test server, never the dataset."""
    schema='CREATE TABLE t(x INT, s VARCHAR(8));'
    inserts=["INSERT INTO t VALUES (1,'a'),(1,'a'),(2,NULL),(3,'c');"]
    queries={'sum':'SELECT SUM(x) FROM t','rows':'SELECT x,s FROM t',
             'ordered':'SELECT x,s FROM t ORDER BY x,s','empty':'SELECT x FROM t WHERE x<0',
             'qualified':'SELECT source.t.x FROM source.t'}
    records=[dict(example_id=k,verifier_split='train',mysql_schema=schema,fixture_inserts=inserts,
        reference_sql=q,database_id='source') for k,q in queries.items()]
    records.append(dict(example_id='other',verifier_split='validation',mysql_schema='CREATE TABLE u(v INT);',
        fixture_inserts=['INSERT INTO u VALUES(8);'],reference_sql='SELECT v FROM u',database_id='other'))
    records.append(dict(example_id='volatile',verifier_split='train',mysql_schema=schema,fixture_inserts=inserts,
        reference_sql='SELECT RAND() FROM t',database_id='source'))
    tests=[]
    with tempfile.TemporaryDirectory() as directory:
        v=Verifier(records,directory,Limits(max_rows=32,max_bytes=4096))
        try:
            assert len(v.references)==6,v.coverage()
            cases=[('sum','SELECT SUM(x) FROM t',1),('sum','SELECT COUNT(*)+3 FROM t',1),
                   ('sum','SELECT 0',0),('sum','SELECT FROM',0),('sum','DELETE FROM t',0),
                   ('sum','SELECT 1; SELECT 2',0),('sum','SELECT * FROM other.u',0),
                   ('rows','SELECT x,s FROM t ORDER BY x DESC,s',1),
                   ('rows','SELECT DISTINCT x,s FROM t',0),
                   ('ordered','SELECT x,s FROM t ORDER BY x DESC,s',0),
                   ('empty','SELECT x FROM t WHERE x>99',1),('empty','SELECT x,s FROM t WHERE x>99',0)]
            batch=[dict(example_id=k,rollout_id=i,response='<sql>'+q+'</sql>') for i,(k,q,_) in enumerate(cases)]
            results=v.verify_batch(batch)
            for case,result in zip(cases,results,strict=True):
                assert result['reward']==case[2],(case,result)
                tests.append(dict(case=case[1],status=result['execution_status'],passed=True))
            assert v.verify_batch([dict(example_id='volatile',response='SELECT 1')])[0]['reward'] is None
            row=v.records[('train','sum')]
            # Bypass the parser AND the read-only transaction wrapper. MySQL's
            # database-scoped SELECT-only account must independently block writes.
            connection=v._connect(row['_credentials']);denied=[]
            try:
                with connection.cursor() as cursor:
                    other=v.records[('validation','other')]['_credentials']['database']
                    for query in ["INSERT INTO t VALUES(99,'z')",'DELETE FROM t','DROP TABLE t',
                                  'CREATE TABLE evil(x INT)','SELECT * FROM `'+other+'`.u',
                                  "SELECT 1 INTO OUTFILE '/tmp/verifier-file-test'"]:
                        try:cursor.execute(query);raise AssertionError('Privilege bypass succeeded: '+query)
                        except pymysql.Error as exc:denied.append(dict(query=query,error_code=exc.args[0]))
            finally:connection.close()
            assert len(denied)==6
            # Streaming row/byte overflow must never reward truncated agreement.
            for query in ['SELECT a.x FROM t a CROSS JOIN t b CROSS JOIN t c',"SELECT REPEAT('x',5000)"]:
                result=v.verify_batch([dict(example_id='sum',response=query)])[0]
                assert result['execution_status']=='resource_limit',result
            expensive='SELECT SUM(a.x*b.x*c.x) FROM '+' CROSS JOIN '.join('t '+x for x in 'abcdefghijkl')
            started=time.monotonic();result=v.verify_batch([dict(example_id='sum',response=expensive)])[0]
            elapsed=time.monotonic()-started
            assert result['execution_status']=='resource_limit' and elapsed<3,result
            # SLEEP is blocked publicly; bypass only here to exercise the watchdog
            # if the server's SELECT timer does not interrupt a built-in wait.
            started=time.monotonic()
            # This test-only bypass raises MySQL's timer to5s, forcing the1.1s
            # watchdog to act. Public SQL rejects every optimizer hint.
            try:v._execute(row,'SELECT /*+ MAX_EXECUTION_TIME(5000) */ SLEEP(5)');raise AssertionError('Watchdog did not interrupt')
            except ResourceLimit:pass
            sleep_seconds=time.monotonic()-started
            with v.admin.cursor() as cursor:
                cursor.execute("SELECT COUNT(*) FROM information_schema.PROCESSLIST WHERE INFO LIKE '%%SLEEP(5)%%' AND ID<>CONNECTION_ID()")
                assert cursor.fetchone()[0]==0
            assert sleep_seconds<3
            items=[dict(example_id='sum',rollout_id=i,response='SELECT SUM(x) FROM t') for i in range(64)]
            with ThreadPoolExecutor(max_workers=2) as pool:
                outputs=list(pool.map(lambda _:v.verify_batch(items),range(2)))
            assert all([r['rollout_id'] for r in output]==list(range(64)) and all(r['reward']==1 for r in output) for output in outputs)
            coverage=v.coverage()
        finally:v.close()
        warm=Verifier(records,directory,Limits(max_rows=32,max_bytes=4096))
        try:
            assert warm.stats['cache_reused']==6 and warm.stats['cache_created']==0,warm.stats
            # Kill the actual server, not just a mocked exception. No zero reward
            # may be emitted for this transport/infrastructure failure.
            warm.mysql_process.terminate();warm.mysql_process.wait(timeout=5)
            unavailable=warm.verify_batch([dict(example_id='sum',response='SELECT SUM(x) FROM t')])[0]
            assert unavailable['execution_status']=='unavailable' and unavailable['reward'] is None,unavailable
        finally:warm.close()
    return dict(passed=True,cases=tests,privilege_bypass_denials=denied,
        expensive_query_seconds=elapsed,watchdog_sleep_seconds=sleep_seconds,
        concurrent_rollouts=128,cache_restart_reused=6,server_down_reward=None,coverage=coverage)


def _resources(pid):
    def rss(process):
        try:
            values=Path(f'/proc/{process}/status').read_text().splitlines()
            return next(int(s.split()[1])*1024 for s in values if s.startswith('VmRSS:'))
        except (OSError,StopIteration):return 0
    import os
    stats=resource.getrusage(resource.RUSAGE_SELF)
    try:
        ticks=Path(f'/proc/{pid}/stat').read_text().split()
        child_cpu=(int(ticks[13])+int(ticks[14]))/os.sysconf('SC_CLK_TCK')
    except OSError:child_cpu=0
    return dict(cpu_seconds=stats.ru_utime+stats.ru_stime+child_cpu,
        process_rss_bytes=rss(os.getpid()),mysql_rss_bytes=rss(pid),
        peak_python_rss_bytes=stats.ru_maxrss*1024,
        cgroup_memory_bytes=int(Path('/sys/fs/cgroup/memory.current').read_text()) if Path('/sys/fs/cgroup/memory.current').exists() else None)


def benchmark(verifier):
    """128 rollouts across real fixtures:64 equivalent,32 wrong,32 malformed."""
    keys=sorted(k for k in verifier.references if k[0]=='train');random.Random(42).shuffle(keys)
    if len(keys)<128:raise RuntimeError('Insufficient ready references for representative benchmark')
    items=[];expected=[]
    for i,key in enumerate(keys[:128]):
        sql=verifier.records[key]['reference_sql'].rstrip().removesuffix(';')
        if i%4==1:sql+=' /* equivalent whitespace/comment variant */'
        elif i%4==2:sql="SELECT 'rl_verifier_wrong_sentinel_2026'"
        elif i%4==3:sql='SELECT FROM'
        items.append(dict(example_id=key[1],rollout_id=i,response='<budget>zero</budget><sql>'+sql+'</sql>'))
        expected.append(1 if i%4<2 else 0)
    before=_resources(verifier.mysql_process.pid);started=time.monotonic()
    results=verifier.verify_batch(items);seconds=time.monotonic()-started
    after=_resources(verifier.mysql_process.pid)
    assert [r['rollout_id'] for r in results]==list(range(128))
    assert [r['reward'] for r in results]==expected,[(i,r) for i,r in enumerate(results) if r['reward']!=expected[i]]
    latency=sorted(r['execution_latency_seconds'] for r in results)
    return dict(batch_size=128,workers=verifier.limits.workers,batch_seconds=seconds,
        queries_per_second=128/seconds,per_query_p50_seconds=latency[63],per_query_p95_seconds=latency[121],
        per_query_max_seconds=max(latency),rewards_match_expectation=True,
        cpu_seconds=after['cpu_seconds']-before['cpu_seconds'],resources_after=after,
        unique_fixtures=len({verifier.records[k]['_fixture_version'] for k in keys[:128]}),
        coverage=verifier.coverage())
