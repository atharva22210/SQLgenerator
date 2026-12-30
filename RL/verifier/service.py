"""Persistent fixture registry, split-specific typed caches and bounded batches."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass,asdict
import hashlib
import json
from pathlib import Path
import threading
import time
import pymysql
from sqlglot import exp
from sqlglot.errors import SqlglotError
from data.ingest_mysql_benchmarks import ROW_ERRORS
from pretraining_experiments.qwen_sql_teacher.execution import MYSQL_MODE
from RL.data_preparation.final_execution_launch import fixture_evidence
from .server import mysql_server,load_database
from .policy import guard,extract_sql,rewrite_database,typed_row,equal,requires_result_order,order_indices,UnsafeSQL,UnsupportedReference


@dataclass(frozen=True)
class Limits:
    workers:int=4
    query_ms:int=1000
    max_rows:int=1000
    max_bytes:int=4*1024*1024
    connect_seconds:int=3
    max_queue:int=256
    max_batch:int=128

    def __post_init__(self):
        if any(isinstance(v,bool) or not isinstance(v,int) or v<=0 for v in asdict(self).values()):
            raise ValueError('Limits must be positive integers')


class InfrastructureError(RuntimeError):pass
class QueryFailure(RuntimeError):pass
class ResourceLimit(QueryFailure):pass


def load_records(dataset):
    records=[]
    for split in ('train','validation'):
        for line in (Path(dataset)/(split+'.jsonl')).read_text().splitlines():
            if line.strip():records.append(dict(json.loads(line),verifier_split=split))
    return records


def sha(value):return hashlib.sha256(value.encode()).hexdigest()


class Verifier:
    """One server and bounded thread pool shared by every GPU caller.

    Initialization loads each unique supplied fixture once. Generated SQL never
    receives an admin connection. Fresh scoped connections per query prevent
    previous rollouts from leaving session state for later rollouts.
    """
    def __init__(self,records,cache_directory,limits=Limits(),*,fixture_evidence_fn=fixture_evidence):
        self.limits=limits;self.cache_directory=Path(cache_directory);self.records={}
        self.references={};self.unavailable={};self.fixtures={};self.ready=False
        self.stats={'cache_reused':0,'cache_created':0,'fixture_failures':0}
        self._server=mysql_server();self.admin,self.socket,self.mysql_process=self._server.__enter__()
        self.pool=ThreadPoolExecutor(max_workers=limits.workers,thread_name_prefix='sql-verifier')
        self.slots=threading.BoundedSemaphore(limits.workers+limits.max_queue)
        started=time.monotonic();memo={}
        try:
            with self.admin.cursor() as c:c.execute('SELECT VERSION()');self.mysql_version=c.fetchone()[0]
            for row in records:
                key=(row['verifier_split'],row['example_id'])
                if key in self.records:raise ValueError('Duplicate split/example registry key')
                self.records[key]=row
                try:
                    evidence=fixture_evidence_fn(row,memo)
                    if not evidence['adequate_populated_fixture']:
                        raise UnsupportedReference('inadequate_populated_fixture')
                    fixture=evidence['source_fixture_sha256'];row['_fixture_version']=fixture
                    if fixture not in self.fixtures:
                        name='rl_'+fixture[:24];user='r_'+fixture[:24]
                        credentials=load_database(self.admin,row,name,user)
                        self.fixtures[fixture]=credentials
                    row['_credentials']=self.fixtures[fixture]
                except (ValueError,pymysql.Error,SqlglotError) as exc:
                    reason='fixture_initialization_'+type(exc).__name__
                    if row.get('fixture_csv_encoding') and isinstance(exc,pymysql.Error):
                        reason+='_'+str(exc.args[0])
                    self.unavailable[key]=reason
                    self.stats['fixture_failures']+=1
            with self.admin.cursor() as c:
                c.execute('SET GLOBAL super_read_only=ON')
                c.execute('SELECT @@secure_file_priv,@@local_infile,@@skip_networking')
                self.boundaries=c.fetchone()
            # Initialization may be concurrent, but each reference is computed at
            # most once per compatible cache key. Worker exceptions stay explicit.
            list(self.pool.map(self._prepare_reference,[k for k in self.records if k not in self.unavailable]))
            self.ready=True;self.initialization_seconds=time.monotonic()-started
        except BaseException:
            self.close();raise

    def close(self):
        self.ready=False
        self.pool.shutdown(wait=True,cancel_futures=True)
        self._server.__exit__(None,None,None)

    def _connect(self,credentials):
        return pymysql.connect(unix_socket=self.socket,user=credentials['user'],password=credentials['password'],
            database=credentials['database'],autocommit=True,local_infile=False,
            connect_timeout=self.limits.connect_seconds,read_timeout=max(3,self.limits.query_ms/1000+2),
            write_timeout=self.limits.connect_seconds,cursorclass=pymysql.cursors.SSCursor)

    def _kill(self,connection_id):
        """Trusted watchdog only: kill an owned connection, never model-supplied IDs."""
        conn=pymysql.connect(unix_socket=self.socket,user='root',autocommit=True,
            connect_timeout=2,read_timeout=2,write_timeout=2)
        try:
            with conn.cursor() as cursor:
                try:cursor.execute('KILL QUERY '+str(int(connection_id)))
                except pymysql.Error as exc:
                    if exc.args[0]!=1094:raise
                # KILL is cooperative. Escalate to connection termination and
                # inspect PROCESSLIST rather than assuming a client timeout worked.
                for _ in range(10):
                    cursor.execute('SELECT COMMAND FROM information_schema.PROCESSLIST WHERE ID=%s',(connection_id,))
                    row=cursor.fetchone()
                    if not row or row[0]=='Sleep':return True
                    time.sleep(.02)
                try:cursor.execute('KILL CONNECTION '+str(int(connection_id)))
                except pymysql.Error as exc:
                    if exc.args[0]!=1094:raise
                for _ in range(20):
                    cursor.execute('SELECT ID FROM information_schema.PROCESSLIST WHERE ID=%s',(connection_id,))
                    if cursor.fetchone() is None:return True
                    time.sleep(.02)
                return False
        finally:conn.close()

    def _execute(self,row,sql):
        """Streaming read with server timer, watchdog and hard row/byte bounds.

        No SSCursor context manager is used: on overflow, draining an enormous
        remaining result would defeat the bound. Kill/close the connection instead.
        """
        executing_sql = False
        connection=None;cursor=None;timer=None;fired=threading.Event();kill_result=[]
        def expire():
            fired.set()
            try:kill_result.append(self._kill(connection.thread_id()))
            except Exception:kill_result.append(False)
        try:
            connection=self._connect(row['_credentials'])
            cursor=connection.cursor()
            cursor.execute('SET SESSION max_execution_time='+str(self.limits.query_ms))
            cursor.execute('SET SESSION transaction_read_only=ON')
            cursor.execute('START TRANSACTION READ ONLY')
            timer=threading.Timer(self.limits.query_ms/1000+.1,expire);timer.daemon=True;timer.start()
            execution_started=time.monotonic()
            statement = rewrite_database(sql,row['_credentials']['database'])
            executing_sql = True
            cursor.execute(statement)
            columns=len(cursor.description) if cursor.description else 0
            names=[d[0] for d in cursor.description] if cursor.description else []
            if not columns:raise QueryFailure('query_did_not_return_columns')
            output=[];size=0
            while True:
                value=cursor.fetchone()
                if value is None:break
                key=typed_row(value);size+=len(json.dumps(key,ensure_ascii=False).encode())
                if len(output)>=self.limits.max_rows or size>self.limits.max_bytes:
                    if not self._kill(connection.thread_id()):raise InfrastructureError('resource_limit_kill_unconfirmed')
                    raise ResourceLimit('result_row_limit' if len(output)>=self.limits.max_rows else 'result_byte_limit')
                output.append(key)
            if fired.is_set() or time.monotonic()-execution_started>=self.limits.query_ms/1000:
                raise ResourceLimit('query_timeout')
            return dict(columns=columns,column_names=names,rows=output,bytes=size)
        except pymysql.Error as exc:
            code=exc.args[0]
            # A session/connection failure says nothing about the answer, even
            # when the same error number would reject a user statement.
            if not executing_sql:
                raise InfrastructureError('mysql_setup_'+str(code)) from None
            if code in (3024,1317) or (fired.is_set() and kill_result and kill_result[0]):
                raise ResourceLimit('query_timeout') from None
            if fired.is_set() and kill_result and not kill_result[0]:
                raise InfrastructureError('query_termination_unconfirmed') from None
            # 1327 undeclared variable, 1525 invalid literal, 3029 aggregate
            # ORDER BY on a non-aggregate query. All reject the SQL itself.
            if code in ROW_ERRORS or code in (1044,1142,1143,1227,1327,1525,3029):
                raise QueryFailure('mysql_error_'+str(code)) from None
            raise InfrastructureError('mysql_unavailable_'+str(code)) from None
        except (ValueError,TypeError) as exc:
            raise QueryFailure('unsupported_result_value') from None
        finally:
            if timer:timer.cancel();timer.join()
            if connection:
                # A discarded/terminated stream must never be drained by the
                # driver's cursor/result destructors after its socket is closed.
                # These are private PyMySQL fields; the locked project version
                # is exercised by the native row/byte-limit regression tests.
                pending=getattr(cursor,'_result',None)
                if pending is not None:pending.unbuffered_active=False
                if cursor is not None:cursor.connection=None
                connection.close()

    def _retry_execute(self,row,sql,trace=None):
        for attempt in range(2):
            try:return self._execute(row,sql)
            except InfrastructureError as error:
                if attempt:raise
                # This dictionary belongs to one rollout, even under concurrent scoring.
                if trace is not None:
                    trace['retry_reason'] = str(error)
                time.sleep(.05)

    def _prepare_reference(self,key):
        row=self.records[key]
        try:
            tree=guard(row['reference_sql'],str(row.get('database_id') or ''))
            for query in tree.find_all(exp.Query):
                if query.args.get('limit') and not query.args.get('order'):
                    raise UnsupportedReference('unordered_limit_reference')
            for func in tree.find_all(exp.GroupConcat):
                if not func.find(exp.Order):raise UnsupportedReference('unordered_group_concat_reference')
            identity=dict(example_id=key[1],split=key[0],fixture=row['_fixture_version'],
                reference_sql=row['reference_sql'],mysql_version=self.mysql_version,sql_mode=MYSQL_MODE,
                query_ms=self.limits.query_ms,max_rows=self.limits.max_rows,max_bytes=self.limits.max_bytes,
                comparator='typed_exact_numeric_order_groups_v2',policy='read_only_v1')
            cache_key=sha(json.dumps(identity,sort_keys=True))
            path=self.cache_directory/key[0]/(cache_key+'.json')
            if path.exists():
                cached=json.loads(path.read_text())
                if cached.get('identity')!=identity or cached.get('result_sha256')!=sha(json.dumps(cached['result'],sort_keys=True)):
                    raise ValueError('reference_cache_integrity_failure')
                result=cached['result']
                self.stats['cache_reused']+=1
            else:
                result=self._retry_execute(row,row['reference_sql'])
                path.parent.mkdir(parents=True,exist_ok=True)
                value=dict(identity=identity,result=result,result_sha256=sha(json.dumps(result,sort_keys=True)))
                temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value));temporary.replace(path)
                self.stats['cache_created']+=1
            # The cache stores raw rows. Derive the ordering policy from the
            # current question even when reusing an older reference cache.
            require_order=requires_result_order(tree,row.get('question'))
            positions=order_indices(tree,result) if require_order else None
            self.references[key]=dict(result=result,ordered=require_order,order_indices=positions)
        except (UnsafeSQL,UnsupportedReference,ValueError,SqlglotError,QueryFailure) as exc:
            self.unavailable[key]=str(exc)
        except InfrastructureError as exc:self.unavailable[key]='infrastructure_'+str(exc)

    def verify_one(self,item,split):
        started=time.monotonic()
        result=dict(example_id=item.get('example_id'),rollout_id=item.get('rollout_id'),
            reward=None,execution_status='unavailable',failure_reason=None,extracted_sql='',format_compliant=False)
        key=(split,item.get('example_id'))
        try:
            if key not in self.references:
                result['failure_reason']=self.unavailable.get(key,'unknown_example_or_split')
                return result
            sql,compliant=extract_sql(item.get('response'));result.update(extracted_sql=sql,format_compliant=compliant)
            row=self.records[key];guard(sql,str(row.get('database_id') or ''))
            candidate=self._retry_execute(row,sql,result);reference=self.references[key]
            correct=equal(reference['result'],candidate,reference['ordered'],reference.get('order_indices'))
            result.update(reward=int(correct),execution_status='matched' if correct else 'mismatched',
                          failure_reason=None if correct else 'execution_result_mismatch')
        except (UnsafeSQL,UnsupportedReference) as exc:
            result.update(reward=0,execution_status='unsafe',failure_reason=str(exc))
        except SqlglotError:
            result.update(reward=0,execution_status='invalid',failure_reason='mysql_parse_error')
        except ResourceLimit as exc:
            result.update(reward=0,execution_status='resource_limit',failure_reason=str(exc))
        except QueryFailure as exc:
            result.update(reward=0,execution_status='invalid',failure_reason=str(exc))
        except InfrastructureError as exc:
            result.update(execution_status='unavailable',failure_reason=str(exc))
        finally:result['execution_latency_seconds']=time.monotonic()-started
        return result

    def verify_batch(self,items,split='train'):
        """One result per input, in order; bounded shared queue across GPU callers.

        Unavailable has reward=None: trainers must retry/defer it, never coerce it
        to a zero reward. A batch is at most128; two GPUs can submit concurrently.
        """
        if split not in ('train','validation'):raise ValueError('Unknown split')
        if not isinstance(items,(list,tuple)) or any(not isinstance(item,dict) for item in items):
            raise ValueError('Expected a list of rollout dictionaries')
        if len(items)>self.limits.max_batch:raise ValueError('Batch exceeds configured maximum')
        futures=[]
        def work(item):
            try:return self.verify_one(item,split)
            finally:self.slots.release()
        for item in items:
            if self.slots.acquire(blocking=False):futures.append(self.pool.submit(work,item))
            else:futures.append(dict(example_id=item.get('example_id'),rollout_id=item.get('rollout_id'),reward=None,
                execution_status='unavailable',failure_reason='queue_full',execution_latency_seconds=0.,extracted_sql='',format_compliant=False))
        return [future.result() if not isinstance(future,dict) else future for future in futures]

    def coverage(self):
        return dict(examples=len(self.records),ready=len(self.references),fixtures=len(self.fixtures),
            by_split={s:dict(total=sum(k[0]==s for k in self.records),ready=sum(k[0]==s for k in self.references)) for s in ('train','validation')},
            unavailable_reasons=dict(__import__('collections').Counter(self.unavailable.values())),cache=dict(self.stats),
            max_reference_rows=max((len(v['result']['rows']) for v in self.references.values()),default=0),
            max_reference_bytes=max((v['result']['bytes'] for v in self.references.values()),default=0),
            limits=asdict(self.limits),mysql_version=self.mysql_version,initialization_seconds=self.initialization_seconds,
            server_boundaries=dict(secure_file_priv=self.boundaries[0],local_infile=self.boundaries[1],skip_networking=self.boundaries[2]))

    def availability(self,split='train'):
        """Capability manifest separate from immutable datasets/sampling files."""
        if split not in ('train','validation'):raise ValueError('Unknown split')
        return [dict(example_id=k[1],available=k in self.references,
                     reason=self.unavailable.get(k)) for k in self.records if k[0]==split]
