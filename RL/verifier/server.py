"""Reuse preparation fixtures in one no-network, file-disabled MySQL server."""
from contextlib import contextmanager
from pathlib import Path
import csv
import json
import os
import pwd
import secrets
import subprocess
import tempfile
import time
import pymysql
from sqlglot import exp
import sqlglot
from data.ingest_mysql_benchmarks import statements
from RL.data_preparation.execution import csv_insert_template
from pretraining_experiments.qwen_sql_teacher.execution import MYSQL_MODE
from .policy import rewrite_database, DENIED


@contextmanager
def mysql_server():
    """Same MySQL8.4 bootstrap as preparation, with stricter server boundaries.

    Root exists only on the private Unix socket. No globally granted reader is
    created; fixture-specific users are installed by load_database below.
    """
    with tempfile.TemporaryDirectory(prefix='rl1-mysql-') as folder:
        path=Path(folder)
        account=pwd.getpwnam('mysql')
        os.chown(path,account.pw_uid,account.pw_gid)
        init=subprocess.run(['mysqld','--no-defaults','--initialize-insecure','--user=mysql',
            '--datadir='+str(path/'data')],capture_output=True)
        if init.returncode:raise RuntimeError('MySQL initialization failed')
        with (path/'server.log').open('w') as log:
            process=subprocess.Popen(['mysqld','--no-defaults','--user=mysql','--datadir='+str(path/'data'),
                '--socket='+str(path/'server.sock'),'--pid-file='+str(path/'server.pid'),
                '--skip-networking','--secure-file-priv=NULL','--local-infile=0','--event-scheduler=OFF',
                '--skip-log-bin','--max-connections=64','--max-allowed-packet=16777216',
                '--innodb-buffer-pool-size=268435456','--sql-mode='+MYSQL_MODE],stdout=log,stderr=log)
            admin=None
            try:
                for _ in range(120):
                    try:
                        admin=pymysql.connect(user='root',unix_socket=str(path/'server.sock'),autocommit=True)
                        break
                    except pymysql.Error:time.sleep(.25)
                if admin is None:raise RuntimeError('MySQL startup failed')
                yield admin,str(path/'server.sock'),process
            finally:
                if admin:admin.close()
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait()


def load_database(admin,row,database,user):
    """Load supplied DDL/literal INSERT/CSV once; grant SELECT on this DB only."""
    password=secrets.token_urlsafe(24)
    quote=lambda s:'`'+s.replace('`','``')+'`'
    with admin.cursor() as cursor:
        cursor.execute('CREATE DATABASE '+quote(database));cursor.execute('USE '+quote(database))
        cursor.execute('SET FOREIGN_KEY_CHECKS=0')
        for text in statements(row['mysql_schema']):
            node=sqlglot.parse_one(text,read='mysql')
            if not isinstance(node,exp.Create) or node.kind!='TABLE' or node.args.get('expression'):
                raise ValueError('Unsupported supplied DDL')
            cursor.execute(rewrite_database(text,database))
        for text in row.get('fixture_inserts',[]):
            node=sqlglot.parse_one(text,read='mysql')
            if not isinstance(node,exp.Insert) or not isinstance(node.expression,exp.Values) or node.find(exp.Query):
                raise ValueError('Unsupported supplied INSERT')
            if any((f.name if isinstance(f,exp.Anonymous) else f.sql_name()).upper() in DENIED for f in node.find_all(exp.Func)):
                raise ValueError('Unsafe fixture function')
            cursor.execute(rewrite_database(text,database))
        if row.get('fixture_directory'):
            for path in sorted(Path(row['fixture_directory']).glob('*.csv')):
                if row.get('fixture_csv_encoding') and path.name.startswith('.'):
                    continue
                with path.open(newline='',encoding='utf-8-sig') as stream:
                    reader=csv.reader(stream);columns=next(reader)
                    query=csv_insert_template(path.stem,columns);batch=[]
                    for values in reader:
                        if row.get('fixture_csv_encoding') == 'json_cells_v1':
                            # The escaping layer distinguishes SQL NULL from a
                            # literal empty string or the text "NULL".
                            batch.append(tuple(json.loads(value) for value in values))
                        else:
                            batch.append(tuple(None if v in ('','NULL','\\N') else v for v in values))
                        if len(batch)==250:cursor.executemany(query,batch);batch=[]
                    if batch:cursor.executemany(query,batch)
        cursor.execute('SET FOREIGN_KEY_CHECKS=1')
        cursor.execute('CREATE USER %s@localhost IDENTIFIED BY %s',(user,password))
        cursor.execute('GRANT SELECT ON '+quote(database)+'.* TO %s@localhost',(user,))
    return dict(database=database,user=user,password=password)
