"""Compare original and teacher answers on identical isolated MySQL fixtures."""
from collections import Counter
from datetime import date, datetime, time
from decimal import Decimal
import json
import math

from .core import canonical_sql

MAX_ROWS = 10000
MYSQL_MODE = 'ANSI_QUOTES,ONLY_FULL_GROUP_BY,STRICT_TRANS_TABLES,NO_ENGINE_SUBSTITUTION'


def cell_key(value):
    """Normalize returned values without ignoring NULLs, types, or numeric error.

    SQL aggregate result types can differ: integer 1, Decimal('1.00'), and float
    1.0 compare equal. No tolerance rounds away different numeric values. Text
    remains case-sensitive; column aliases are deliberately not compared.
    """
    if value is None:
        return ('null', '')
    if isinstance(value, (int, float, Decimal)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError('nonfinite_result')
        number = Decimal(str(value))
        if not number.is_finite():
            raise ValueError('nonfinite_result')
        text = format(number, 'f')
        if '.' in text:
            text = text.rstrip('0').rstrip('.')
        return ('number', '0' if number == 0 else text)
    if isinstance(value, bytes):
        return ('bytes', value.hex())
    if isinstance(value, (datetime, date, time)):
        return (type(value).__name__, value.isoformat())
    # MySQL TIME can be a timedelta; its type tag distinguishes it from text.
    return (type(value).__name__, str(value))


def compare_values(left, right, *, ordered, left_columns, right_columns):
    """Compare column positions and duplicate-aware rows, optionally in order.

    Empty results still have a column count. ORDER BY on the original outer
    query requires the same row sequence; otherwise compare multisets. Ties in
    ordered queries are conservative exact matches, not an equivalence proof.
    """
    def keys(rows):
        return [tuple(cell_key(v) for v in row) for row in rows]
    a, b = keys(left), keys(right)
    return left_columns == right_columns and (a == b if ordered else Counter(a) == Counter(b))


def query_ordered(query):
    """Use the original query's outer ORDER BY, not ordering in a subquery."""
    import sqlglot
    node = sqlglot.parse_one(canonical_sql(query), read='mysql')
    while isinstance(node, sqlglot.exp.Subquery):
        node = node.this
    return bool(node.args.get('order'))


def execute_pair(admin, reader, context, reference, teacher):
    """Build one scratch schema, then execute both guarded targets read-only.

    admin/reader are connections to this container's ephemeral server. Shared
    service credentials are never used. Every query runs after the SAME literal
    CREATE/INSERT fixture setup; nothing from either result is fed to Qwen.
    Errors/row limits are explicit failed comparisons, never silent agreement.
    """
    import pymysql
    from data.ingest_mysql_benchmarks import validate_sql, Rejected
    phase = 'fixture_setup'
    try:
        statements, _ = validate_sql(context, reference)
        phase = 'teacher_guard'
        validate_sql(context, teacher)
        phase = 'fixture_setup'
        with admin.cursor() as cur:
            cur.execute('DROP DATABASE IF EXISTS teacher_fixture')
            cur.execute('CREATE DATABASE teacher_fixture')
            cur.execute('USE teacher_fixture')
            for statement in statements:
                cur.execute(statement)
        reader.select_db('teacher_fixture')
        outputs = []
        for label, query in [('reference', reference), ('teacher', teacher)]:
            phase = label + '_execution'
            with reader.cursor() as cur:
                cur.execute('START TRANSACTION READ ONLY')
                try:
                    cur.execute(query)
                    columns = len(cur.description)
                    rows = cur.fetchmany(MAX_ROWS + 1)
                    if len(rows) > MAX_ROWS:
                        raise ValueError(label + '_row_limit')
                    outputs.append((columns, rows))
                finally:
                    reader.rollback()
        (ac, a), (bc, b) = outputs
        ordered = query_ordered(reference)
        equal = compare_values(a, b, ordered=ordered, left_columns=ac, right_columns=bc)
        return dict(status='compared', equal=equal, ordered=ordered, reference_rows=len(a), teacher_rows=len(b),
                    reference_columns=ac, teacher_columns=bc, both_empty=not a and not b,
                    both_all_null=bool(a) and bool(b) and all(all(v is None for v in row) for row in a+b))
    except (pymysql.Error, ValueError) as error:
        infrastructure = isinstance(error, pymysql.Error) and isinstance(error.args[0],int) and 2000 <= error.args[0] < 3000
        return dict(status='infrastructure_error' if infrastructure else phase + '_error', equal=False,
                    error_code=error.args[0] if isinstance(error, pymysql.Error) else None,
                    reason=str(error))


def mysql_server():
    """Context manager for a no-network MySQL server with a SELECT-only reader."""
    from contextlib import contextmanager
    from pathlib import Path
    import subprocess
    import tempfile
    import time as clock
    import pymysql

    @contextmanager
    def running():
        with tempfile.TemporaryDirectory(prefix='qwen-mysql-') as folder:
            path = Path(folder)
            # Container config otherwise selects user=mysql before --user=root;
            # that user cannot enter tempfile's private 0700 parent directory.
            # Ignore image defaults and specify every server boundary explicitly.
            initialized = subprocess.run(['mysqld', '--no-defaults', '--initialize-insecure', '--user=root', '--datadir='+str(path/'data')],
                                         capture_output=True)
            if initialized.returncode:
                raise RuntimeError('MySQL initialization failed: '+initialized.stderr.decode(errors='replace')[-4000:])
            with (path/'server.log').open('w') as log:
                server = subprocess.Popen(['mysqld', '--no-defaults', '--user=root', '--datadir='+str(path/'data'),
                    '--socket='+str(path/'server.sock'), '--pid-file='+str(path/'server.pid'),
                    '--skip-networking', '--sql-mode='+MYSQL_MODE], stdout=log, stderr=log)
                admin = reader = None
                try:
                    for _ in range(120):
                        try:
                            admin = pymysql.connect(user='root', unix_socket=str(path/'server.sock'), autocommit=True)
                            break
                        except pymysql.Error:
                            clock.sleep(.5)
                    if admin is None:
                        raise RuntimeError('Ephemeral MySQL did not start: '+(path/'server.log').read_text()[-2000:])
                    with admin.cursor() as cur:
                        cur.execute("CREATE USER 'teacher_reader'@'localhost' IDENTIFIED BY ''")
                        cur.execute("GRANT SELECT ON *.* TO 'teacher_reader'@'localhost'")
                    reader = pymysql.connect(user='teacher_reader', unix_socket=str(path/'server.sock'),
                                             autocommit=True, read_timeout=10, cursorclass=pymysql.cursors.SSCursor)
                    with reader.cursor() as cur:
                        cur.execute('SET SESSION max_execution_time=5000')
                    yield admin, reader
                finally:
                    if reader is not None:
                        reader.close()
                    if admin is not None:
                        admin.close()
                    server.terminate()
                    try:
                        server.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        server.kill(); server.wait()
    return running()


def integration_check():
    """Check real-server equality semantics on seven tiny, known-answer pairs."""
    context = 'CREATE TABLE t (id INT); INSERT INTO t VALUES(1),(2);'
    cases = [
        ('different_sql_same_answer','SELECT SUM(id) FROM t','SELECT COUNT(*)+1 AS n FROM t',True),
        ('unordered_rows','SELECT id FROM t','SELECT id FROM t ORDER BY id DESC',True),
        ('ordered_rows','SELECT id FROM t ORDER BY id','SELECT id FROM t ORDER BY id DESC',False),
        ('duplicates','SELECT id FROM t','SELECT id FROM t UNION ALL SELECT id FROM t',False),
        ('both_empty','SELECT id FROM t WHERE id<0','SELECT id FROM t WHERE id>99',True),
        ('null_vs_zero','SELECT NULL','SELECT 0',False),
        ('missing_column','SELECT id FROM t','SELECT missing FROM t',False),
    ]
    results = []
    with mysql_server() as (admin,reader):
        for name,old,new,expected in cases:
            result = execute_pair(admin,reader,context,old,new)
            if name=='missing_column':
                assert result['status']=='teacher_execution_error', result
            else:
                assert result['status']=='compared' and result['equal']==expected, result
            results.append(dict(case=name,**result))
        with admin.cursor() as cur:
            cur.execute('SELECT VERSION()');version=cur.fetchone()[0]
    return dict(passed=True,mysql_version=version,cases=results)
