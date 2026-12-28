"""Execute provided fixtures on a no-network MySQL server with a read-only reader."""
import csv
import hashlib
import inspect
import json
from pathlib import Path
import time
import sqlglot
from sqlglot import exp
from .sources import save, rows, jsonl
from .dedup import split
from data.ingest_mysql_benchmarks import statements

# Captured before the CSV-template-only bug fix below. These cached results used
# original SQL bytes and native MySQL, and remain valid for unchanged pinned
# fixtures. Earlier AST-serialization implementations have different hashes and
# are deliberately not eligible for reuse.
ORIGINAL_SQL_LEGACY_IMPLEMENTATION = 'e0972d50271d6e5faf7eabfd0d997258ec4d5cefeaac7a09e2c308a3aff561d1'


def csv_insert_template(table, columns):
    """Escape percent signs only in the driver's parameterized identifier text.

    PyMySQL's executemany formats the prefix too: a source column `growth%`
    must be written as `growth%%` in this template so the server receives the
    exact original identifier. Value placeholders remain `%s`.
    """
    quote = lambda value: '`'+value.replace('`','``').replace('%','%%')+'`'
    return f'INSERT INTO {quote(table)} ({",".join(map(quote, columns))}) VALUES ({",".join(["%s"]*len(columns))})'


def remap_database(text):
    """Change only source database qualifiers using parser token offsets.

    Never serialize the query AST for execution. SQLGlot can transpile unsupported
    syntax during serialization, which would accidentally validate a repaired
    query instead of the author's reference. All other source bytes stay intact.
    """
    node = sqlglot.parse_one(text, read='mysql')
    replacements = set()
    for kind in (exp.Table, exp.Column):
        for item in node.find_all(kind):
            identifier = item.args.get('db')
            if identifier is not None:
                if 'start' not in identifier.meta or 'end' not in identifier.meta:
                    raise ValueError('Cannot safely remap a database qualifier')
                replacements.add((identifier.meta['start'], identifier.meta['end']))
    for start, end in sorted(replacements, reverse=True):
        text = text[:start]+'`rl_fixture`'+text[end+1:]
    return text


def load_fixture(admin, row):
    """Load only supplied CREATE/INSERT or CSV data into this container's schema.

    No SQLite conversion or synthetic rows are introduced. Qualified names in
    execution copies are redirected to the isolated scratch database. The source
    query/schema and original downloads remain unchanged in the dataset.
    """
    definitions = statements(row['mysql_schema'])
    with admin.cursor() as cursor:
        cursor.execute('DROP DATABASE IF EXISTS rl_fixture')
        cursor.execute('CREATE DATABASE rl_fixture')
        cursor.execute('USE rl_fixture')
        cursor.execute('SET FOREIGN_KEY_CHECKS=0')
        for text in definitions:
            node = sqlglot.parse_one(text, read='mysql')
            if not isinstance(node, exp.Create) or node.kind != 'TABLE':
                raise ValueError('Only CREATE TABLE may initialize a fixture')
            cursor.execute(remap_database(text))
        for text in row.get('fixture_inserts', []):
            node = sqlglot.parse_one(text, read='mysql')
            if not isinstance(node, exp.Insert) or not isinstance(node.expression, exp.Values):
                raise ValueError('Only supplied literal INSERT fixtures are allowed')
            cursor.execute(remap_database(text))
        if row.get('fixture_directory'):
            for path in sorted(Path(row['fixture_directory']).glob('*.csv')):
                # Official CSV headers name columns. Parameters carry raw cell
                # values safely, never interpolate them into executable SQL.
                with path.open(newline='', encoding='utf-8-sig') as stream:
                    reader = csv.reader(stream)
                    columns = next(reader)
                    table = path.stem
                    query = csv_insert_template(table, columns)
                    values = []
                    for line in reader:
                        values.append(tuple(None if value in ('','NULL','\\N') else value for value in line))
                        if len(values) == 250:
                            cursor.executemany(query, values)
                            values = []
                    if values:
                        cursor.executemany(query, values)
        cursor.execute('SET FOREIGN_KEY_CHECKS=1')


def execute_reference(admin, reader, row, fixture_cache=None, allow_empty_fixture=False):
    """Return execution metadata, with infrastructure errors kept separate."""
    import pymysql
    supplied = bool(row.get('fixture_inserts') or row.get('fixture_directory'))
    if not supplied and not allow_empty_fixture:
        return dict(execution_status='not_checked_no_populated_database', semantic_status='not_reviewed')
    phase = 'fixture_setup'
    try:
        key = hashlib.sha256((row['mysql_schema']+json.dumps(row.get('fixture_inserts', []))+
                              row.get('fixture_directory', '')).encode()).hexdigest()
        if fixture_cache is None or fixture_cache.get('key') != key:
            if fixture_cache is not None:
                fixture_cache.clear()
            load_fixture(admin, row)
            if fixture_cache is not None:
                fixture_cache['key'] = key
        reader.select_db('rl_fixture')
        phase = 'reference_execution'
        with reader.cursor() as cursor:
            cursor.execute('START TRANSACTION READ ONLY')
            try:
                cursor.execute(remap_database(row['reference_sql']))
                count = 0
                while True:
                    batch = cursor.fetchmany(1000)
                    count += len(batch)
                    if not batch:
                        break
                    if count > 100_000:
                        raise ValueError('result_row_limit')
                columns = len(cursor.description)
            finally:
                reader.rollback()
        return dict(execution_status='passed' if supplied else 'passed_empty_database', result_rows=count, result_columns=columns,
                    semantic_status='not_reviewed', mysql_version='8.4.13',
                    qualification='Supplied database qualifiers remapped only in the isolated execution copy')
    except (pymysql.Error, ValueError, sqlglot.errors.SqlglotError) as error:
        code = error.args[0] if isinstance(error, pymysql.Error) else None
        if isinstance(code, int) and 2000 <= code < 3000:
            raise RuntimeError('MySQL infrastructure error') from error
        return dict(execution_status=phase+'_failed', error_code=code, error=str(error)[:1500],
                    semantic_status='not_reviewed')


def execute_selected(root, admin, reader, commit=lambda: None):
    """Bound execution to the proposed final split and audit, not the full downloads."""
    root = Path(root)
    candidates = [r for _, r in rows(root/'prepared/candidates.jsonl')]
    selected = {r['example_id']:r for r in candidates}
    selected.update({r['example_id']:r for _,r in rows(root/'audit/examples.jsonl')})
    directory = root/'execution'
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    fixture_cache = {}
    started = time.monotonic()
    implementation = hashlib.sha256((inspect.getsource(load_fixture)+inspect.getsource(execute_reference)).encode()).hexdigest()
    # Grouping only changes fixture locality, not sample membership or splits.
    for index, row in enumerate(sorted(selected.values(), key=lambda r:(r['source'], r['schema_fingerprint'], r['example_id']))):
        key = hashlib.sha256((implementation+row['example_id']+row['mysql_schema']+row['reference_sql']+
                              json.dumps(row.get('fixture_inserts', []))).encode()).hexdigest()
        path = directory/(key+'.json')
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = dict(example_id=row['example_id'], source=row['source'], **execute_reference(admin, reader, row, fixture_cache))
            save(path, result)
        results.append(result)
        if (index+1)%25 == 0:
            commit()
            print(f'Provided-fixture execution {index+1}/{len(selected)}', flush=True)
    jsonl(root/'execution/results.jsonl', results)
    save(root/'execution/summary.json', dict(cases=len(results), seconds=time.monotonic()-started,
         note='Execution success is not semantic correctness. No synthetic fixture construction.'))
    commit()
    return dict(cases=len(results), seconds=time.monotonic()-started)
