"""Prepare populated single-table candidates from two pinned business SQL releases."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import sqlite3

import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp

from RL.data_preparation.validation import validate
from RL.external_source_profile.sources import TEXT, quote, write_fixture
from RL.gretel_rl_final.selection import operation_flags
from RL.verifier.policy import guard

NAMES = ('unused_filtered_gretel', 'shop_sql')
SQLITE_TYPES = {'INTEGER': ('BIGINT', 'INT'), 'REAL': ('DOUBLE', 'DOUBLE'),
                'TEXT': (TEXT, 'TEXT'), 'DATE': ('DATE', 'DATE')}


def save(path, rows):
    """Write JSONL metadata. Populated fixtures are stored separately once."""
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')


def typed_fixture(folder, key, inserts):
    with gzip.open(folder/(key+'.jsonl.gz'), 'wt', encoding='utf-8') as stream:
        for sql in inserts:
            stream.write(json.dumps(sql, ensure_ascii=False)+'\n')


def simple_query(sql, dialect):
    """Return one read-only SELECT on a single base table with simple operations."""
    trees = sqlglot.parse(sql, read=dialect)
    if len(trees) != 1:
        raise ValueError('expected_one_source_statement')
    [tree] = trees
    if not isinstance(tree, exp.Select) or any(tree.find(kind) for kind in
            (exp.Join, exp.Subquery, exp.CTE, exp.Window, exp.SetOperation, exp.Having)):
        raise ValueError('not_simple_single_table')
    tables = list(tree.find_all(exp.Table))
    if len(tables) != 1:
        raise ValueError('not_simple_single_table')
    [table] = tables
    if table.db or table.catalog:
        raise ValueError('qualified_source_table')
    return tree, table.name


def compact_query(sql, dialect):
    """Allow direct SELECTs with up to two simple joins for the expanded pool."""
    trees = sqlglot.parse(sql, read=dialect)
    if len(trees) != 1 or not isinstance(trees[0], exp.Select):
        raise ValueError('expected_readonly_select')
    [tree] = trees
    if any(tree.find(kind) for kind in (exp.Subquery, exp.CTE, exp.Window, exp.SetOperation)):
        raise ValueError('complex_query')
    tables = list(tree.find_all(exp.Table))
    if not 1 <= len(tables) <= 3 or any(t.catalog for t in tables):
        raise ValueError('table_count_or_catalog')
    if any(not j.args.get('on') and not j.args.get('using') for j in tree.find_all(exp.Join)):
        raise ValueError('unqualified_join')
    return tree, {t.name.casefold() for t in tables}


def released_identity(question, sql, context):
    """Publisher IDs are positional. Bind membership to the original task bytes."""
    return question, sql.strip().rstrip(';').rstrip(), context.strip().rstrip(';').rstrip()


def gretel(raw, shortlist, bundle, *, expanded=False):
    """Intersect the saved original-ID shortlist with confirmed execution-pass rows."""
    allowed = set(json.loads(shortlist.read_text())['postoffset_schema_disjoint_source_ids'])
    raw_rows = [row for row in pq.read_table(raw/'gretel-raw.parquet', columns=[
        'id', 'domain', 'sql_prompt', 'sql_context', 'sql']).to_pylist() if str(row['id']) in allowed]
    original = {released_identity(row['sql_prompt'], row['sql'], row['sql_context']):row for row in raw_rows}
    if len(original) != len(raw_rows):
        raise ValueError('Ambiguous original Gretel task identity')
    counts = Counter(shortlist=len(allowed), shortlist_in_raw=len(raw_rows))
    retained = []
    seen = set()
    with (raw/'pool-normalized.jsonl').open('rb') as stream:
        for line in stream:
            if b'"source": "gretel_synthetic"' not in line:
                continue
            item = json.loads(line)
            if item['source'] != 'gretel_synthetic':
                continue
            counts['published_gretel_rows'] += 1
            key = released_identity(item['question'], item['gold'], item.get('database_script') or '')
            row = original.get(key)
            if row is None or row['id'] in seen:
                continue
            seen.add(row['id'])
            counts['shortlist_execution_pass_intersection'] += 1
            sid = str(row['id'])
            try:
                if expanded:
                    _, referenced = compact_query(row['sql'], 'mysql')
                else:
                    simple_query(row['sql'], 'mysql')
                checked = validate(dict(example_id='gretel-execution:'+sid, source_id=sid,
                    source=NAMES[0], question=row['sql_prompt'], reference_sql=row['sql'],
                    mysql_schema=row['sql_context'], validation={}, domain=row['domain'],
                    publisher_id=item['id'], source_revision=item['revision']))
                tree = guard(checked['reference_sql'], checked['database_id'] or '')
                definitions = sqlglot.parse(checked['mysql_schema'], read='mysql')
                if len(definitions) != 1:
                    raise ValueError('not_single_table_schema')
                column_count = sum(isinstance(node, exp.ColumnDef) for node in definitions[0].this.expressions)
                if not 2 <= column_count <= 8:
                    raise ValueError('schema_width')
                inserts = checked.pop('fixture_inserts')
                if not inserts:
                    raise ValueError('unpopulated')
                statements = [sqlglot.parse_one(text, read='mysql') for text in inserts]
                values = [statement.expression for statement in statements]
                if expanded and not referenced.issubset({statement.find(exp.Table).name.casefold()
                                                         for statement in statements}):
                    raise ValueError('unpopulated_referenced_table')
                if not all(isinstance(value, exp.Values) and value.expressions for value in values):
                    raise ValueError('unpopulated_or_nonliteral')
                if (not expanded and not tree.find(exp.Where) and not tree.find(exp.AggFunc)
                        and not tree.find(exp.Order)):
                    raise ValueError('projection_only')
                fixture = 'filtered-gretel-'+sid
                typed_fixture(bundle/'fixtures', fixture, inserts)
                preview = inserts[:2]
                retained.append(dict(checked, fixture=fixture, tables=len(definitions), columns=column_count,
                    prompt_schema=checked['mysql_schema'], preview=preview,
                    fixture_rows=sum(len(value.expressions) for value in values),
                    operation_flags=operation_flags(checked['reference_sql'])))
            except (ValueError, sqlglot.errors.SqlglotError, AttributeError) as error:
                counts['excluded_'+str(error).splitlines()[0][:80]] += 1
    counts['eligible'] = len(retained)
    return retained, dict(counts)


def single_table(db, table, folder):
    """Copy complete original rows into a scoped SQLite control and MySQL INSERTs."""
    columns = db.execute(f'PRAGMA table_info({quote(table)})').fetchall()
    fields = [(c[1], c[2]) for c in columns]
    cells = db.execute(f'SELECT * FROM {quote(table)}').fetchall()
    scoped = sqlite3.connect(':memory:')
    ddl_columns = ', '.join(f'{quote(name)} {kind}' for name,kind in fields)
    scoped.execute(f'CREATE TABLE {quote(table)} ({ddl_columns})')
    placeholders = ','.join('?' for _ in fields)
    scoped.executemany(f'INSERT INTO {quote(table)} VALUES ({placeholders})', cells)
    scoped.execute('PRAGMA query_only=ON')
    native = [(name, SQLITE_TYPES[kind][0]) for name,kind in fields]
    chunks = (cells[start:start+200] for start in range(0,len(cells),200))
    key = 'shop-sql-'+table
    mysql, preview = write_fixture(folder, key, [(table,native,chunks)])
    prompt = ', '.join(f'{name} {SQLITE_TYPES[kind][1]}' for name,kind in fields)
    return scoped, mysql, f'CREATE TABLE {table} ({prompt});', preview, key, len(fields), len(cells)


RELATIVE_DATE = re.compile(
    r'\b(?:today|yesterday|tomorrow|(?:last|this|next) (?:day|week|month|quarter|year)|'
    r'(?:last|past|previous) \d+ (?:days?|weeks?|months?|years?)|year.to.date)\b', re.I)


def shop_question(question):
    """Keep the publisher's fixed calendar convention in the model prompt."""
    if RELATIVE_DATE.search(question):
        return question+' Use 2026-10-01 as today.'
    return question


def shop(raw, bundle):
    """Keep easy training questions whose result survives one-table scoping."""
    counts = Counter()
    retained = []
    tables = {}
    with sqlite3.connect(f"file:{raw/'shop.db'}?mode=ro", uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        available = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        with (raw/'shop-train.jsonl').open() as stream:
            for index,line in enumerate(stream):
                row = json.loads(line)
                counts['training_total'] += 1
                if row['level'] != 'easy':
                    continue
                counts['easy_train'] += 1
                try:
                    tree, table = simple_query(row['sql'], 'sqlite')
                    if table not in available:
                        raise ValueError('missing_table')
                    counts['easy_single_table'] += 1
                    if not tree.find(exp.Where) and not tree.find(exp.AggFunc) and not tree.find(exp.Order):
                        raise ValueError('projection_only')
                    converted = tree.sql(dialect='mysql', unsupported_level=sqlglot.ErrorLevel.RAISE)
                    guard(converted)
                    if table not in tables:
                        tables[table] = single_table(db, table, bundle/'fixtures')
                    scoped, ddl, prompt, preview, key, width, population = tables[table]
                    cursor = db.execute(row['sql'])
                    cols = len(cursor.description)
                    original = cursor.fetchmany(20001)
                    scoped_answer = scoped.execute(row['sql']).fetchmany(20001)
                    if len(original)>20000 or Counter(original)!=Counter(scoped_answer):
                        raise ValueError('scope_does_not_preserve_result')
                    if tree.args.get('order') and original != scoped_answer:
                        raise ValueError('scope_does_not_preserve_order')
                    sid = f'shop-sql:train:{index}'
                    retained.append(dict(example_id=sid, source_id=sid, source=NAMES[1],
                        fixture=key, question=shop_question(row['question']), question_original=row['question'],
                        mysql_schema=ddl, prompt_schema=prompt,
                        reference_sql=converted, upstream_sql=row['sql'], upstream_rows=original,
                        upstream_columns=cols, upstream_ordered=bool(tree.args.get('order')),
                        preview=preview, fixture_rows=population, tables=1, columns=width, domain='shop',
                        operation_flags=operation_flags(converted)))
                except (ValueError, sqlite3.Error, sqlglot.errors.SqlglotError) as error:
                    counts['excluded_'+str(error).splitlines()[0][:80]] += 1
    for scoped, *_ in tables.values():
        scoped.close()
    counts['eligible'] = len(retained)
    return retained, dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('shortlist', type=Path)
    args = parser.parse_args()
    bundle = args.raw/'bundle'
    (bundle/'fixtures').mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, ingest in [(NAMES[1], lambda:shop(args.raw,bundle)),
                         (NAMES[0], lambda:gretel(args.raw,args.shortlist,bundle))]:
        rows, stats[name] = ingest()
        save(bundle/(name+'.jsonl'), rows)
        print(json.dumps({name:stats[name]}), flush=True)
    (bundle/'ingestion.json').write_text(json.dumps(stats,indent=2))


if __name__ == '__main__':
    main()
