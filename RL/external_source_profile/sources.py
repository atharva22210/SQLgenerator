"""Convert small public samples to typed MySQL DDL and populated fixture files."""

import argparse
from collections import defaultdict, deque
from datetime import date, datetime
from decimal import Decimal
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp

TEXT = 'LONGTEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin'
AGGREGATES = ('', 'MAX', 'MIN', 'COUNT', 'SUM', 'AVG')
OPERATORS = ('=', '>', '<')


def quote(identifier):
    return '`' + identifier.replace('`', '``') + '`'


def literal(value):
    """Serialize source cells while retaining NULL, empty strings and precision."""
    if value is None:
        return 'NULL'
    if isinstance(value, bool):
        return 'TRUE' if value else 'FALSE'
    if isinstance(value, (int, float, Decimal)):
        if not math.isfinite(value):
            raise ValueError('Non-finite source value')
        return str(value)
    if isinstance(value, (date, datetime)):
        value = value.isoformat(sep=' ') if isinstance(value, datetime) else value.isoformat()
    if isinstance(value, str):
        return "'" + value.replace('\\', '\\\\').replace("'", "''").replace('\x00', '\\0') + "'"
    raise ValueError(f'Unsupported source cell type {type(value).__name__}')


def write_fixture(folder, key, tables):
    """Save one fixture per database. Each entry has a table, typed columns and rows.

    Batches keep SQL packets small. JEV can inspect the preview while native
    execution loads every supplied row, including repeated or empty values.
    """
    ddl = []
    preview = {}
    path = folder / (key + '.jsonl.gz')
    with gzip.open(path, 'wt', encoding='utf-8') as stream:
        for name, columns, chunks in tables:
            defs = ', '.join(f'{quote(c)} {kind}' for c, kind in columns)
            ddl.append(f'CREATE TABLE {quote(name)} ({defs});')
            prefix = 'INSERT INTO ' + quote(name) + ' VALUES '
            first_rows = []
            count = 0
            for rows in chunks:
                if not rows:
                    continue
                first_rows.extend(rows[:max(0, 6-len(first_rows))])
                count += len(rows)
                values = ','.join('(' + ','.join(map(literal, row)) + ')' for row in rows)
                stream.write(json.dumps(prefix + values, ensure_ascii=False) + '\n')
            preview[name] = dict(columns=[c for c, _ in columns], total_rows=count, first_rows=first_rows)
    return '\n'.join(ddl), preview


def stable(value):
    return hashlib.sha256(value.encode()).hexdigest()


def ordered_examples(rows, keys):
    """Round-robin deterministic strata, spreading the small sample across operations."""
    groups = defaultdict(list)
    for row in rows:
        groups[keys(row)].append(row)
    queues = [deque(sorted(items, key=lambda row: stable(row['source_id'])))
              for _, items in sorted(groups.items())]
    while queues:
        remaining = []
        for queue in queues:
            yield queue.popleft()
            if queue:
                remaining.append(queue)
        queues = remaining


def wiki_number(value):
    if isinstance(value, (int, float)):
        return value
    try:
        return float(value.replace(',', ''))
    except ValueError:
        return float(re.search(r'[-+]?\d*\.\d+|\d+', value).group())


def wiki_candidates(raw, destination, count):
    """Use the supplied SQLite values, including WikiSQL's lowercased cells.

    Human headers replace symbolic SQLite column names only after identifiers
    can be made unambiguous. The SQLite gold result is computed independently.
    """
    base = raw / 'data'
    questions = []
    with (base/'train.jsonl').open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            questions.append(dict(row, source_id=f"wikisql:train:{index}", idx=index))
    selected = []
    table_ids = set()
    for row in ordered_examples(questions, lambda row: (row['sql']['agg'], bool(row['sql']['conds']))):
        if row['table_id'] not in table_ids:
            selected.append(row)
            table_ids.add(row['table_id'])
        if len(selected) == count + 30:
            break
    with (base/'train.tables.jsonl').open() as stream:
        table_meta = {}
        for line in stream:
            row = json.loads(line)
            if row['id'] in table_ids:
                table_meta[row['id']] = row

    with sqlite3.connect(f"file:{base/'train.db'}?mode=ro", uri=True) as database:
        for row in selected:
            table_id = row['table_id']
            table = table_meta[table_id]
            names = []
            seen = set()
            for index, header in enumerate(table['header']):
                name = str(header).strip()
                if not name or len(name) > 64 or name.casefold() in seen or '\x00' in name:
                    name = f'wiki_column_{index}'
                    while name.casefold() in seen:
                        name += '_'
                names.append(name)
                seen.add(name.casefold())
            key = 'wiki-' + table_id
            physical = '"table_' + table_id.replace('-', '_') + '"'
            columns = list(zip(names, ['DOUBLE' if t == 'real' else TEXT for t in table['types']], strict=True))
            cells = database.execute('SELECT * FROM '+physical).fetchall()
            if any(v is not None and not isinstance(v, (int, float))
                   for record in cells for i, v in enumerate(record) if table['types'][i] == 'real'):
                continue
            schema, preview = write_fixture(destination, key, [('records', columns, [cells])])
            query = row['sql']
            agg = AGGREGATES[query['agg']]
            filters = query['conds']

            def make_sql(columns, table, native=False):
                select = columns[query['sel']]
                if agg:
                    select = f'{agg}({select})'
                conditions = []
                bindings = []
                for index, operation, value in filters:
                    if isinstance(value, str):
                        value = value.lower()
                    if table_meta[table_id]['types'][index] == 'real':
                        value = wiki_number(value)
                    conditions.append(f'{columns[index]} {OPERATORS[operation]} ' + ('?' if native else literal(value)))
                    bindings.append(value)
                where = ' WHERE ' + ' AND '.join(conditions) if conditions else ''
                return f'SELECT {select} FROM {table}{where}', bindings

            sqlite_sql, args = make_sql([f'col{i}' for i in range(len(names))], physical, native=True)
            try:
                reference = database.execute(sqlite_sql, args).fetchall()
                mysql_sql, _ = make_sql([quote(name) for name in names], '`records`')
            except (ValueError, AttributeError, IndexError, sqlite3.Error):
                continue
            yield dict(source='wikisql', source_id=row['source_id'], question=row['question'],
                       reference_sql=mysql_sql, mysql_schema=schema, fixture=key, preview=preview,
                       upstream_rows=reference, original_split='train', table_id=table_id)


def mysql_type(data_type):
    """Map supported Arrow types without silently converting numbers to text."""
    t = pa.types
    if t.is_string(data_type) or t.is_large_string(data_type):
        return TEXT
    if t.is_integer(data_type):
        kind = {8:'TINYINT', 16:'SMALLINT', 32:'INT', 64:'BIGINT'}[data_type.bit_width]
        return kind + (' UNSIGNED' if t.is_unsigned_integer(data_type) else '')
    if t.is_decimal(data_type) and data_type.precision <= 65 and 0 <= data_type.scale <= 30:
        return f'DECIMAL({data_type.precision},{data_type.scale})'
    if t.is_floating(data_type):
        return 'FLOAT' if data_type.bit_width <= 32 else 'DOUBLE'
    if t.is_boolean(data_type):
        return 'BOOLEAN'
    if t.is_date(data_type):
        return 'DATE'
    if t.is_timestamp(data_type) and data_type.tz is None and data_type.unit != 'ns':
        return 'DATETIME(6)'
    raise ValueError(f'Unsupported Parquet column type {data_type}')


def translated(sql):
    """Translate the published DuckDB reference. Native result parity is a later gate."""
    [tree] = sqlglot.parse(sql, read='duckdb')
    for node in tree.find_all(exp.Cast):
        if node.to.this == exp.DataType.Type.TIMESTAMP:
            node.set('to', exp.DataType.build('DATETIME', dialect='mysql'))
    # DuckDB permits FROM (SELECT ...); MySQL requires a relation name.
    # Only anonymous derived tables receive aliases, leaving scalar subqueries alone.
    existing = {node.name.casefold() for node in tree.find_all(exp.Identifier)}
    index = 0
    for node in tree.find_all(exp.Subquery):
        if node.alias or not isinstance(node.parent, (exp.From, exp.Join)):
            continue
        name = f'derived_{index}'
        while name in existing:
            index += 1
            name = f'derived_{index}'
        node.set('alias', exp.TableAlias(this=exp.to_identifier(name)))
        existing.add(name)
        index += 1
    return tree.sql(dialect='mysql', unsupported_level=sqlglot.ErrorLevel.RAISE)


def verified_candidates(raw, destination):
    """Select records only from downloaded databases with every matching table."""
    fixtures = {}
    for folder in sorted(raw.glob('databases/*/tables')):
        tables = []
        for file in sorted(folder.glob('*.parquet')):
            parquet = pq.ParquetFile(file)
            schema = [(field.name, mysql_type(field.type)) for field in parquet.schema_arrow]
            batches = parquet.iter_batches(batch_size=200)
            tables.append((file.stem, schema, (list(zip(*batch.to_pydict().values())) for batch in batches)))
        if tables:
            key = 'verified-' + folder.parent.name
            fixtures[str(folder.relative_to(raw))] = (key, *write_fixture(destination, key, tables))

    seen = set()
    for path in sorted(raw.glob('verified-*.jsonl')):
        lines = path.read_bytes().split(b'\n')
        for line in lines[1:-1]:  # Byte-range requests may cut both end records.
            row = json.loads(line)
            if row['db_path'] not in fixtures:
                continue
            source_id = 'verified:' + row['instance'] + ':' + row['id']
            if source_id in seen:
                continue
            seen.add(source_id)
            key, schema, preview = fixtures[row['db_path']]
            try:
                sql = translated(row['gold_sql'])
            except (sqlglot.errors.SqlglotError, ValueError):
                continue
            yield dict(source='verified_sql_rewards', source_id=source_id, question=row['question'],
                       question_original=row['question_original'], reference_sql=sql, mysql_schema=schema,
                       fixture=key, preview=preview, family=row['family'], upstream_sql=row['gold_sql'],
                       upstream_answer=row['expected_answer'], answer_type=row['answer_type'],
                       round_decimals=row.get('round_decimals'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folder = args.output/'fixtures'
    folder.mkdir(exist_ok=True)
    wiki = list(wiki_candidates(args.raw, folder, 240))
    verified = list(verified_candidates(args.raw, folder))
    for label, rows in [('wikisql', wiki), ('verified_sql_rewards', verified)]:
        with (args.output/(label+'.jsonl')).open('w') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, default=str)+'\n')
        print(label, len(rows), 'candidates', len({r['fixture'] for r in rows}), 'populated fixtures')


if __name__ == '__main__':
    main()
