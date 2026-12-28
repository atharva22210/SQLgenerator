"""Bind FINCH candidates to publisher partitions and lossless SQLite fixtures."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3

import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp

from RL.data_preparation.final_export import load_student_configuration, prompt_record, save_jsonl
from RL.external_source_profile.business_pilot.sources import RELATIVE_DATE
from RL.external_source_profile.final_business.export import templates
from RL.external_source_profile.final_business.prepare import label
from RL.external_source_profile.sources import TEXT, ordered_examples, quote, stable
from RL.gretel_rl_final.selection import normalize
from RL.verifier.policy import guard

REVISION = 'bb92e53ba0fdd0c5a2804667bad47f9d0c1b65ad'
LICENSES = {'book_sql': 'CC-BY-NC-SA-4.0', 'bird': 'CC-BY-SA-4.0', 'spider': 'CC-BY-SA-4.0'}
VALIDATION_DBS = {'customer_deliveries', 'coffee_shop', 'customers_and_orders',
                  'small_bank_1', 'shop_membership', 'retail_world'}
MASTER_COLUMNS = frozenset('business_id transaction_id transaction_date transaction_type amount account '
                           'ar_paid ap_paid due_date open_balance customers vendor product_service '
                           'quantity rate credit debit payment_method'.split())
VOLATILE = re.compile(r"\b(?:current_date|current_timestamp|now\s*\(|random\s*\()\b|'now'", re.I)
MAX_FIXTURE_ROWS = 850_000


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def snake(name):
    name = re.sub(r'(?<=[A-Z])(?=[A-Z][a-z])|(?<=[a-z0-9])(?=[A-Z])', '_', name)
    result = re.sub(r'[^a-zA-Z0-9]+', '_', name).strip('_').lower()
    if not result or not result[0].isalpha():
        raise ValueError('unsupported_identifier')
    return result


def mysql_type(declared):
    """Use SQLite affinity while keeping dates textual, as returned by SQLite."""
    word = declared.upper()
    if 'INT' in word:
        return 'BIGINT', 'INT'
    if any(kind in word for kind in ('CHAR', 'CLOB', 'TEXT', 'DATE', 'TIME')):
        return TEXT, 'TEXT'
    if any(kind in word for kind in ('REAL', 'FLOA', 'DOUB', 'NUM', 'DEC')):
        return 'DOUBLE', 'DOUBLE'
    if 'BOOL' in word:
        return 'TINYINT', 'TINYINT'
    raise ValueError('unsupported_column_type')


def table_metadata(db):
    result = {}
    for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        fields = db.execute(f'PRAGMA table_info({quote(name)})').fetchall()
        result[name.casefold()] = (name, [(row[1], row[2]) for row in fields])
    return result


def sqlite_table_count(db, name):
    return db.execute(f'SELECT COUNT(*) FROM {quote(name)}').fetchone()[0]


def convert(row, tables):
    """Keep literal values and only rename source table/column identifiers."""
    trees = sqlglot.parse(row['SQL'], read='sqlite')
    if len(trees) != 1 or not isinstance(trees[0], exp.Select):
        raise ValueError('not_one_readonly_select')
    [tree] = trees
    if any(tree.find(kind) for kind in (exp.CTE, exp.Window, exp.SetOperation)):
        raise ValueError('complex_sql')
    subqueries = list(tree.find_all(exp.Subquery))
    if len(subqueries) > 1 or (subqueries and not isinstance(subqueries[0].parent, exp.From)):
        raise ValueError('nontrivial_subquery')
    base = list(tree.find_all(exp.Table))
    names = {table.name.casefold() for table in base}
    if not 1 <= len(base) <= 2 or not names.issubset(tables) or any(table.db or table.catalog for table in base):
        raise ValueError('unsupported_base_tables')
    if any(not join.args.get('on') and not join.args.get('using') for join in tree.find_all(exp.Join)):
        raise ValueError('join_without_condition')
    fields = {col.casefold(): snake(col) for name in names for col, _ in tables[name][1]}
    strict_scope = {}
    for name in names:
        full = tables[name][1]
        strict_scope[name] = [(col, kind) for col, kind in full
                              if name != 'master_txn_table' or snake(col) in MASTER_COLUMNS]
    if 'master_txn_table' in names and any(not isinstance(star.parent, exp.Count) for star in tree.find_all(exp.Star)):
        raise ValueError('wide_star_projection')
    allowed = {snake(col) for names_fields in strict_scope.values() for col, _ in names_fields}
    aliases = {node.alias.casefold() for node in tree.find_all(exp.Alias)}
    explicit_table_aliases = {node.alias.casefold() for node in tree.find_all(exp.TableAlias) if node.alias}
    explicit_table_aliases.update(node.name.casefold() for node in tree.find_all(exp.TableAlias) if node.name)
    for node in tree.find_all(exp.Column):
        field = node.name.casefold()
        if node.is_star:
            continue
        if field in fields:
            if fields[field] not in allowed:
                raise ValueError('outside_compact_projection')
            node.set('this', exp.to_identifier(fields[field], quoted=True))
        elif field in aliases:
            node.set('this', exp.to_identifier(node.name, quoted=True))
        elif not node.table and node.this.args.get('quoted'):
            # SQLite accepts unresolved double-quoted text as a string literal.
            # The independent source execution still decides if the query is valid.
            node.replace(exp.Literal.string(node.name))
            continue
        else:
            raise ValueError('unresolved_column')
        if node.table and node.table.casefold() not in explicit_table_aliases and node.table.casefold() in names:
            node.set('table', exp.to_identifier(snake(tables[node.table.casefold()][0]), quoted=True))
    for table in base:
        table.set('this', exp.to_identifier(snake(table.name), quoted=True))
    if tree.find(exp.Collate):
        raise ValueError('sqlite_collation_requires_review')
    for node in subqueries:
        if not node.alias:
            node.set('alias', exp.TableAlias(this=exp.to_identifier('source_rows')))
    mysql = tree.sql(dialect='mysql', unsupported_level=sqlglot.ErrorLevel.RAISE)
    guard(mysql)
    return tree, mysql, strict_scope


def schema_info(db, scope, names, counts):
    definitions = []
    prompt = []
    width = 0
    for name in sorted(scope):
        original, _ = names[name]
        if name not in counts:
            counts[name] = sqlite_table_count(db, original)
        if not 0 < counts[name] <= MAX_FIXTURE_ROWS:
            raise ValueError('empty_or_oversized_table')
        fields = scope[name]
        width += len(fields)
        if len({snake(col) for col, _ in fields}) != len(fields):
            raise ValueError('normalized_column_collision')
        native_fields = [(snake(col), *mysql_type(kind)) for col, kind in fields]
        # The full ledger is loaded once. Indexes support fixture-strength
        # counterfactuals and generated predicates at the ordinary timeout.
        indexes = []
        if name == 'master_txn_table':
            indexed = {'customers', 'transaction_date', 'transaction_id', 'vendor', 'product_service'}
            for col, typ, _ in native_fields:
                if col in indexed:
                    prefix = '(90)' if typ == TEXT else ''
                    indexes.append(f'INDEX ({quote(col)}{prefix})')
        elif name == 'customers' and any(col == 'customer_name' for col, _, _ in native_fields):
            indexes.append('INDEX (`customer_name`(90))')
        schema = [f'{quote(col)} {typ}' for col, typ, _ in native_fields] + indexes
        plain = [f'{quote(col)} {typ}' for col, _, typ in native_fields]
        definitions.append(f'CREATE TABLE {quote(snake(original))} ({", ".join(schema)});')
        prompt.append(f'CREATE TABLE {quote(snake(original))} ({", ".join(plain)});')
    if width > 20:
        raise ValueError('too_many_schema_columns')
    return '\n'.join(definitions), '\n'.join(prompt), width


def fixture(db, scope, names, out, key):
    """Export every original row in the retained columns, including duplicates."""
    target = out/'fixtures'/key
    target.mkdir(parents=True, exist_ok=True)
    marker = target/'.preview.json'
    if marker.is_file():
        return json.loads(marker.read_text())
    preview = {}
    for name in sorted(scope):
        original, _ = names[name]
        cols = [col for col, _ in scope[name]]
        identity = snake(original)
        select = f'SELECT {", ".join(map(quote, cols))} FROM {quote(original)}'
        cursor = db.execute(select)
        path = target/(identity+'.csv')
        head = cursor.fetchmany(6)
        if path.is_file():
            # JSON cell text escapes embedded line breaks, so one physical
            # line per row proves the previous export reached the final row.
            with path.open('rb') as existing:
                complete = sum(1 for _ in existing) == sqlite_table_count(db, original) + 1
            if complete:
                preview[identity] = dict(columns=list(map(snake, cols)), first_rows=head)
                continue
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(map(snake, cols))
            writer.writerows(tuple(json.dumps(cell, ensure_ascii=False, allow_nan=False) for cell in cells)
                             for cells in head)
            for batch in iter(lambda: cursor.fetchmany(4096), []):
                writer.writerows(tuple(json.dumps(cell, ensure_ascii=False, allow_nan=False) for cell in cells)
                                 for cells in batch)
        preview[identity] = dict(columns=list(map(snake, cols)), first_rows=head)
    marker.write_text(json.dumps(preview, ensure_ascii=False))
    return preview


def provenance(raw):
    """Verify FINCH split labels against a separate source where one is available."""
    upstream = raw/'upstream'
    spider = pq.read_table(upstream/'spider-train.parquet', columns=['db_id', 'question']).to_pylist()
    spider_dev = pq.read_table(upstream/'spider-dev.parquet', columns=['db_id', 'question']).to_pylist()
    bird = json.loads((upstream/'bird-train.json').read_text())
    book = list(csv.DictReader((upstream/'booksql-ragas.csv').open()))
    return ({(r['db_id'], normalize(r['question'])) for r in spider},
            {(r['db_id'], normalize(r['question'])) for r in spider_dev},
            {(r['db_id'], normalize(r['question'])) for r in bird},
            {normalize(r['Query']): r['split'].casefold() for r in book})


def stage(raw, out, tokenizer_path, max_train=1300):
    """Pick compact source-train candidates before any model reward is observed."""
    raw_rows = json.loads((raw/'finch_dataset.json').read_text())
    records = []
    stats = Counter()
    upstream_spider, spider_dev, upstream_bird, book_samples = provenance(raw)
    out.mkdir(parents=True, exist_ok=True)
    # The benchmark paper specifies that BookSQL input comprises upstream
    # training and validation. Cross-check all independently released sample IDs.
    book_labels = defaultdict(set)
    for row in raw_rows:
        if row['db_name'] == 'book_sql':
            book_labels[normalize(row['question'])].add(row['partition'])
    verified_books = {key for key, split in book_samples.items() if book_labels[key] == {split}}
    if len(verified_books) != len(book_samples):
        raise ValueError('Independent BookSQL split cross-check has discrepancies')
    tokenizer, _ = load_student_configuration(tokenizer_path)
    sqlite_paths = {p.stem: p for p in (raw/'fixtures').glob('*.sqlite')}
    sqlite_paths['book_sql'] = sqlite_paths['accounting']
    complete_assets = {r['path'].rsplit('/', 1)[-1].removesuffix('.sqlite'): r
                       for r in json.loads((raw/'tree.json').read_text())
                       if r['type'] == 'file' and r['path'].endswith('.sqlite')}
    complete_assets['book_sql'] = complete_assets['accounting']
    with ExitStack() as stack:
        sources = {}
        for row in raw_rows:
            source, dbid, question = row['db_name'], row['db_id'], row['question']
            if row['partition'] != 'train' or source not in LICENSES or row['difficulty'] not in ('easy', 'medium'):
                continue
            stats['train_easy_medium_'+source] += 1
            key = (dbid, normalize(question))
            if source == 'spider' and (key not in upstream_spider or key in spider_dev):
                stats['upstream_membership_unconfirmed_'+source] += 1
                continue
            if source == 'bird' and key not in upstream_bird:
                stats['upstream_membership_unconfirmed_'+source] += 1
                continue
            if source == 'book_sql' and book_labels[key[1]] != {'train'}:
                stats['booksql_partition_crossed'] += 1
                continue
            if dbid not in sqlite_paths or sqlite_paths[dbid].stat().st_size != complete_assets[dbid]['size']:
                stats['sqlite_missing_or_partial_'+source] += 1
                continue
            if RELATIVE_DATE.search(question) or VOLATILE.search(row['SQL']):
                stats['relative_date'] += 1
                continue
            if dbid not in sources:
                sqlite_path = sqlite_paths[dbid]
                db = stack.enter_context(closing(sqlite3.connect(f'{sqlite_path.as_uri()}?mode=ro', uri=True)))
                db.execute('PRAGMA query_only=ON')
                db.enable_load_extension(False)
                sources[dbid] = db, table_metadata(db), {}
            db, metadata, counts = sources[dbid]
            try:
                tree, mysql, scope = convert(row, metadata)
                ddl, compact, width = schema_info(db, scope, metadata, counts)
                sid = f"finch:{row['question_id']}"
                db_key = f'{source}:{dbid}'
                fixture_key = 'finch-'+snake(source)+'-'+snake(dbid)+'-' + stable(ddl)[:12]
                split = 'validation' if dbid in VALIDATION_DBS else 'train'
                record = label(dict(example_id=sid, source_id=sid, source='finch', original_source=source,
                    original_partition=row['partition'], source_license=LICENSES[source],
                    source_revision=REVISION, original_database_id=db_key, database_id=db_key,
                    question=question, mysql_schema=ddl, prompt_schema=compact, reference_sql=mysql,
                    upstream_sql=row['SQL'], upstream_ordered=bool(tree.args.get('order')),
                    fixture=fixture_key, fixture_rows=sum(counts[name] for name in scope),
                    schema_fingerprint=stable(ddl), columns=width, tables=len(scope), difficulty=row['difficulty'],
                    verifier_split=split, split=split, source_index=row['question_id'],
                    independent_booksql_corroboration=key[1] in verified_books))
                prompt = prompt_record(dict(record, mysql_schema=compact), tokenizer)
                if prompt['prompt_tokens'] > 200:
                    raise ValueError('prompt_too_long')
                record.update(prompt_tokens=prompt['prompt_tokens'], schema_tokens=prompt['schema_tokens'])
                template = templates(record)
                records.append((record, dbid, scope, template))
            except (ValueError, sqlite3.Error, sqlglot.errors.SqlglotError, AttributeError, RecursionError) as error:
                stats['static_rejected_'+str(error).splitlines()[0][:90]] += 1

        queues = defaultdict(list)
        for item in records:
            row = item[0]
            queues[row['verifier_split'], row['original_source']].append(item)
        selected = []
        previews = {}
        seen_questions = set()
        multiplicity = Counter()
        for split, limit in (('train', max_train), ('validation', 80)):
            inputs = {key: {item[0]['source_id']: item for item in rows} for key, rows in queues.items() if key[0] == split}
            iterators = {}
            for key, keyed in inputs.items():
                order = ordered_examples((i[0] for i in keyed.values()),
                    lambda r: (r['curriculum'], r['tables'], r['difficulty']))
                iterators[key[1]] = map(keyed.__getitem__, (r['source_id'] for r in order))
            count = 0
            while iterators and count < limit:
                for source in ('book_sql', 'book_sql', 'book_sql', 'spider', 'bird'):
                    if source not in iterators or count >= limit:
                        continue
                    item = next(iterators[source], None)
                    if item is None:
                        del iterators[source]
                        continue
                    row, dbid, scope, (question_template, sql_template) = item
                    normalized = normalize(row['question'])
                    key = (row['original_database_id'], sql_template)
                    if normalized in seen_questions or multiplicity[key] >= 7:
                        stats['template_cap_or_duplicate'] += 1
                        continue
                    db, metadata, _ = sources[dbid]
                    try:
                        cursor = db.execute(row['upstream_sql'])
                        columns = len(cursor.description)
                        result = cursor.fetchmany(513)
                        if not result or len(result) > 512 or not any(cell is not None for values in result for cell in values):
                            raise ValueError('empty_or_large_reference_result')
                        if row['fixture'] not in previews:
                            previews[row['fixture']] = fixture(db, scope, metadata, out, row['fixture'])
                        json.dumps(result, allow_nan=False)
                    except (ValueError, TypeError, sqlite3.Error) as error:
                        stats['upstream_rejected_'+str(error).splitlines()[0][:95]] += 1
                        continue
                    multiplicity[key] += 1
                    seen_questions.add(normalized)
                    count += 1
                    selected.append(dict(row, preview=previews[row['fixture']], upstream_rows=result,
                                         upstream_columns=columns, sql_template=sql_template,
                                         question_template=question_template))
                    stats['staged_'+split+'_'+source] += 1
                    if count % 100 == 0:
                        print(split, count, dict(stats.most_common(8)), flush=True)
    save_jsonl(out/'candidates.jsonl', selected)
    heldout = [r for r in raw_rows if r['partition'] != 'train']
    save_jsonl(out/'official-heldout.jsonl', heldout)
    report = dict(release_sha=REVISION, finch_index_sha256=sha(raw/'finch_dataset.json'),
                  source_partitions={f'{a}/{b}': n for (a, b), n in Counter(
                    (r['db_name'], r['partition']) for r in raw_rows).items()},
                  upstream_booksql_sample_corroborated=len(verified_books), source_licenses=LICENSES,
                  selection_counts=dict(stats), candidate_count=len(selected),
                  sqlite_fixtures={dbid: dict(source_sha256=sha(sqlite_paths[dbid]), release_file=complete_assets[dbid]['path'])
                                   for dbid in sorted({r['original_database_id'].split(':',1)[1] for r in selected})})
    (out/'ingestion.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'selection_counts'}), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('raw', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('tokenizer', type=Path)
    cli.add_argument('--max-train', type=int, default=1300)
    args = cli.parse_args()
    stage(args.raw, args.out, args.tokenizer, args.max_train)
