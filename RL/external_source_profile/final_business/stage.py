"""Stage source candidates and preserve official Shop splits for the final dataset."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import sqlite3

import sqlglot
from sqlglot import exp

from RL.data_preparation.final_export import load_student_configuration, prompt_record
from RL.external_source_profile.business_pilot.sources import (
    NAMES, compact_query, gretel, shop_question, single_table, save, typed_fixture,
)
from RL.external_source_profile.business_pilot.selection import order
from RL.verifier.policy import guard


def scoped_shop(db, source_tables, names, fixture_dir):
    """Retain original single-table bytes and scope joins to their complete source tables."""
    layers = [source_tables[name] for name in sorted(names)]
    if len(layers) == 1:
        return layers[0]
    target = 'shop-sql-'+'-'.join(sorted(names))
    scoped = sqlite3.connect(':memory:')
    ddl = []
    prompt = []
    data = []
    preview = {}
    width = population = 0
    for original, physical, compact, sample, key, columns, rows in layers:
        scoped.executescript('\n'.join(original.iterdump()))
        ddl.append(physical)
        prompt.append(compact)
        preview.update(sample)
        width += columns
        population += rows
        with gzip.open(fixture_dir/(key+'.jsonl.gz'), 'rt') as stream:
            data.extend(json.loads(line) for line in stream)
    scoped.execute('PRAGMA query_only=ON')
    typed_fixture(fixture_dir,target,data)
    return scoped, '\n'.join(ddl), '\n'.join(prompt), preview, target, width, population


def shop_rows(raw, output):
    """Prepare Shop training questions with SQLite scope-equivalence evidence."""
    retained = []
    stats = Counter()
    fixtures = output/'fixtures'
    with sqlite3.connect(f"file:{raw/'shop.db'}?mode=ro", uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        tables = {table:single_table(db, table, fixtures) for table, in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        scopes = {frozenset([key]):value for key,value in tables.items()}
        for index,line in enumerate((raw/'shop-train.jsonl').open()):
            row = json.loads(line)
            stats['official_training_rows'] += 1
            try:
                tree, names = compact_query(row['sql'],'sqlite')
                if not names.issubset(tables):
                    raise ValueError('unknown_table')
                mysql = tree.sql(dialect='mysql',unsupported_level=sqlglot.ErrorLevel.RAISE)
                guard(mysql)
                key = frozenset(names)
                if key not in scopes:
                    scopes[key] = scoped_shop(db, tables, names, fixtures)
                scoped, ddl, compact, preview, fixture, width, population = scopes[key]
                if width > 20:
                    raise ValueError('wide_schema')
                cursor = db.execute(row['sql'])
                count = len(cursor.description)
                original = cursor.fetchmany(20001)
                isolated = scoped.execute(row['sql']).fetchmany(20001)
                if len(original)>20000 or Counter(original)!=Counter(isolated):
                    raise ValueError('scope_reference_mismatch')
                if tree.args.get('order') and original!=isolated:
                    raise ValueError('scope_order_mismatch')
                sid = f'shop-sql:train:{index}'
                retained.append(dict(example_id=sid, source_id=sid, source=NAMES[1], fixture=fixture,
                    question=shop_question(row['question']), question_original=row['question'],
                    mysql_schema=ddl, prompt_schema=compact, reference_sql=mysql, upstream_sql=row['sql'],
                    upstream_rows=original, upstream_columns=count, upstream_ordered=bool(tree.args.get('order')),
                    preview=preview, fixture_rows=population, tables=len(names), columns=width,
                    domain='shop', difficulty=row['level']))
            except (ValueError, sqlite3.Error, sqlglot.errors.SqlglotError) as error:
                stats['excluded_'+str(error).splitlines()[0][:100]] += 1
        for scoped,*_ in scopes.values():
            scoped.close()
    stats['eligible'] = len(retained)
    return retained, dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('shortlist', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    output = args.output
    fixtures = output/'fixtures'
    fixtures.mkdir(parents=True,exist_ok=True)
    official = output/'official'
    official.mkdir(exist_ok=True)
    for split in ('validation','test'):
        shutil.copyfile(output.parent.parent/f'shop-official-{split}.jsonl',official/f'shop-{split}.jsonl')
    tokenizer,_ = load_student_configuration(args.tokenizer)
    stats = {}
    for source, load in [(NAMES[1], lambda:shop_rows(args.raw,output)),
                         (NAMES[0], lambda:gretel(args.raw,args.shortlist,output,expanded=True))]:
        rows, stats[source] = load()
        compact = []
        for row in rows:
            rendered = prompt_record(dict(row,mysql_schema=row['prompt_schema']),tokenizer)
            # The zero prompt score ranks candidates. All four variants are
            # encoded after the accepted rows and exact checkpoint ceilings are known.
            if rendered['context_eligible'] and rendered['prompt_tokens'] <= 256:
                row.update(prompt_tokens=rendered['prompt_tokens'],schema_tokens=rendered['schema_tokens'])
                compact.append(row)
        compact.sort(key=order)
        stats[source]['staged'] = len(compact)
        save(output/(source+'.jsonl'),compact)
        print(source,stats[source],flush=True)
    (output/'ingestion.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__ == '__main__':
    main()
