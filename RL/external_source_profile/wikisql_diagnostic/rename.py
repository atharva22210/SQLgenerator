"""Rename the original WikiSQL fixtures while preserving their values and types."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import unicodedata

import sqlglot
from sqlglot import exp

COLUMN_NAMES = {
    '1st': 'first_place', '2nd': 'second_place', '3rd': 'third_place', '4th': 'fourth_place',
    'rank': 'ranking', 'match': 'match_name', 'key': 'key_value',
    'no.': 'number', '100s': 'centuries', '50s': 'half_centuries',
}
ORDINALS = {'1st':'first', '2nd':'second', '3rd':'third', '4th':'fourth'}


def column_names(headers):
    """Return a bijection in original column order, including colliding headers."""
    names = {}
    used = set()
    for header in headers:
        key = unicodedata.normalize('NFKC', header).casefold()
        name = COLUMN_NAMES.get(key)
        if name is None:
            # Read units and symbols as words before stripping punctuation.
            label = key.replace('%', ' percent ').replace('$', ' dollars ')
            label = label.replace('#', ' number ').replace('+', ' plus ')
            label = re.sub(r'\b(?:1st|2nd|3rd|4th)\b', lambda m:ORDINALS[m[0]], label)
            ascii_label = unicodedata.normalize('NFKD', label).encode('ascii', 'ignore').decode()
            name = '_'.join(re.findall(r'[a-z0-9]+', ascii_label)) or 'column_value'
            if name[0].isdigit():
                name = ('year_' if re.fullmatch(r'(?:19|20)\d{2}', name) else 'value_') + name
        base = name[:58].rstrip('_')
        name = base
        n = 2
        while name in used:
            name = f'{base}_{n}'
            n += 1
        names[header] = name
        used.add(name)
    if len(names) != len(headers):
        raise ValueError('Duplicate original fixture headers')
    return names


def rewrite_question(question, names, sql):
    """Replace explicit header spellings and keep ordinary wording and data literals.

    For example, "Top 10" can become "top_10". A year in natural language
    stays a year, and text used as a WHERE value stays byte-identical.
    """
    replacements = {header.casefold():name for header,name in names.items()
                    if header.casefold() != name and
                    re.search(r'[^\w]', header) and len(header) >= 3}
    if not replacements:
        return question
    literals = [value.this.casefold() for value in sql.find_all(exp.Literal) if value.is_string]
    labels = sorted(replacements, key=len, reverse=True)
    pattern = re.compile(r'(?<!\w)(?:'+ '|'.join(map(re.escape, labels)) +r')(?!\w)', re.I)

    def rename(match):
        header = match[0].casefold()
        if any(header in value for value in literals):
            return match[0]
        return replacements[header]

    return pattern.sub(rename, question)


def renamed_record(row, table):
    """Return compact prompt DDL and separate lossless execution DDL.

    Collation and LONGTEXT are kept in MySQL. The model sees a compact TEXT
    type for the same text-valued columns, with no physical collation clauses.
    """
    if not re.fullmatch(r'[a-z][a-z0-9_]*', table):
        raise ValueError(f'Invalid diagnostic table name {table}')
    ddl = sqlglot.parse_one(row['mysql_schema'], read='mysql')
    schema = ddl.this
    if schema.this.name != 'records' or any(not isinstance(c, exp.ColumnDef) for c in schema.expressions):
        raise ValueError('Expected the original single-table WikiSQL fixture')
    names = column_names([column.name for column in schema.expressions])
    schema.this.set('this', exp.to_identifier(table, quoted=True))
    prompt_columns = []
    for column in schema.expressions:
        new_name = names[column.name]
        column.set('this', exp.to_identifier(new_name, quoted=True))
        kind = column.kind.sql(dialect='mysql')
        prompt_columns.append(f"{new_name} {'TEXT' if kind == 'LONGTEXT' else kind}")
    sql = sqlglot.parse_one(row['reference_sql'], read='mysql')
    old_literals = Counter((literal.is_string, literal.this) for literal in sql.find_all(exp.Literal))
    question = rewrite_question(row['question'], names, sql)
    for relation in sql.find_all(exp.Table):
        if relation.name != 'records':
            raise ValueError('Unexpected reference table')
        relation.set('this', exp.to_identifier(table, quoted=True))
    for column in sql.find_all(exp.Column):
        column.set('this', exp.to_identifier(names[column.name], quoted=True))
        if column.table:
            if column.table != 'records':
                raise ValueError('Unexpected reference table qualifier')
            column.set('table', exp.to_identifier(table, quoted=True))
    reference_sql = sql.sql(dialect='mysql')
    round_trip = sqlglot.parse_one(reference_sql, read='mysql')
    if Counter((literal.is_string, literal.this) for literal in round_trip.find_all(exp.Literal)) != old_literals:
        raise ValueError('Reference rewrite changed a data literal')
    preview = dict(row['preview']['records'])
    preview['columns'] = list(names.values())
    return dict(row, original_question=row['question'], original_fixture=row['fixture'],
                fixture='snake-'+row['fixture'], question=question, reference_sql=reference_sql,
                mysql_schema=ddl.sql(dialect='mysql')+';',
                prompt_schema=f"CREATE TABLE {table} ({', '.join(prompt_columns)});",
                identifier_map=dict(table=table, columns=names), preview={table:preview})


def renamed_inserts(inserts, table):
    """Rename the target only. The positional VALUES payload remains byte-identical."""
    tick = chr(96)
    prefix = f'INSERT INTO {tick}records{tick} VALUES '
    target = f'INSERT INTO {tick}{table}{tick} VALUES '
    for text in inserts:
        if not text.startswith(prefix):
            raise ValueError('Unexpected WikiSQL INSERT format or explicit column list')
        yield target+text[len(prefix):]


def table_names():
    """Map exactly the 63 immutable fixture identities to topic-based names."""
    return dict(line.split('\t') for line in Path(__file__).with_name('table_names.tsv').read_text().splitlines())


def stage_fixtures(panel_path, bundle):
    """Copy only the accepted panel's positional INSERT fixtures under new names."""
    names = table_names()
    panel = json.loads(panel_path.read_text())
    if len(panel) != 63 or {row['table_id'] for row in panel} != set(names):
        raise ValueError('Expected the same 63 accepted WikiSQL fixtures')
    for row in panel:
        if not re.fullmatch(r'wiki-[0-9-]+', row['fixture']):
            raise ValueError('Unexpected WikiSQL fixture key')
        original = bundle/'fixtures'/(row['fixture']+'.jsonl.gz')
        target = original.with_name('snake-'+original.name)
        temporary = target.with_suffix('.tmp')
        with gzip.open(original, 'rt', encoding='utf-8') as source:
            with gzip.open(temporary, 'wt', encoding='utf-8') as destination:
                for insert in renamed_inserts((json.loads(line) for line in source), names[row['table_id']]):
                    destination.write(json.dumps(insert, ensure_ascii=False)+'\n')
        temporary.replace(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('bundle', type=Path)
    arguments = parser.parse_args()
    stage_fixtures(arguments.panel, arguments.bundle)
