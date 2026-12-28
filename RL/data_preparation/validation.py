"""MySQL static validation with scope-aware name resolution and explicit limits."""
import hashlib
import re
import unicodedata
from functools import lru_cache
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from data.ingest_mysql_benchmarks import statements


class Rejected(ValueError):
    """A source example failed a data check, independently of infrastructure."""


def normalized_question(text):
    """Normalize wording for duplicate detection, retaining digits and words."""
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()


def lower_identifiers(tree):
    """Use case-insensitive identifiers for checking. String literals stay intact."""
    return tree.copy().transform(lambda n: exp.to_identifier(n.name.casefold(), quoted=n.args.get('quoted', False))
                                 if isinstance(n, exp.Identifier) else n)


@lru_cache(maxsize=128)
def schema_definitions(text, database=None):
    """Separate supplied DDL and literal fixture inserts without running dump commands.

    Raw dumps remain unchanged on disk. Model schema contains CREATE TABLE only.
    SET, DROP, database-creation and other dump instructions are never executed.
    """
    definitions = []
    inserts = []
    for part in statements(text):
        node = sqlglot.parse_one(part, read='mysql', error_level='RAISE')
        if isinstance(node, exp.Command) and re.match(r'CREATE\s+TABLE\b', node.sql(), re.I):
            raise Rejected('unparsed_create_table')
        if isinstance(node, exp.Create) and node.kind == 'TABLE':
            if not isinstance(node.this, exp.Schema) or node.args.get('expression'):
                raise Rejected('unsupported_schema_definition')
            node.meta['source_sql'] = part
            definitions.append(node)
        elif isinstance(node, exp.Insert):
            if not isinstance(node.expression, exp.Values) or node.find(exp.Query):
                raise Rejected('nonliteral_fixture_insert')
            node.meta['source_sql'] = part
            inserts.append(node)
        elif node is not None and not isinstance(node, (exp.Set, exp.Drop)):
            # Ignoring UPDATE/DELETE, triggers or views would change the supplied
            # database state or omit schema objects. Quarantine instead of
            # silently validating a different task. Dump SET/DROP are not run.
            raise Rejected('unsupported_fixture_context_statement')
    if not definitions:
        raise Rejected('missing_create_table_schema')
    databases = {t.db.casefold() for d in definitions for t in d.find_all(exp.Table) if t.db}
    if len(databases) > 1 or (database and databases and databases != {str(database).casefold()}):
        raise Rejected('schema_table_outside_database')
    allowed_database = str(database).casefold() if database else next(iter(databases), '')
    schema = {}
    for node in definitions:
        table = node.this.this
        if not isinstance(table, exp.Table) or table.catalog or (table.db and table.db.casefold()!=allowed_database):
            raise Rejected('schema_table_outside_database')
        name = table.name.casefold()
        if name in schema:
            raise Rejected('duplicate_schema_table')
        columns = {}
        for column in node.this.expressions:
            if isinstance(column, exp.ColumnDef):
                if not isinstance(column.args.get('kind'), exp.DataType):
                    raise Rejected('missing_column_type')
                columns[column.name.casefold()] = column.args['kind'].sql(dialect='mysql')
        if not columns:
            raise Rejected('schema_has_no_columns')
        schema[name] = columns
    for node in inserts:
        target = node.this.this if isinstance(node.this, exp.Schema) else node.this
        if (not isinstance(target, exp.Table) or target.catalog
                or (target.db and target.db.casefold()!=allowed_database) or target.name.casefold() not in schema):
            raise Rejected('fixture_insert_outside_schema')
    return definitions, inserts, schema


def validate(row):
    """Return an enriched candidate, preserving original question and reference SQL.

    SQLGlot parsing is not proof of server compatibility or semantic correctness.
    Scope-aware qualification resolves CTEs, aliases, derived tables and correlated
    subqueries, rejecting unknown/ambiguous columns. Obvious foreign-dialect
    constructs are rejected even when SQLGlot accepts them permissively.
    """
    if not all(isinstance(row.get(k), str) and row[k].strip()
               for k in ('question', 'mysql_schema', 'reference_sql')):
        raise Rejected('missing_required_field')
    query = row['reference_sql']
    parts = statements(query)
    if len(parts) != 1:
        raise Rejected('expected_one_readonly_query')
    tree = sqlglot.parse_one(parts[0], read='mysql', error_level='RAISE')
    if not isinstance(tree, exp.Query) or any(tree.find(cls) for cls in
            (exp.DML, exp.DDL, exp.Command, exp.Into, exp.Lock, exp.Placeholder)):
        raise Rejected('not_readonly_sql')
    if tree.find(exp.Parameter):
        raise Rejected('session_dependent_query')
    if tree.find(exp.ILike) or tree.find(exp.Array) or re.search(r'::\s*\w|\bDISTINCT\s+ON\s*\(', query, re.I):
        raise Rejected('unsupported_dialect_syntax')
    for func in tree.find_all(exp.Func):
        name = func.name.upper() if isinstance(func, exp.Anonymous) else func.sql_name()
        if name in {'STRFTIME', 'JULIANDAY', 'GENERATE_SERIES', 'DATE_TRUNC',
                    'SLEEP', 'BENCHMARK', 'GET_LOCK', 'RELEASE_LOCK', 'LOAD_FILE'}:
            raise Rejected('unsupported_or_unsafe_function')
    definitions, inserts, schema = schema_definitions(row['mysql_schema'], row.get('database_id'))
    declared = {t.db.casefold() for d in definitions for t in d.find_all(exp.Table) if t.db}
    database = str(row.get('database_id') or next(iter(declared), '')).casefold()
    lowered = lower_identifiers(tree)
    # A source database qualifier is acceptable only when it names this database.
    for table in lowered.find_all(exp.Table):
        if table.catalog or (table.db and table.db.casefold() != database):
            raise Rejected('external_database_reference')
        table.set('db', None)
    for column in lowered.find_all(exp.Column):
        if column.catalog or (column.db and column.db.casefold()!=database):
            raise Rejected('external_database_reference')
        column.set('db', None)
    qualify(lowered, dialect='mysql', schema=schema, identify=False,
            validate_qualify_columns=True, allow_partial_qualification=False)
    canonical = lower_identifiers(tree).sql(dialect='mysql', comments=False)
    schema_key = repr(sorted((name, sorted(cols.items())) for name, cols in schema.items()))
    score = (len(list(tree.find_all(exp.Join))) + 2*len(list(tree.find_all(exp.Subquery)))
             + 2*len(list(tree.find_all(exp.CTE))) + 2*len(list(tree.find_all(exp.Window)))
             + int(bool(tree.find(exp.Group))) + int(bool(tree.find(exp.Having)))
             + len(list(tree.find_all(exp.SetOperation))))
    difficulty = 'easy' if score <= 1 else 'medium' if score <= 4 else 'hard'
    difficulty_method = 'structural_v1'
    label = str(row.get('source_difficulty') or '').strip().casefold()
    source_labels = {'easy':'easy','simple':'easy','basic':'easy','medium':'medium','moderate':'medium',
                     'intermediate':'medium','hard':'hard','complex':'hard','advanced':'hard','challenging':'hard'}
    if label in source_labels:
        difficulty = source_labels[label]
        difficulty_method = 'source_label'
    out = dict(row)
    out.update(database_id=row.get('database_id') or database or None,
               mysql_schema=';\n'.join(d.meta['source_sql'] for d in definitions)+';',
               fixture_inserts=[node.meta['source_sql'] for node in inserts],
               schema_fingerprint=fingerprint(schema_key), question_fingerprint=fingerprint(normalized_question(row['question'])),
               sql_fingerprint=fingerprint(canonical), difficulty=difficulty, complexity_score=score,
               difficulty_method=difficulty_method, canonical_sql=canonical)
    out['task_fingerprint'] = fingerprint(out['question_fingerprint']+out['schema_fingerprint']+out['sql_fingerprint'])
    out['validation'] = dict(row['validation'], static_status='passed', parser='sqlglot/mysql',
        references='scope_qualified', mysql_compatibility='static_candidate_not_server_verified')
    return out
