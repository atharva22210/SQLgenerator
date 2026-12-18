"""Derive teacher-only inputs from a training reference and the visible DDL."""

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

DIALECT = "mysql"
CONDITIONS = ("ordinary", "schema", "operations", "skeleton")
MASKED_EXPRESSIONS = (
    exp.Identifier, exp.Literal, exp.Boolean, exp.Null, exp.Var,
    exp.HexString, exp.BitString, exp.ByteString, exp.National, exp.RawString,
    exp.UnicodeString,
)
CLAUSES = {
    exp.Select: "SELECT", exp.Join: "JOIN", exp.Where: "WHERE",
    exp.Group: "GROUP BY", exp.Having: "HAVING", exp.Order: "ORDER BY",
    exp.Limit: "LIMIT", exp.Distinct: "DISTINCT", exp.Union: "UNION",
    exp.Intersect: "INTERSECT", exp.Except: "EXCEPT", exp.CTE: "CTE",
    exp.Subquery: "SUBQUERY", exp.Window: "WINDOW",
}


def visible_tables(query):
    """Resolve physical tables through scopes, excluding CTE and subquery aliases."""
    return {
        source.name.lower()
        for scope in traverse_scope(query)
        for _, source in scope.selected_sources.values()
        if isinstance(source, exp.Table)
    }


def referenced_columns(query, tables):
    """Return resolved columns per table, or None when pruning might hide evidence."""
    if any(join.args.get("using") or join.method == "NATURAL"
           for join in query.find_all(exp.Join)):
        return None
    schema = {name: {column.name.lower(): "UNKNOWN" for column in ddl.find_all(exp.ColumnDef)}
              for name, ddl in tables.items()}
    try:
        resolved = qualify(query.copy(), dialect=DIALECT, schema=schema)
        columns = {name: set() for name in tables}
        for scope in traverse_scope(resolved):
            for column in scope.columns:
                source = scope.sources.get(column.table)
                if isinstance(source, exp.Table):
                    if column.is_star:
                        return None
                    columns[source.name.lower()].add(column.name.lower())
                elif source is None:
                    # Correlated columns can live in an outer scope. Keep all
                    # columns if we cannot resolve them locally.
                    return None
        if any(not isinstance(star.parent, exp.Count) for star in resolved.find_all(exp.Star)):
            return None
        return columns
    except SqlglotError:
        return None


def prune_schema(schema, query):
    """Keep reference tables in the prompt's CREATE TABLE format.

    When column resolution is ambiguous or a table has constraints or uses
    COUNT(*) alone, keep its original columns. A reference can use one valid
    route through the schema even when the question admits several.
    """
    try:
        ddl = sqlglot.parse(schema, read=DIALECT)
        if not all(isinstance(node, exp.Create) and isinstance(node.this, exp.Schema)
                   and isinstance(node.this.this, exp.Table) for node in ddl):
            return schema, "unrecognized_schema"
        tables = {node.this.this.name.lower(): node for node in ddl}
        used_tables = visible_tables(query)
    except SqlglotError:
        return schema, "unresolved_schema"
    if not used_tables or not used_tables <= tables.keys():
        return schema, "unresolved_tables"
    used_columns = referenced_columns(query, tables)
    kept = []
    removed_columns = 0
    for name, node in tables.items():
        if name not in used_tables:
            continue
        columns = used_columns[name] if used_columns is not None else set()
        definitions = node.this.expressions
        if (columns and all(isinstance(item, exp.ColumnDef) and not item.constraints
                            for item in definitions)):
            selected = [item for item in definitions if item.name.lower() in columns]
            if len(selected) == len(columns) and len(selected) < len(definitions):
                node = node.copy()
                node.this.set("expressions", [item.copy() for item in selected])
                removed_columns += len(definitions) - len(selected)
        kept.append(node)
    if len(kept) == len(tables) and not removed_columns:
        return schema, "already_relevant"
    return "\n".join(node.sql(dialect=DIALECT) + ";" for node in kept), (
        "columns_pruned" if removed_columns else "tables_pruned"
    )


def operation_hint(query):
    """List syntax features present in the reference AST without identifiers or values."""
    operations = set()
    for node in query.walk():
        if type(node) in CLAUSES:
            operations.add(CLAUSES[type(node)])
        if isinstance(node, exp.AggFunc):
            operations.add(node.sql_name())
        if isinstance(node, exp.Ordered):
            operations.add("ORDER BY DESC" if node.args.get("desc") else "ORDER BY ASC")
        if isinstance(node, exp.Join) and node.side:
            operations.add(f"{node.side} JOIN")
    return ", ".join(sorted(operations))


def skeleton_hint(query):
    """Render the reference structure with names, aliases, and literal values masked."""
    def mask(node):
        if isinstance(node, MASKED_EXPRESSIONS):
            return exp.Placeholder()
        if isinstance(node, exp.Anonymous):
            node.set("this", "_")
        return node

    return query.transform(mask).sql(dialect=DIALECT, comments=False)


def build_teacher_messages(user, reference):
    """Return three teacher messages plus schema treatment metadata.

    user is the original budget/schema/question text without role delimiters.
    reference is a single training SELECT. Prompt changes never affect the
    student context or MySQL fixture.
    """
    head, schema_start, rest = user.partition("\n\nSchema:\n")
    schema, question_start, question = rest.partition("\n\nQuestion:\n")
    if not schema_start or not question_start:
        raise ValueError("Expected the checkpoint's budget/schema/question prompt")
    statements = sqlglot.parse(reference, read=DIALECT)
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise ValueError("Expected exactly one reference query")
    query = statements[0]
    pruned, status = prune_schema(schema, query)
    return {
        "schema": head + schema_start + pruned + question_start + question,
        "operations": user + "\n\nSQL operations for this question:\n" + operation_hint(query),
        "skeleton": user + "\n\nSQL skeleton for this question (? marks a hidden name or value):\n"
        + skeleton_hint(query),
    }, status
