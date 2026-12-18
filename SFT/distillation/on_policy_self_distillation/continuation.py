"""Compare frozen-model SQL recovery from exact student-generated prefixes."""

from collections import Counter
import json
from pathlib import Path
import time

import modal

from SFT.distillation.self_distillation.artifacts import ROOT, TOKENIZER, read, save, selection_key
from SFT.distillation.self_distillation.pilot import VOLUMES, app as dataset_app, judge_image, recipe, score, volume
from .continuation_generate import app as generation_app, sample_continuations
from .metrics import BUDGETS

SOURCE_LABEL = "on-policy-hints-128-v1"
CONTEXTS = ("ordinary", "schema")
CUTS = (25, 50, 75)
DRAWS = 8
PER_BUDGET = 3

app = modal.App("sqlgen-50m-prefix-continuations")
app.include(dataset_app)
app.include(generation_app)
audit_image = judge_image.add_local_python_source("SFT.distillation.on_policy_self_distillation")


def sql_cuts(ids, open_id, close_id):
    """Return exact prefix lengths and SQL-token counts for three interior cuts.

    A 20-token SQL block gives cuts after 5, 10, and 15 SQL tokens. The
    preceding assistant output and opening tag are included in every prefix.
    Ambiguous tags and blocks too short for three distinct cuts are excluded.
    """
    if ids.count(open_id) != 1 or ids.count(close_id) != 1:
        return {}
    start = ids.index(open_id) + 1
    stop = ids.index(close_id)
    count = stop - start
    if count < 4:
        return {}
    return {percent: (start + count * percent // 100, count) for percent in CUTS}


def schema_text(user):
    """Read the DDL section of a native budget/schema/question user message."""
    _, marker, body = user.partition("\n\nSchema:\n")
    ddl, question, _ = body.partition("\n\nQuestion:\n")
    if not marker or not question:
        raise ValueError("Expected the original formatted user message")
    return ddl


def summarize(scored, keys):
    """Check pairing and measure recovery for each prefix and for each cut."""
    by_id = {item["id"]: item for item in keys}
    if len(by_id) != len(keys) or set(scored) != set(CONTEXTS):
        raise ValueError("Unexpected continuation membership")
    counts = {}
    for name, rows in scored.items():
        if len(rows) != len(keys) or {row["id"] for row in rows} != by_id.keys():
            raise ValueError(f"Expected exactly one judged answer per seed in {name}")
        group = {}
        for row in rows:
            key = by_id[row["id"]]
            prefix = (key["source_id"], key["cut"])
            stats = group.setdefault(prefix, Counter())
            matched = bool(row["verdict"].get("equal"))
            weak = matched and bool(row["verdict"].get("both_empty") or row["verdict"].get("both_all_null"))
            stats.update(draws=1, sql=int(matched), informative=int(matched and not weak),
                         accepted=int(row["outcome"] == "accepted"),
                         format=int(row["quality"]["format_adherent"]),
                         length=int(row["quality"]["length_adherent"]),
                         truncated=int(row["stop"] == "length"))
        if any(stats["draws"] != DRAWS for stats in group.values()):
            raise ValueError("Expected eight independent draws per prefix")
        counts[name] = group
    prefixes, totals = [], {}
    for cut in CUTS:
        totals[cut] = {name: Counter() for name in CONTEXTS}
        totals[cut]["paired"] = Counter(gains=0, losses=0, informative_gains=0, informative_losses=0)
        for source, point in sorted(counts["ordinary"]):
            if point != cut:
                continue
            stats = {name: dict(counts[name][source, point]) for name in CONTEXTS}
            prefixes.append(dict(source_id=source, cut=cut, **stats))
            for name, row in stats.items():
                totals[cut][name].update(row)
                totals[cut][name].update(prefixes=1, any_sql=int(row["sql"] > 0),
                                         any_informative=int(row["informative"] > 0))
            ordinary, schema = stats["ordinary"], stats["schema"]
            for metric, prefix in (("sql", ""), ("informative", "informative_")):
                totals[cut]["paired"].update({
                    prefix + "gains": int(schema[metric] > 0 and ordinary[metric] == 0),
                    prefix + "losses": int(ordinary[metric] > 0 and schema[metric] == 0),
                })
    return dict(by_cut=totals, prefixes=prefixes)


def _audit_projection(admin, reader, row, pruned_ddl):
    """Compare one reference on original data and its projection onto hinted DDL."""
    import pymysql
    import sqlglot
    from sqlglot import exp
    from data.ingest_mysql_benchmarks import validate_sql
    from pretraining_experiments.qwen_sql_teacher.execution import compare_values, query_ordered

    def quoted(name):
        return "`" + name.replace("`", "``") + "`"

    # Validation admits only local CREATE statements, literal INSERTs, and
    # read-only SELECTs. All databases here belong to the scratch MySQL server.
    original_setup, _ = validate_sql(row["context"], row["reference"])
    reduced_setup, _ = validate_sql(pruned_ddl, row["reference"])
    schemas = ("original_fixture", "reduced_fixture")
    phase = None
    results = []
    try:
        with admin.cursor() as cur:
            for db, setup in zip(schemas, (original_setup, reduced_setup), strict=True):
                phase = db
                cur.execute(f"DROP DATABASE IF EXISTS {db}")
                cur.execute(f"CREATE DATABASE {db}")
                cur.execute(f"USE {db}")
                for statement in setup:
                    cur.execute(statement)
            for create in sqlglot.parse(pruned_ddl, read="mysql"):
                table = quoted(create.this.this.name)
                columns = ", ".join(quoted(column.name) for column in create.this.expressions
                                    if isinstance(column, exp.ColumnDef))
                cur.execute(f"INSERT INTO reduced_fixture.{table} ({columns}) "
                            f"SELECT {columns} FROM original_fixture.{table}")
        for db in schemas:
            phase = db
            reader.select_db(db)
            with reader.cursor() as cur:
                cur.execute(row["reference"])
                results.append((len(cur.description), cur.fetchall()))
    except pymysql.MySQLError as error:
        # Connection errors indicate broken infrastructure, not a schema fault.
        if isinstance(error.args[0], int) and 2000 <= error.args[0] < 3000:
            raise
        return dict(status="mysql_error", phase=phase, code=error.args[0], reason=str(error))
    (left_cols, left), (right_cols, right) = results
    equal = compare_values(left, right, ordered=query_ordered(row["reference"]),
                           left_columns=left_cols, right_columns=right_cols)
    return dict(status="equal" if equal else "different_result",
                original_rows=len(left), reduced_rows=len(right),
                original_columns=left_cols, reduced_columns=right_cols)


@app.function(image=audit_image, volumes=VOLUMES, cpu=2, memory=4096, timeout=900)
def audit_pruning(label):
    """Independently verify that the exact saved pruned schemas preserve references."""
    from data.ingest_mysql_benchmarks import Rejected
    from pretraining_experiments.qwen_sql_teacher.execution import mysql_server

    volume.reload()
    location = ROOT / label
    location.mkdir(exist_ok=True)
    path = location / "column-audit.json"
    if path.exists():
        return read(path)
    ordinary = read(ROOT / SOURCE_LABEL / "panel.json")
    pruned = {row["id"]: row for row in read(ROOT / f"{SOURCE_LABEL}-schema" / "panel.json")}
    changes = [row for row in ordinary if row["prompt_ids"] != pruned[row["id"]]["prompt_ids"]]
    checked = []
    with mysql_server() as (admin, reader):
        for row in changes:
            try:
                result = _audit_projection(admin, reader, row, schema_text(pruned[row["id"]]["user"]))
            except Rejected as error:
                result = dict(status="guard_rejected", reason=str(error))
            checked.append(dict(id=row["id"], **result))
    result = dict(rows=checked, counts=Counter(row["status"] for row in checked))
    save(path, result)
    volume.commit()
    print(f"Pruning audit {dict(result['counts'])}", flush=True)
    return result


@app.function(image=recipe.image, volumes=VOLUMES, cpu=2, memory=4096, timeout=300)
def prepare_continuations(label, audit):
    """Select three changed-schema, execution-failed rollouts per budget."""
    from tokenizers import Tokenizer

    volume.reload()
    location = ROOT / label
    path = location / "continuation-panel.json"
    if path.exists():
        return read(path)
    ordinary = {row["id"]: row for row in read(ROOT / SOURCE_LABEL / "panel.json")}
    pruned = {row["id"]: row for row in read(ROOT / f"{SOURCE_LABEL}-schema" / "panel.json")}
    scored = read(ROOT / SOURCE_LABEL / "first-scored.json")
    eligible_schema = {row["id"] for row in audit["rows"] if row["status"] == "equal"}
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    open_id, close_id = (tokenizer.token_to_id(tag) for tag in ("<sql>", "</sql>"))
    if open_id is None or close_id is None:
        raise ValueError("Expected atomic SQL tags from the checkpoint tokenizer")
    selected, coverage, keys = [], Counter(), []
    by_context = {name: [] for name in CONTEXTS}
    for row in sorted(scored, key=lambda row: selection_key(f"continuation-v1:{row['id']}")):
        source = row["id"]
        if row["verdict"].get("equal") or source not in eligible_schema:
            continue
        cuts = sql_cuts(row["ids"], open_id, close_id)
        if not cuts:
            continue
        budget = row["budget"]
        coverage[budget] += 1
        if sum(item["budget"] == budget for item in selected) >= PER_BUDGET:
            continue
        selected.append(dict(id=source, budget=budget, sql_tokens=cuts[25][1],
                             cut_lengths={pct: end for pct, (end, _) in cuts.items()}))
        for cut, (length, _) in cuts.items():
            prefix = row["ids"][:length]
            for draw in range(DRAWS):
                key = f"{source}:{cut}:{draw}"
                keys.append(dict(id=key, source_id=source, cut=cut, draw=draw))
                for name, context in (("ordinary", ordinary[source]), ("schema", pruned[source])):
                    by_context[name].append(dict(context, id=key, prefix_ids=prefix))
    if len(selected) != len(BUDGETS) * PER_BUDGET:
        raise ValueError(f"Insufficient complete failed responses across four budgets: {coverage}")
    for name, rows in by_context.items():
        directory = ROOT / f"{label}-{name}"
        directory.mkdir(exist_ok=True)
        save(directory / "panel.json", rows)
    result = dict(source=SOURCE_LABEL, cuts=CUTS, draws=DRAWS, selected=selected,
                  eligible_by_budget=coverage, keys=keys)
    save(path, result)
    volume.commit()
    print(f"Selected {len(selected)} source rollouts from {sum(coverage.values())} eligible", flush=True)
    return result


@app.function(image=recipe.image, volumes=VOLUMES, cpu=.125, timeout=3600, max_containers=1)
def run(label):
    """Audit the saved hints, generate continuations, and score by prefix depth."""
    started = time.perf_counter()
    audit = audit_pruning.remote(label)
    panel = prepare_continuations.remote(label, audit)
    sample_continuations.remote(label)
    scored = {}
    for name in CONTEXTS:
        # The original pilot already verified each source reference, and the
        # scored continuation uses that unchanged original MySQL fixture.
        scored[name] = score.remote(f"{label}-{name}", "first", precheck_reference=False)
        print(f"{name}: {len(scored[name])} judged suffixes", flush=True)
    result = dict(panel={k: v for k, v in panel.items() if k != "keys"}, audit=audit,
                  recovery=summarize(scored, panel["keys"]), seconds=time.perf_counter() - started)
    volume.reload()
    save(ROOT / label / "summary.json", result)
    volume.commit()
    return result


@app.local_entrypoint()
def main(label: str = "on-policy-continuations-12-v1", output: str = ""):
    if not label or not label.startswith("on-policy-continuations-") or any(
        c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in label
    ):
        raise ValueError("Use a lowercase label starting with on-policy-continuations-")
    call = run.spawn(label)
    print(f"Continuation call {call.object_id}", flush=True)
    result = call.get()
    if output:
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["recovery"]["by_cut"]))
