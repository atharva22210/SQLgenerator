"""Score generated SQL on populated MySQL fixtures with a separate SELECT-only account."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets

import pymysql
import sqlglot
from data.ingest_mysql_benchmarks import Rejected, SOURCE_COLUMNS, Worker, validate_sql


def execute(conn, query):
    """Fetch positional columns so aliases have no effect and multiplicities survive."""
    with conn.cursor(pymysql.cursors.Cursor) as cur:
        cur.execute("START TRANSACTION READ ONLY")
        try:
            cur.execute(query)
            return list(cur.fetchall())
        finally:
            conn.rollback()


def judge(panel, predictions):
    """Score each candidate against its reference on one isolated fixture at a time."""
    return judge_rows((row for split in ("dev", "debug") for row in panel[split]), predictions)


def judge_rows(fixtures, predictions):
    """Score fixtures keyed by index, with populated context and reference SQL.

    Predictions contain index and generated_sql. Return per-prediction
    execution outcomes using the same isolated, read-only scoring as the pilot.
    """
    lookup = {row["index"]: row for row in fixtures}
    worker = Worker("dbpt" + secrets.token_hex(6) + "x", 0, False)
    scored = []
    try:
        for pred in predictions:
            row = lookup[pred["index"]]
            record = dict(sql_context=row["context"], sql=row["reference"])
            # Worker also copies ingestion metadata. These fields do not affect execution.
            record = {**dict.fromkeys(SOURCE_COLUMNS), **record, "id": row["index"]}
            result = worker.one("sft", row["index"], record)
            if result["status"] != "accepted":
                raise RuntimeError(result)
            gold = execute(worker.eval, row["reference"])
            ordered = bool(sqlglot.parse_one(row["reference"], read="mysql").args.get("order"))
            sql = pred["generated_sql"].strip()
            correct = runnable = same_rows = False
            error = None
            try:
                try:
                    validate_sql(row["context"], sql)
                except AttributeError as exc:
                    # SQLGlot 29 can raise an internal AttributeError for a
                    # malformed function expression. Limit this guard to the
                    # untrusted candidate parser: fixture/database failures
                    # must still surface instead of becoming model errors.
                    raise Rejected('prediction_parser_attribute_error') from exc
                got = execute(worker.eval, sql)
                runnable = True
                same_rows = Counter(got) == Counter(gold)
                correct = got == gold if ordered else same_rows
            except Rejected as exc:
                error = str(exc)
            except RecursionError:
                # A model can emit deeply nested or repetitive expressions.
                # A parser resource failure is an invalid prediction, not a
                # reason to discard the remaining evaluation questions.
                error = 'prediction_parser_recursion_limit'
            except pymysql.MySQLError as exc:
                if exc.args[0] >= 2000 and exc.args[0] < 3000:
                    raise
                error = str(exc.args[0])
            scored.append(dict(**pred, group=row["group"], correct=correct, runnable=runnable, same_rows=same_rows,
                               error=error, gold_only_null=all(all(v is None for v in item) for item in gold)))
    finally:
        worker.close()
    return scored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "predictions", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    panel = json.loads(args.panel.read_text())
    preds = json.loads(args.predictions.read_text())["rows"]
    # Each connection pair owns a random scratch schema, just as at ingestion.
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(judge, panel, preds[i::3]) for i in range(3)]
        rows = sorted((r for future in futures for r in future.result()), key=lambda r: r["index"])
    with args.output.open("x") as f:
        json.dump(rows, f, indent=2)
