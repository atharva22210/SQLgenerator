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
    lookup = {r["index"]: r for split in ("dev", "debug") for r in panel[split]}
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
            correct = runnable = False
            error = None
            try:
                validate_sql(row["context"], sql)
                got = execute(worker.eval, sql)
                runnable = True
                correct = got == gold if ordered else Counter(got) == Counter(gold)
            except Rejected as exc:
                error = str(exc)
            except pymysql.MySQLError as exc:
                if exc.args[0] >= 2000 and exc.args[0] < 3000:
                    raise
                error = str(exc.args[0])
            scored.append(dict(**pred, group=row["group"], correct=correct, runnable=runnable,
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
