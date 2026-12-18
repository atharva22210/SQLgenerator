"""Compare an unhinted second draw with SQL-first repair on the same failures."""

import time

import modal

from .artifacts import ROOT, read, save
from .pilot import app as data_app, recipe, score, volume
from .generate import generate

app = modal.App("sqlgen-50m-sql-first-followup")
app.include(data_app)


@app.function(image=recipe.image, volumes={"/vol": volume}, cpu=.125, timeout=10800)
def compare(label):
    """Keep the original pilot fixed and score two additional retry strategies."""
    started = time.perf_counter()
    volume.reload()
    out = ROOT / label
    first = read(out / "first-scored.json")
    original_retry = read(out / "retry-scored.json")
    failures = {r["id"]: r for r in first if r["outcome"] != "accepted"}
    unhinted_call = generate.spawn(label, "unhinted")
    sql_call = generate.spawn(label, "sql-first")
    unhinted_call.get()
    ordinary = score.spawn(label, "unhinted")
    sql_gen = sql_call.get()
    sql_first = score.remote(label, "sql-first")
    explained_gen = generate.remote(label, "explain")
    explained = score.remote(label, "explain")
    unhinted = ordinary.get()

    def succeeded(rows, budget, check):
        return sum(check(row) for row in rows if row["budget"] == budget)

    def accepted(row):
        return row["outcome"] == "accepted"

    def matches(row):
        return row["stop"] == "stop" and bool(row["verdict"].get("equal"))

    data = {
        budget: {
            "failures": sum(r["budget"] == budget for r in failures.values()),
            "unhinted_accepted": succeeded(unhinted, budget, accepted),
            "hinted_accepted": succeeded(original_retry, budget, accepted),
            "sql_first_match": succeeded(sql_first, budget, matches),
            "sql_first_accepted": succeeded(explained, budget, accepted),
        }
        for budget in ("zero", "low", "medium", "high")
    }
    accepted_ids = {
        name: sorted(row["id"] for row in rows if accepted(row))
        for name, rows in (("unhinted", unhinted), ("hinted", original_retry), ("sql_first", explained))
    }
    result = dict(by_budget=data, accepted_ids=accepted_ids, failures=len(failures),
                  extra_generations=len(unhinted)+len(sql_gen["rows"])+sum(
                      r["budget"] != "zero" and matches(r) for r in sql_first),
                  explanation_attempts=len(explained_gen["rows"]),
                  wall_seconds=time.perf_counter()-started)
    volume.reload()
    save(out / "sql-first-followup.json", result)
    volume.commit()
    print(result, flush=True)
    return result


@app.local_entrypoint()
def main(label: str = "fixed-dataset-hint-pilot-v1"):
    call = compare.spawn(label)
    print(call.object_id, flush=True)
