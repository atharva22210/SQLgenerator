"""Count novel source tasks before spending on semantic checks or inference.

This CPU-only audit writes a new analysis directory. It never edits a release,
checkpoint, fixture, or split, and never generates another teacher answer.
"""
import hashlib
import json
from pathlib import Path
import time

import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image

app = modal.App("sqlgen-unused-qwen-provenance")
volume = modal.Volume.from_name("sqlgen-sft-data", environment_name="main")
image = mysql_image.add_local_python_source("RL", "SFT")
BUNDLE = Path("/vol/sft/sft-prep-20261206-v1")
OUT = Path("/vol/rl_data/qwen-unused-provenance-20261228-v1")


def write(path, value):
    """Atomically publish complete evidence; do not overwrite source artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


@app.function(image=image, volumes={"/vol": volume}, cpu=2, memory=8192,
              timeout=600, scaledown_window=2)
def audit():
    """Return counts and persist source-ID sets across every published budget.

    A budget change is not a new question. Incomplete exposure history therefore
    excludes the union of admitted training tasks, not just rows sampled in a
    particular checkpoint. Raw teacher job inputs supply the candidate universe.
    """
    import pyarrow.parquet as pq
    started = time.time()
    volume.reload()
    teacher = BUNDLE / "qwen_teacher"
    admitted, heldout, universe = set(), set(), set()
    manifests, jobs = [], []
    for path in sorted(teacher.glob("*/tokenized/manifest.json")):
        manifest = json.loads(path.read_text())
        counts, ids_by_bucket = {}, {}
        for bucket, metadata in manifest["buckets"].items():
            if not bucket.startswith("sql/"):
                continue
            ids = set()
            for name in metadata["files"]:
                ids.update(str(x) for x in pq.read_table(path.parent / name,
                           columns=["source_id"])["source_id"].to_pylist())
            counts[bucket] = len(ids)
            ids_by_bucket[bucket] = sorted(ids)
            (admitted if bucket.startswith("sql/train/") else heldout).update(ids)
        manifests.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              ready=manifest.get("ready"), counts=counts, source_ids=ids_by_bucket))
    for path in sorted(teacher.glob("*/inputs.parquet")):
        table = pq.read_table(path, columns=["source_id", "split"])
        splits = {}
        for row in table.to_pylist():
            sid = str(row["source_id"])
            splits.setdefault(row["split"], set()).add(sid)
        universe.update(splits.get("train", set()))
        for split, ids in splits.items():
            if split != "train":
                heldout.update(ids)
        jobs.append(dict(path=str(path), rows=len(table),
                         counts={k: len(v) for k, v in splits.items()}))
    # The separate zero-answer job uses the original optional-zero source file.
    zero_source = BUNDLE / "splits-domain-v2/sql_optional_zero/train.parquet"
    zero = pq.read_table(zero_source, columns=["source_id"])["source_id"].to_pylist()
    universe.update(map(str, zero))
    run = Path("/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1")
    config = json.loads((run / "config.json").read_text())
    history = [json.loads(s) for s in (run / "history.jsonl").read_text().splitlines() if s]
    histories = []
    for path in sorted(Path("/vol/sft").glob("**/config.json")):
        if "/runs/" not in str(path) and "/distillation/" not in str(path):
            continue
        try:
            item = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        histories.append(dict(path=str(path), config=item))
    evidence_paths = [str(p) for p in Path("/vol/sft").glob("**/*")
                      if p.is_file() and any(s in p.name.lower() for s in
                      ("consumed", "exposure", "sampled-ids", "training-ids"))]
    remaining = universe - admitted - heldout
    report = dict(candidate_source_tasks=len(universe), admitted_train_source_tasks=len(admitted),
                  heldout_source_tasks=len(heldout), candidate_admitted_overlap=len(universe & admitted),
                  remaining_before_question_schema_dedup=len(remaining), remaining_source_ids=sorted(remaining),
                  published_manifests=[{k:v for k,v in m.items() if k!="source_ids"} for m in manifests],
                  teacher_jobs=jobs, initializer_config=config, initializer_history_rows=len(history),
                  initializer_history_keys=sorted({k for row in history for k in row}),
                  possible_consumption_manifests=evidence_paths,
                  run_configs_found=len(histories), seconds=time.time()-started,
                  policy="Exclude all admitted training source tasks when complete consumed-ID history is unavailable.")
    write(OUT / "pool-evidence.json", dict(manifests=manifests, jobs=jobs,
          admitted_ids=sorted(admitted), heldout_ids=sorted(heldout), candidate_ids=sorted(universe)))
    write(OUT / "run-configs.json", histories)
    write(OUT / "report.json", report)
    volume.commit()
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main():
    audit.remote()


@app.function(image=image, volumes={"/vol": volume}, cpu=2, memory=8192,
              timeout=300, scaledown_window=2)
def inspect_remaining():
    """Inspect the residual IDs and saved exposure evidence without inference.

    Preserve raw teacher statuses, including unsuccessful outputs. A failed
    generation is not promoted to a validated reference just because it is new.
    """
    import pyarrow.parquet as pq
    volume.reload()
    report = json.loads((OUT / "report.json").read_text())
    wanted = set(report["remaining_source_ids"])
    teacher = BUNDLE / "qwen_teacher"
    records = []
    for path in sorted(teacher.glob("**/*.parquet")):
        if "/tokenized/" in str(path) or "/analysis/" in str(path):
            continue
        parquet = pq.ParquetFile(path)
        if "source_id" not in parquet.schema_arrow.names:
            continue
        ids = parquet.read(columns=["source_id"])["source_id"].to_pylist()
        indices = [i for i, sid in enumerate(ids) if str(sid) in wanted]
        if indices:
            table = parquet.read()
            for i in indices:
                records.append(dict(path=str(path), row=table.slice(i, 1).to_pylist()[0]))
    exclusions = json.loads((teacher / "qwen-coder7b-full-c200-plus-zero-v2/tokenized/zero-exclusions.json").read_text())
    exposure_path = Path(report["possible_consumption_manifests"][0])
    exposure = json.loads(exposure_path.read_text())
    details = dict(remaining_records=records,
                   zero_exclusions=[r for r in exclusions if str(r["source_id"]) in wanted],
                   exposure_path=str(exposure_path), exposure=exposure)
    write(OUT / "remaining-evidence.json", details)
    volume.commit()
    print(json.dumps(dict(record_count=len(records), zero_exclusions=details["zero_exclusions"],
          exposure_keys=list(exposure) if isinstance(exposure, dict) else ["list"],
          records=[dict(path=r["path"], source_id=r["row"]["source_id"],
                        fields=list(r["row"]), accepted=r["row"].get("accepted"),
                        sql=r["row"].get("sql"), raw=str(r["row"].get("raw", ""))[:250])
                   for r in records]), indent=2), flush=True)


@app.local_entrypoint()
def inspect():
    inspect_remaining.remote()


@app.function(image=image, volumes={"/vol": volume}, cpu=2, memory=8192,
              timeout=300, scaledown_window=2)
def finish():
    """Resolve the four residual tasks from existing output and decision files.

    The original Gretel SQL in inputs.parquet is NOT a Qwen answer. Keep that
    distinction explicit when inspecting failed teacher outputs.
    """
    import pyarrow.parquet as pq
    from .provenance import task_key, novel_tasks
    from SFT.distillation.off_policy_kd.filtering import selected_high_ids
    volume.reload()
    report = json.loads((OUT / "report.json").read_text())
    wanted = set(report["remaining_source_ids"])
    saved = []
    for job in (BUNDLE / "qwen_teacher").glob("*/inputs.parquet"):
        path = job.parent
        spec = json.loads((path / "job.json").read_text())
        size = spec["config"]["batch_size"]
        inputs = pq.read_table(job, columns=["source_id", "question", "schema"]).to_pylist()
        for position, row in enumerate(inputs):
            if str(row["source_id"]) not in wanted:
                continue
            batch = position // size
            raw = path / "raw" / f"{batch:06d}.json"
            decision = path / "decisions" / f"{batch:06d}.json"
            item = dict(source_id=str(row["source_id"]), job=str(path), question=row["question"], schema=row["schema"])
            if raw.exists():
                contents = json.loads(raw.read_text())
                item["output"] = contents["outputs"][position % size]
            if decision.exists():
                item["decision"] = json.loads(decision.read_text())[position % size]
            saved.append(item)
    write(OUT / "positive-budget-evidence.json", saved)
    pools = json.loads((OUT / "pool-evidence.json").read_text())
    source_rows = pq.read_table(BUNDLE / "splits-domain-v2/sql_optional_zero/train.parquet",
                               columns=["source_id", "question", "schema"]).to_pylist()
    admitted = set(pools["admitted_ids"])
    heldout = set(pools["heldout_ids"])
    excluded_keys = {task_key(r["question"], r["schema"]) for r in source_rows
                     if str(r["source_id"]) in admitted | heldout}
    for job in (BUNDLE / "qwen_teacher").glob("*/inputs.parquet"):
        for r in pq.read_table(job, columns=["source_id", "split", "question", "schema"]).to_pylist():
            if r["split"] != "train":
                excluded_keys.add(task_key(r["question"], r["schema"]))
    remaining = novel_tasks(source_rows, admitted | heldout, excluded_keys)
    high, _ = selected_high_ids(Path(report["initializer_config"]["token_mixture"]["audit_summary"]))
    active = next(m for m in pools["manifests"] if "plus-zero-v2" in m["path"])
    original_admitted = set().union(*(set(ids) if name != "sql/train/high" else set(ids) & high
                                    for name, ids in active["source_ids"].items() if name.startswith("sql/train/")))
    decisions = {r["source_id"]: r["decision"] for r in saved if "decision" in r}
    exclusions = [dict(source_id=str(r["source_id"]),
                       reason=decisions.get(str(r["source_id"]), {}).get("reason", "no_accepted_saved_answer"))
                  for r in remaining]
    # Every residual candidate must have a recorded rejection. Otherwise fail
    # closed instead of silently treating an unreviewed answer as unsuitable.
    if any(r["reason"] not in {"mysql_parse_error", "expected_one_readonly_query"} for r in exclusions):
        raise ValueError("Residual output requires further review")
    report.update(original_initializer_admitted_source_tasks=len(original_admitted),
                  remaining_after_question_schema_dedup=len(remaining), final_eligible_examples=0,
                  residual_exclusions=exclusions, stage="stopped_at_provenance_and_existing_static_gate",
                  profile=dict(status="not_run", reason="No eligible unused saved Qwen references"),
                  jev_requests=0, gpu_seconds=0, native_mysql_rechecks=0,
                  no_existing_dataset_or_weights_modified=True,
                  historical_consumption="Only aggregate histories/configs available across runs; whole admitted pool excluded.",
                  baseline_exposure_note="baseline-exposure.json contains aggregate counters, not source IDs; its 8000121 total differs from this initializer's 8000025 and cannot establish consumption.",
                  limitations=["Global pretraining overlap coverage remains incomplete.",
                               "Source job inputs include failed outputs, so39759 is a candidate-task universe, not a count of valid Qwen answers.",
                               "No execution, fixture-strength, or semantic claims are made for rejected residual answers."])
    write(OUT / "report.json", report)
    write(OUT / "eligible-records.json", [])
    print(json.dumps({k:v for k,v in report.items() if k not in
                     {"initializer_config", "initializer_history_keys", "published_manifests"}}, indent=2), flush=True)
    volume.commit()


@app.local_entrypoint()
def resolve():
    finish.remote()


@app.function(image=image, volumes={"/vol": volume}, cpu=0.25, timeout=60, scaledown_window=2)
def publish_notes(notes):
    """Attach the analytical report to this audit, without publishing a dataset."""
    volume.reload()
    report = json.loads((OUT / "report.json").read_text())
    if report.get("final_eligible_examples") != 0:
        raise ValueError("These notes describe an empty eligibility gate")
    (OUT / "Takeaways.md").write_text(notes)
    write(OUT / "eligible-records.json", [])
    # An earlier audit revision wrote an empty JSON array using a JSONL name.
    # Remove only that exact file in this new audit folder, not any RL release.
    scratch = OUT / "train.jsonl"
    if scratch.exists() and scratch.read_text() == "[]\n":
        scratch.unlink()
    volume.commit()


@app.local_entrypoint()
def document():
    publish_notes.remote(Path(__file__).with_name("Takeaways.md").read_text())
