"""Resume only unfinished visible-text contamination files, never source data."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image

app=modal.App('sqlgen-gretel-overlap-recovery')
volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
historical=modal.Volume.from_name('sqlgen-data',environment_name='main')
posttrain=modal.Volume.from_name('post-train-data',environment_name='main')
image=mysql_image.add_local_python_source('RL','SFT')
ROOT=Path('/vol/rl_data/gretel-rl-20261228-v1')


@app.function(image=image,volumes={'/vol':volume,'/historical':historical,'/posttrain':posttrain},
              cpu=8,memory=8192,timeout=230,scaledown_window=2)
def recover():
    """Check the selected3500 against original unfinished paths concurrently.

    Completed original files are reused as evidence. Each new file is either
    fully covered or remains explicitly unresolved; token arrays are ignored
    because they have no recoverable question text in this workflow.
    """
    import pyarrow.parquet as pq
    from .selection import CandidateOverlap,historical_values,SCAN_COLUMNS
    volume.reload();started=time.time()
    deadline=min(started+195,datetime(2026,12,27,21,42,10,tzinfo=timezone.utc).timestamp())
    original=json.loads((ROOT/'overlap-report.json').read_text())
    candidates=[json.loads(line) for line in (ROOT/'candidates.jsonl').read_text().splitlines() if line.strip()]
    identities={r['source_id'] for r in candidates}
    overlap=CandidateOverlap({r['source_id']:r['question'] for r in candidates})
    unfinished={x['path'] for x in original['skipped'] if x['reason']!='no_identity_or_text_columns'}
    unfinished.update(x['path'] for x in original['errors'])
    prior_path=ROOT/'supplemental-overlap.json'
    prior=json.loads(prior_path.read_text()) if prior_path.exists() else {}
    prior_coverage={r['path']:r for r in prior.get('coverage',[])}
    total_requested=len(unfinished)
    unfinished.difference_update(prior_coverage)
    # Thread-local file parsing can run concurrently; the immutable inverted
    # index and CPython setdefault operations only add conservative hit evidence.
    id_hits=dict(prior.get('source_id_hits',{}));overlap.hits.update(prior.get('text_hits',{}))
    coverage=list(prior_coverage.values());unresolved=[]
    def one(name):
        path=Path(name);count=0
        if time.time()>=deadline:return dict(path=name,reason='recovery_deadline')
        if not path.exists():return dict(path=name,reason='not_mounted')
        def consume(value):
            nonlocal count
            for kind,text in historical_values(value):
                count+=1
                if kind=='id' and text in identities:id_hits.setdefault(text,name)
                elif kind=='question':overlap.observe(text,path)
        try:
            if path.suffix=='.parquet':
                parquet=pq.ParquetFile(path)
                columns=[c for c in parquet.schema_arrow.names if c in SCAN_COLUMNS]
                if not columns:return dict(path=name,covered=True,identity_and_question_values=0,no_text_columns=True)
                for batch in parquet.iter_batches(batch_size=4096,columns=columns):
                    consume(batch.to_pylist())
                    if time.time()>=deadline:raise TimeoutError('partial_file_deadline')
            elif path.suffix=='.jsonl':
                with path.open() as stream:
                    for n,line in enumerate(stream):
                        if line.strip():consume(json.loads(line))
                        if n%512==0 and time.time()>=deadline:raise TimeoutError('partial_file_deadline')
            elif path.suffix=='.json':consume(json.loads(path.read_text()))
            else:return dict(path=name,reason='unsupported_file')
            return dict(path=name,covered=True,identity_and_question_values=count)
        except Exception as exc:return dict(path=name,reason=type(exc).__name__,error=str(exc)[:250])
    names=sorted(unfinished,key=lambda p:(0 if p.endswith('.jsonl') else 1 if p.endswith('.json') else 2,p))
    with ThreadPoolExecutor(max_workers=32) as pool:
        futures=[pool.submit(one,path) for path in names]
        for future in as_completed(futures):
            result=future.result()
            (coverage if result.get('covered') else unresolved).append(result)
            if (len(coverage)+len(unresolved))%1000==0:
                print(json.dumps(dict(done=len(coverage),unresolved=len(unresolved),hits=len(overlap.hits),seconds=time.time()-started)),flush=True)
    excluded=set(id_hits)|set(overlap.hits)
    merged_complete=not unresolved and len(coverage)==total_requested
    result=dict(original_completed_files=len(original['coverage']),recovery_requested_files=total_requested,this_pass_requested_files=len(unfinished),
        recovery_completed_files=len(coverage),coverage=coverage,unresolved=unresolved,
        coverage_complete=merged_complete,source_id_hits=id_hits,text_hits=overlap.hits,
        excluded_source_ids=sorted(excluded),excluded_example_ids=sorted(r['example_id'] for r in candidates if r['source_id'] in excluded),
        unique_historical_questions=len(overlap.seen),elapsed_seconds=time.time()-started,
        methodology=original['methodology'],global_pretraining_coverage=original['global_pretraining_coverage'],
        limitation='Reuses592 complete files and scans only original unfinished files; supplemental hits must be removed before validation/profile/freeze. No semantic deduplication or full pretraining corpus coverage.')
    (ROOT/'supplemental-overlap.json').write_text(json.dumps(result,indent=2))
    volume.commit()
    summary={k:v for k,v in result.items() if k not in ('coverage','source_id_hits','text_hits','unresolved')}
    summary['unresolved_count']=len(unresolved)
    print(json.dumps(summary),flush=True)
    return summary


@app.local_entrypoint()
def main():recover.remote()
