"""Deadline-bounded parallel screening for the authorized 60:40 dataset."""

from collections import Counter
import json
import time

import modal

from RL.baseline_goldilocks.common import volume, write_json
from RL.data_preparation.final_export import save_jsonl
from RL.external_source_profile.run import INPUT, cpu_image, hydrate
from RL.external_source_profile.prepare import read_rows

from .prepare import GRETEL_TEST, ORIGINAL_EXPERIMENT, ROOT, queue

app = modal.App('sqlgen-final-business-screen')
historical = modal.Volume.from_name('sqlgen-data',environment_name='main')
posttrain = modal.Volume.from_name('post-train-data',environment_name='main')
SHARDS = 36


@app.function(image=cpu_image, volumes={'/vol':volume,'/historical':historical,'/posttrain':posttrain},
              cpu=4, memory=12288, timeout=740, scaledown_window=2)
def prepare(cutoff: float):
    """Exclude historical SFT/official overlap before allocating any JEV calls."""
    import shutil
    volume.reload()
    queued, audit = queue(INPUT,min(cutoff,time.time()+660))
    write_json(ROOT/'contamination-audit.json',audit)
    official = ROOT/'official'
    official.mkdir(parents=True,exist_ok=True)
    for file in (INPUT/'official').glob('*.jsonl'):
        shutil.copyfile(file,official/file.name)
    shutil.copyfile(GRETEL_TEST,official/'gretel-test.parquet')
    write_json(ROOT/'ingestion.json', json.loads((INPUT/'ingestion.json').read_text()))
    for shard in range(SHARDS):
        save_jsonl(ROOT/'queue'/f'{shard:02}.jsonl',queued[shard::SHARDS])
    summary = dict(queued=len(queued), coverage_complete=audit['coverage_complete'],
                  unresolved=audit['unresolved'], covered_files=len(audit['covered']),
                  original_sft1_budget_files=audit['original_sft1_budget_files'],
                  historical_hits=len(audit['excluded_source_ids']), within_pool_duplicates=len(audit['within_candidate_duplicates']),
                  count_by_source_split=dict(Counter(r['source']+'/'+r['verifier_split'] for r in queued)))
    write_json(ROOT/'screening-queue.json',summary)
    volume.commit()
    print(json.dumps(summary),flush=True)
    return summary


@app.function(image=cpu_image, volumes={'/vol':volume}, cpu=3, memory=6816, timeout=590,
              max_containers=18, scaledown_window=2, secrets=[modal.Secret.from_name('typesafe-jev')])
def screen_shard(shard: int, cutoff: float):
    """Screen one preassigned shard and retain native caches and provenance."""
    from RL.external_source_profile.business_pilot.run import judge_input, matches_upstream
    from RL.gretel_rl_final.validation import validate_records
    from .screen import mutations, pilot_caches

    volume.reload()
    folder = ROOT/'screen'/f'{shard:02}'
    final = folder/'summary.json'
    if final.exists():
        return json.loads(final.read_text())
    meta = read_rows(ROOT/'queue'/f'{shard:02}.jsonl')
    rows = hydrate(meta)
    seeded = pilot_caches(folder,rows)
    roots = [ORIGINAL_EXPERIMENT/source/'gretel_final_validation/jev/cases'
             for source in {r['source'] for r in rows}]
    if not rows:
        return dict(shard=shard,total=0,accepted=0)
    result = validate_records(folder,rows,min(time.time()+535,cutoff),commit=lambda:None,
                              judge_input=judge_input,reference_check=matches_upstream,
                              persist_fixture_inserts=False,extra_judge_cache_roots=roots,
                              mutations_for=mutations)
    accepted = result['accepted']
    summary = dict(result['report'],shard=shard,pilot_cache_seeded=seeded,
                   count_by_source_split=dict(Counter(r['source']+'/'+r['verifier_split'] for r in accepted)))
    save_jsonl(folder/'accepted.jsonl',accepted)
    write_json(final,summary)
    volume.commit()
    print(json.dumps(summary),flush=True)
    return summary


@app.local_entrypoint()
def main(deadline: float, resume: bool=False):
    """Run independent screenings within the experiment deadline."""
    if not resume:
        selected=prepare.remote(deadline-1260)
        if not selected['coverage_complete']:
            print('Rows are quarantined pending complete historical SFT coverage.',flush=True)
            return
    remaining = deadline-1170-time.time()
    if remaining<=0:
        raise TimeoutError('Insufficient remaining time for validated dataset preparation')
    calls = {i:screen_shard.spawn(i,deadline-920) for i in range(SHARDS)}
    complete = []
    for i,call in calls.items():
        try:
            complete.append(call.get(timeout=max(1,deadline-900-time.time())))
        except Exception as error:
            print(f'Shard {i}: {type(error).__name__}: {error}',flush=True)
    totals=Counter()
    for value in complete:
        totals.update(value.get('count_by_source_split',{}))
    print(json.dumps(dict(shards_completed=len(complete),accepted=totals)),flush=True)
