"""Extend only missing static checks to the complete official SpiderMan TRAIN."""
from collections import Counter
import csv
import json
from pathlib import Path
import time
import sqlglot
from .sources import record,rows,save,jsonl
from .validation import validate
from .pipeline import historical_keys
from .dedup import deduplicate


def prepare(root,output,commit=lambda:None):
    """Reuse pinned-source static caches; retain external test records separately."""
    root=Path(root);output=Path(output);started=time.monotonic()
    if (output/'preparation.json').exists():return json.loads((output/'preparation.json').read_text())
    cached={r['example_id']:r for _,r in rows(root/'prepared/candidates.jsonl')}
    for _,r in rows(root/'rejected/duplicates.jsonl'):
        if r.get('record',{}).get('schema_fingerprint'):cached[r['example_id']]=r['record']
    failed={r['example_id']:r for _,r in rows(root/'rejected/static.jsonl')}
    selected=[];official=[]
    folder=root/'raw/spiderman/dataset_mysql'
    for split in ('train','test'):
        with (folder/(split+'_queries.csv')).open(newline='') as stream:
            for r in csv.DictReader(stream):
                db=r['database'];item=record('spiderman',r['id'],db,r['question'],
                    (folder/'databases'/db/'schema.sql').read_text(),r['sql'],split,
                    fixture_directory=str(folder/'databases'/db/'data'))
                (selected if split=='train' else official).append(item)
    assert len(selected)==4663 and len(official)==682
    selected.extend(r for r in cached.values() if r['source']=='nvidia')
    # DataFramer is official TEST, hence eligible only for external evaluation.
    df=[r for _,r in rows(root/'official/sources.jsonl') if r['source']=='dataframer']
    official.extend(df)
    bird=[r for _,r in rows(root/'external_eval/bird_mini_dev_mysql.jsonl')]
    all_rows=selected+official
    valid=[];external_valid=[];rejected=[];reused=Counter();fresh=Counter()
    for i,item in enumerate(all_rows):
        key=item['example_id']
        if key in failed:
            rejected.append(failed[key]);reused['failed']+=1;continue
        try:
            if key in cached:
                checked=cached[key];reused['passed']+=1
            else:
                checked=validate(item);fresh[item['source']]+=1
            (valid if item['original_split']=='train' else external_valid).append(checked)
        except (ValueError,sqlglot.errors.SqlglotError) as exc:
            rejected.append(dict(example_id=key,source=item['source'],reason=str(exc),record=item))
        if (i+1)%1000==0:print('Final static',i+1,'/',len(all_rows),flush=True)
    qhistory,thistory,coverage=historical_keys(valid,output)
    clean,duplicates=deduplicate(valid,qhistory,thistory,external_valid+official+bird)
    # External DF examples are screened but cannot become training data.
    candidates=clean+[r for r in external_valid if r['source']=='dataframer']
    jsonl(output/'candidates.jsonl',candidates)
    jsonl(output/'official.jsonl',official+bird)
    jsonl(output/'external_static.jsonl',external_valid)
    jsonl(output/'static_rejected.jsonl',rejected)
    jsonl(output/'duplicate_rejected.jsonl',duplicates)
    summary=dict(raw_spiderman_train=4663,official_spiderman_test=682,
        candidates=dict(Counter(r['source'] for r in candidates)),
        train_candidates=dict(Counter(r['source'] for r in clean)),
        static_reused=dict(reused),static_fresh=dict(fresh),
        rejected=dict(Counter(r['source'] for r in rejected)),
        duplicates=dict(Counter(r['reason'] for r in duplicates)),
        historical=coverage,seconds=time.monotonic()-started,
        dataframer='Official TEST only: screened externally, never reassigned to training',
        logiccat='Excluded from first RL pool as requested')
    save(output/'preparation.json',summary);commit();return summary
