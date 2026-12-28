"""Bounded discovery of a claimed MySQL source, without dialect repair.

This is a source investigation, not automatic ingestion. A semantic judge can
approve a query even when the publisher's CREATE TABLE cannot run in MySQL.
Keep those checks independent and preserve the publisher's bytes.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

import modal
from data.prepare_pretrain_data import image as cpu_base

REPO='MertML/refined-sql-create-context'
REVISION='01b2c292b4f0f4341c7362037380765910f7a3b0'
ROOT=Path('/vol/rl_data/rl-mysql-20261226-v1')
DEST=ROOT/'discovery/mertml-20261226-v1'
app=modal.App('sqlgen-rl-mertml-discovery')
volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
image=cpu_base.add_local_python_source('RL','data','infra','training','pretraining_experiments')


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def native_schema_red_flags(schema):
    """Missing VARCHAR lengths are a native MySQL error, not a repair target."""
    return ['varchar_without_length'] if re.search(r'\bVARCHAR\b(?!\s*\()',schema,re.I) else []


def read_public(url,path):
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(urllib.request.urlopen(url,timeout=60).read())
    return path.read_bytes()


@app.function(image=image,volumes={'/vol':volume},secrets=[modal.Secret.from_name('typesafe-jev')],
              cpu=4,memory=8192,timeout=720,scaledown_window=2)
def investigate():
    """Pin/download, inventory, compare known questions and screen a stratified100."""
    import pyarrow.parquet as pq
    from RL.data_preparation.validation import validate,normalized_question
    from RL.data_preparation.jev_audit import api,MODEL,QUESTIONS
    started=time.monotonic();volume.reload();DEST.mkdir(parents=True,exist_ok=True)
    raw=read_public(f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/refined-sql-create-context.json',DEST/'raw.json')
    read_public(f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/README.md',DEST/'source-README.md')
    metadata=json.loads(read_public(f'https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}',DEST/'source-metadata.json'))
    records=json.loads(raw);checked=[];rejections=Counter();native=Counter()
    for index,original in enumerate(records):
        row=dict(example_id=f'mertml:{index}',source='mertml',source_id=str(index),database_id=None,
            question=original['question'],mysql_schema=original['context'],reference_sql=original['answer'],
            original_split='train',dialect='publisher_claim_mysql_unverified',evidence='',validation={})
        flags=native_schema_red_flags(row['mysql_schema']);native.update(flags)
        try:
            enriched=validate(row);enriched['native_schema_red_flags']=flags;checked.append(enriched)
        except Exception as exc:rejections[str(exc)[:100]]+=1
    # Exact normalized question matches are reported as possible shared tasks;
    # they do not assume that changed schemas/types preserve the original task.
    source_questions={normalized_question(r['question']) for r in records}
    overlap={}
    for split in ['train','test']:
        file=ROOT/f'raw/spiderman/dataset_mysql/{split}_queries.csv'
        with file.open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        keys={normalized_question(r.get('question',r.get('Question',''))) for r in rows}
        overlap['spiderman_'+split]=len(source_questions & keys)
    historical_keys=set()
    for split in ['train','test']:
        file=ROOT.parent.parent/'sft/sft-prep-20261206-v1/sources/gretel'/f'{split}.parquet'
        if file.exists():
            table=pq.read_table(file,columns=['sql_prompt'])
            keys={normalized_question(v or '') for v in table['sql_prompt'].to_pylist()}
            overlap['gretel_'+split]=len(source_questions & keys);historical_keys.update(keys)
    # Deterministic stratification over parser-qualified rows, before the native
    # schema exclusion. It measures semantic screening separately from syntax.
    by=defaultdict(list)
    for row in checked:by[row['difficulty']].append(row)
    sample=[]
    for difficulty,count in [('easy',35),('medium',45),('hard',20)]:
        sample.extend(sorted(by[difficulty],key=lambda r:hashlib.sha256(r['example_id'].encode()).hexdigest())[:count])
    chosen={r['example_id'] for r in sample}
    sample.extend(sorted([r for r in checked if r['example_id'] not in chosen],key=lambda r:hashlib.sha256(r['example_id'].encode()).hexdigest())[:100-len(sample)])
    assert len(sample)==100
    save(DEST/'sample.json',sample)
    inventory=dict(repository=REPO,revision=REVISION,raw_sha256=hashlib.sha256(raw).hexdigest(),
        raw_rows=len(records),fields=sorted(records[0]),parser_pass=len(checked),parser_fail=len(records)-len(checked),
        native_schema_red_flags=dict(native),rows_without_fixture_inserts=sum('insert ' not in r['context'].lower() for r in records),
        license=(metadata.get('cardData') or {}).get('license'),files=[s['rfilename'] for s in metadata.get('siblings',[])],
        provenance='Publisher says derived from b-mc2/sql-create-context; upstream card declares CC-BY-4.0 and Spider/WikiSQL provenance. Refined repository has no declared license metadata or license file.',
        question_overlap=overlap,pretraining_overlap='Incomplete: original SynSQL/StarCoder records are unavailable.',
        parser_rejection_reasons=dict(rejections),sample_difficulty=dict(Counter(r['difficulty'] for r in sample)),
        parser_qualified_no_bare_varchar=sum(not r['native_schema_red_flags'] for r in checked),
        fixtures_available=False)
    save(DEST/'inventory.json',inventory);volume.commit()
    def judge(row):
        state={k:row[k] for k in ['example_id','question','mysql_schema','reference_sql']}
        payload=dict(model=MODEL,state=state,questions={'overall':QUESTIONS['overall']})
        key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest();path=DEST/'cases'/(key+'.json')
        if path.exists():return json.loads(path.read_text())
        response=api('systemone',payload);answer=response['answers']['overall']
        if answer['choice'] not in ('correct','incorrect','insufficient_context'):raise ValueError('Invalid judge choice')
        result=dict(example_id=row['example_id'],difficulty=row['difficulty'],native_schema_red_flags=row['native_schema_red_flags'],
            response=response,request_sha256=key)
        save(path,result);return result
    results=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(judge,row) for row in sample]):
            results.append(future.result())
            if len(results)%20==0:volume.commit();print('MertML sample',len(results),'/100',flush=True)
    results.sort(key=lambda r:r['example_id']);save(DEST/'semantic100.json',results)
    tokens=sum(r['response'].get('usage',{}).get('input_tokens',0) for r in results)
    summary=dict(inventory=inventory,model=MODEL,protocol='single_overall_choice_on_stratified_parser_qualified_sample',
        raw_semantic_verdicts=dict(Counter(r['response']['answers']['overall']['choice'] for r in results)),
        high_confidence_correct=sum(r['response']['answers']['overall']['choice']=='correct' and r['response']['answers']['overall']['confidence']>=.8 and r['response']['answers']['overall']['probabilities']['correct']>=.8 for r in results),
        input_tokens=tokens,estimated_API_USD=tokens/1e6*.021,seconds=time.monotonic()-started,
        decision='Do not expand or ingest for first RL run: source does not meet native MySQL schema requirement; no fixture data; refined-license provenance unresolved.',
        records_modified=False)
    save(DEST/'summary.json',summary);volume.commit();return summary


@app.local_entrypoint()
def main():
    print(json.dumps(investigate.remote(),indent=2))
