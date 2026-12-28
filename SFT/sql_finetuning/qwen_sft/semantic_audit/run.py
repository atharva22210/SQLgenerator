"""CPU-only 200-label semantic audit of the checkpoint's actual Qwen SQL pool."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import random
import time
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image

app=modal.App('sqlgen-qwen-sft-label-semantic-audit')
volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
image=mysql_image.add_local_python_source('RL','SFT')
BUNDLE=Path('/vol/sft/sft-prep-20261206-v1')
RELEASE=BUNDLE/'qwen_teacher/qwen-coder7b-full-c200-plus-zero-v2/tokenized'
HIGH=BUNDLE/'qwen_teacher/qwen-coder7b-full-c200/audits/high-train-7d023470df64d55b/summary.json'
OUT=Path('/vol/sft/analysis/qwen-training-label-jev200-20261228-v1')


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def sample_rows(manifest,allowed_high):
    """Uniformly sample50 eligible rows per budget; keep source IDs disjoint.

    Read candidate source IDs before fetching token arrays. Only selected
    training shards are checksum-verified; historical full-release checks are
    reused through the checkpoint's manifest identity.
    """
    import pyarrow.parquet as pq
    rng=random.Random(317);seen=set();selected=[];source_files={}
    for budget in ('zero','low','medium','high'):
        files=manifest['buckets']['sql/train/'+budget]['files']
        if budget=='high':
            wanted=set(rng.sample(sorted(allowed_high-seen),50))
            positions={}
            for name in files:
                ids=pq.read_table(RELEASE/name,columns=['source_id'])['source_id'].to_pylist()
                picks=[i for i,sid in enumerate(ids) if str(sid) in wanted]
                if picks:positions[name]=picks
        else:
            total=sum(manifest['files'][name]['rows'] for name in files)
            picks=sorted(rng.sample(range(total),min(total,65)));positions={};offset=0
            for name in files:
                size=manifest['files'][name]['rows'];local=[i-offset for i in picks if offset<=i<offset+size]
                if local:positions[name]=local
                offset+=size
        found=[]
        for name,indices in positions.items():
            path=RELEASE/name;actual=digest(path)
            if actual!=manifest['files'][name]['sha256']:raise ValueError('Selected Qwen shard checksum mismatch')
            source_files[name]=actual
            table=pq.read_table(path,columns=['example_id','source_id','input_ids','assistant_spans','budget'])
            for i in indices:
                row=table.slice(i,1).to_pylist()[0]
                if str(row['source_id']) not in seen and len(found)<50:
                    found.append(dict(row,source_file=name));seen.add(str(row['source_id']))
        if len(found)!=50:raise ValueError('Cannot select50 distinct-source '+budget+' labels')
        selected.extend(found)
    return selected,source_files


@app.function(image=image,volumes={'/vol':volume},secrets=[modal.Secret.from_name('typesafe-jev')],
              cpu=4,memory=8192,timeout=900,scaledown_window=2)
def audit():
    """Judge actual final SQL against its saved training question/schema.

    Teacher reasoning is preserved for inspection but is not given to JEV as
    evidence. The original Gretel SQL is not used as the semantic authority.
    No model inference, regeneration, MySQL execution or training is launched.
    """
    import pyarrow.parquet as pq
    import sqlglot
    from tokenizers import Tokenizer
    from data.ingest_mysql_benchmarks import statements
    from sqlglot import exp
    from SFT.distillation.off_policy_kd.filtering import selected_high_ids
    from RL.verifier.policy import extract_sql
    from RL.gretel_rl_final.validation import _judge
    from RL.data_preparation import jev_audit
    started=time.time();volume.reload();OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'summary.json').exists():return json.loads((OUT/'summary.json').read_text())
    manifest=json.loads((RELEASE/'manifest.json').read_text())
    config=json.loads(Path('/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/config.json').read_text())
    if digest(RELEASE/'manifest.json')!=config['sql_manifest']:raise ValueError('Not the checkpoint training release')
    high,evidence=selected_high_ids(HIGH)
    if len(high)!=7454:raise ValueError('Unexpected filtered high-training pool')
    tokenizer=Tokenizer.from_file(str(BUNDLE/'tokenizer/tokenizer.json'))
    raw={str(r['id']):r for r in pq.read_table(BUNDLE/'prepared/mysql-candidates.parquet',columns=['id','sql_context']).to_pylist()}
    if (OUT/'panel.json').exists():
        panel=json.loads((OUT/'panel.json').read_text());selection=json.loads((OUT/'selection.json').read_text())
    else:
        rows,files=sample_rows(manifest,high);panel=[]
        for row in rows:
            ids=row['input_ids'];spans=row['assistant_spans']
            if len(spans)!=1 or spans[0]['stop']!=len(ids) or ids[-1]!=manifest['eos_token_id']:
                raise ValueError('Unexpected saved assistant boundary')
            start=spans[0]['start'];prompt=tokenizer.decode(ids[:start],skip_special_tokens=False)
            response=tokenizer.decode(ids[start:-1],skip_special_tokens=False)
            if not prompt.startswith('User:\n') or not prompt.endswith('\n\nAssistant:\n'):
                raise ValueError('Unexpected exact SFT role encoding')
            user=prompt[len('User:\n'):-len('\n\nAssistant:\n')]
            rest=user.split('\n\nSchema:\n',1)[1];schema,question=rest.rsplit('\n\nQuestion:\n',1)
            query,_=extract_sql(response);source_id=str(row['source_id'])
            context=raw[source_id]['sql_context']
            inserts=[s for s in statements(context) if isinstance(sqlglot.parse_one(s,read='mysql'),exp.Insert)]
            try:sqlglot.parse_one(query,read='mysql');parseable=True
            except Exception:parseable=False
            panel.append(dict(example_id='qwen-label-audit:'+row['example_id'],source_id=source_id,
                source='qwen_generated_sft',budget=row['budget'],question=question,mysql_schema=schema,
                reference_sql=query,fixture_inserts=inserts,assistant_response=response,
                prompt_ids=ids[:start],response_ids=ids[start:],source_file=row['source_file'],parseable=parseable))
        selection=dict(release=str(RELEASE),release_manifest_sha256=digest(RELEASE/'manifest.json'),
            checkpoint=config.get('run_id','qwen-filtered-high-token-share-8m-20261215-v1'),
            high_filter=evidence,selected_shard_sha256=files,seed=317,
            policy='50 per TRAIN budget, distinct source IDs, high restricted to7454 admitted rows; saved targets only')
        write(OUT/'panel.json',panel);write(OUT/'selection.json',selection);volume.commit()
    cache_roots=sorted(OUT.parent.glob('*/gretel_final_validation/jev/cases'))
    cache_roots+=sorted(Path('/vol/rl_data').glob('*/gretel_final_validation/jev/cases'))
    cache_roots+=sorted(Path('/vol/rl_data').glob('*/audit/jev*/cases'))
    output=[];deadline=time.time()+420
    # Bound concurrency exactly as the previous raw-Gretel audit for comparable
    # routing. Per-request hashes retain full state/model/rubric identity.
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(_judge,row,OUT,deadline,cache_roots):row for row in panel}
        for future in as_completed(futures):
            row=futures[future]
            try:result=future.result()
            except Exception as exc:result=dict(status='unavailable',decision='needs_review',error_type=type(exc).__name__)
            output.append(dict(result,example_id=row['example_id'],source_id=row['source_id'],budget=row['budget']))
            if len(output)%20==0:volume.commit();print(f'Qwen label audit {len(output)}/200',flush=True)
    output.sort(key=lambda r:r['example_id'])
    def stats(rows):
        reviewed=[r for r in rows if 'response' in r]
        return dict(total=len(rows),reviewed=len(reviewed),unavailable=len(rows)-len(reviewed),
            decisions=dict(Counter(r['decision'] for r in reviewed)),
            all_six_aspects_correct=sum(all(a['choice']=='correct' for a in r['response']['answers'].values()) for r in reviewed),
            aspects={k:dict(Counter(r['response']['answers'][k]['choice'] for r in reviewed)) for k in jev_audit.ASPECTS},
            reused=sum(r.get('reused',False) for r in reviewed),
            reported_usage=[r['response'].get('usage',{}) for r in reviewed])
    summary=dict(selection=selection,overall=stats(output),
        by_budget={b:stats([r for r in output if r['budget']==b]) for b in ('zero','low','medium','high')},
        parseable=sum(r['parseable'] for r in panel),seconds=time.time()-started,
        scope='Correctness of actual Qwen-generated SFT SQL labels; not new RL examples or raw Gretel targets.',
        reasoning_correctness_audited=False,no_training_or_dataset_changes=True,
        limitation='Balanced200 training-label sample; not token-weighted, independent judge decisions are fallible and not calibrated probabilities.')
    write(OUT/'results.json',output);write(OUT/'summary.json',summary);volume.commit()
    # Keep API usage records in artifacts, while console output stays concise.
    printable=json.loads(json.dumps(summary))
    for r in [printable['overall'],*printable['by_budget'].values()]:r.pop('reported_usage',None)
    print(json.dumps(printable,indent=2),flush=True);return printable


@app.local_entrypoint()
def main():audit.remote()
