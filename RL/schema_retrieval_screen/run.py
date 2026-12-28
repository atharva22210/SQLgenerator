"""Oracle versus label-free BM25 table retrieval on the identical frozen 50 IDs."""
import json
from collections import Counter
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image
from .schema import SOURCE,OUT,TOKENIZER,CHECKPOINT,volume,write_json,verifier,documents,retrieve,render
from .inference import generate,app as gpu_app

app=modal.App('sqlgen-oracle-rag-screen50')
app.include(gpu_app)
image=mysql_image.add_local_python_source('RL','SFT','rag')


@app.function(image=image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=120,scaledown_window=2)
def prepare():
    from rag.common.prepare_data import gold_tables
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    from pretraining_experiments.sft_data_analysis.messages import format_messages
    from pretraining_experiments.sft_data_analysis.tokenize import prompt_ids
    volume.reload()
    if (OUT/'panel.json').exists():return 50
    tok=load_tokenizer(TOKENIZER);source=json.loads((SOURCE/'panel.json').read_text());panel=[]
    for row in source:
        if row['origin']!='rl':continue
        docs=documents(row['mysql_schema'])
        # Retrieval is completed before reading oracle reference labels.
        selected,trace=retrieve(docs,row['question'])
        gold={t.casefold() for t in gold_tables(row['reference_sql'])}
        oracle=[d for d in docs if d['table'].casefold() in gold]
        if not oracle or {d['table'].casefold() for d in oracle}!=gold:raise ValueError('Oracle table resolution failed')
        record=dict(row,retrieval=trace,oracle_tables=sorted(gold),
            retrieval_gold_table_coverage=len(gold & {d['table'].casefold() for d in selected})/len(gold),
            retrieval_all_gold_tables=gold<={d['table'].casefold() for d in selected})
        for arm,retained in [('oracle',oracle),('rag',selected),('unqualified_full',docs)]:
            schema=render(retained)
            # Assistant target is discarded; neither SQL nor literal results enter inputs.
            messages=format_messages(budget='zero',schema=schema,question=row['question'],reasoning='',answer='unused')
            record[arm+'_prompt_ids']=prompt_ids(tok,messages[:-1]);record[arm+'_schema']=schema
        panel.append(record)
    if len(panel)!=50:raise ValueError('Expected identical 50 RL tasks')
    write_json(OUT/'panel.json',panel);volume.commit()
    print(json.dumps(dict(tasks=50,oracle_diagnostic_only=True,retrieval='existing BM25 top2; no labels',
        full_gold_recall=sum(r['retrieval_all_gold_tables'] for r in panel),checkpoint=str(CHECKPOINT))),flush=True)
    return 50


@app.function(image=image,volumes={'/vol':volume},cpu=1,memory=1024,timeout=240,scaledown_window=2)
def warm():return verifier().coverage.remote()


@app.function(image=image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=180,scaledown_window=2)
def report():
    import sqlglot
    from RL.verifier.policy import extract_sql
    from RL.baseline_goldilocks.metrics import describe
    volume.reload();panel=json.loads((OUT/'panel.json').read_text());lookup={r['id']:r for r in panel}
    baseline=json.loads((SOURCE/'report.json').read_text());service=verifier();table=[];scored=[]
    for arm in ('oracle','rag','unqualified_full'):
        path=OUT/(arm+'-generations.json')
        if not path.exists():continue
        rows=json.loads(path.read_text())
        results=service.verify_batch.remote([dict(example_id=r['id'],rollout_id=arm+':'+r['id'],response=r['response']) for r in rows])
        for row,result in zip(rows,results,strict=True):
            row.update(result)
            try:q,_=extract_sql(row['response']);sqlglot.parse_one(q,read='mysql');row['parseable']=True
            except Exception:row['parseable']=False
            scored.append(row)
        table.append(dict(arm=arm,n=len(rows),parseable=sum(r['parseable'] for r in rows),
            correct=sum(r['reward']==1 for r in rows),unavailable=sum(r['reward'] is None for r in rows),
            truncated=sum(r['finish_reason']=='length' for r in rows),
            prompt_tokens=describe([len(lookup[r['id']][arm+'_prompt_ids']) for r in rows]),
            failure_reasons=dict(Counter(r['failure_reason'] or 'matched' for r in rows))))
        write_json(OUT/(arm+'-scored.json'),rows);volume.commit()
    result=dict(tasks=50,baseline_table=baseline['table'],table=table,
        full_gold_table_recall=sum(r['retrieval_all_gold_tables'] for r in panel),
        mean_gold_table_coverage=sum(r['retrieval_gold_table_coverage'] for r in panel)/50,
        retrieval_fallbacks=sum(r['retrieval']['fallback_full_schema'] for r in panel),
        substantially_restored=any(t['arm']=='rag' and t['correct']>=10 and t['unavailable']==0 for t in table),
        screen_threshold='At least10/50 native execution-correct; exploratory, not statistical proof',
        oracle_is_answer_informed_diagnostic=True,questions_references_dataset_weights_unchanged=True)
    write_json(OUT/'report.json',result);write_json(OUT/'scored.json',scored);volume.commit();print(json.dumps(result,indent=2),flush=True)
    return result


@app.local_entrypoint()
def main():
    prepare.remote();handle=warm.spawn();list(generate.map([0,1]));handle.get();report.remote()


@app.local_entrypoint()
def finish():report.remote()
