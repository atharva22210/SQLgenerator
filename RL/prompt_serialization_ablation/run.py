"""Bounded paired evaluation; source datasets, queries and checkpoint stay intact."""
from collections import Counter
import hashlib
import json
import random
import time
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image
from .shared import OUT, ARCHIVE, DATA, CHECKPOINT, TOKENIZER, volume, write_json, verifier, render_pair
from .generate import generate, app as inference_app

app = modal.App('sqlgen-sft-serialization-paired50')
app.include(inference_app)
image = mysql_image.add_local_python_source('RL', 'SFT')


@app.function(image=image, volumes={'/vol':volume}, cpu=4, memory=8192, timeout=240, scaledown_window=2)
def prepare():
    """Select 50 distinct training tasks; preserve questions/references bytewise."""
    import sqlglot
    from sqlglot import exp
    from data.ingest_mysql_benchmarks import statements
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer, schema_only
    volume.reload()
    if (OUT/'metadata.json').exists():
        return json.loads((OUT/'metadata.json').read_text())
    tokenizer = load_tokenizer(TOKENIZER)
    service = verifier()
    ready = {r['example_id'] for r in service.availability.remote('train') if r['available']}
    records = [json.loads(line) for line in (DATA/'train.jsonl').read_text().splitlines()]
    # Prefer unused training examples to extend evidence beyond the earlier panel.
    previous = {r['example_id'] for r in json.loads((OUT.parent/'baseline-goldilocks-20261227-v1/panel.json').read_text())}
    rng = random.Random(428); chosen = []
    for difficulty, n in [('easy',28),('medium',15),('hard',7)]:
        pool = sorted([r for r in records if r['example_id'] in ready and r['example_id'] not in previous
                       and r['difficulty'] == difficulty and r.get('context_eligible', True)], key=lambda r:r['example_id'])
        chosen.extend(rng.sample(pool,n))
    panel = []
    for row in chosen:
        views = render_pair(row,tokenizer)
        if views['original_reconstructed_ids'] != row['prompt_ids']:
            raise ValueError('Existing RL prompt differs from the SFT role/message pipeline')
        panel.append(dict(id=row['example_id'],origin='rl',difficulty=row['difficulty'],source=row['source'],
            question=row['question'],reference_sql=row['reference_sql'],mysql_schema=row['mysql_schema'],
            sft_schema=views['sft_schema'],database_id=row.get('database_id'),
            original_prompt_ids=row['prompt_ids'],sft_prompt_ids=views['sft_prompt_ids'],
            content_sha256=hashlib.sha256((row['question']+'\0'+row['reference_sql']).encode()).hexdigest()))
    fixtures = json.loads((ARCHIVE/'fixtures.json').read_text()); prompts = json.loads((ARCHIVE/'prompts.json').read_text())
    candidates = [i for i,r in enumerate(fixtures) if r['kind']=='sql' and r['budget']=='zero']
    controls = []
    for i in rng.sample(candidates,10):
        original = fixtures[i]; text=tokenizer.decode(prompts[i],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        question=text.split('\n\nQuestion:\n',1)[1].removesuffix('\n\nAssistant:\n')
        context=original['context']; definitions=schema_only(context)
        inserts=[part for part in statements(context) if isinstance(sqlglot.parse_one(part,read='mysql'),exp.Insert)]
        dbs={t.db for n in sqlglot.parse(definitions,read='mysql') for t in n.find_all(exp.Table) if t.db}
        row=dict(example_id=f'archived-{i}',verifier_split='train',mysql_schema=definitions,
                 fixture_inserts=inserts,reference_sql=original['reference'],database_id=next(iter(dbs),'') or None,
                 question=question)
        views=render_pair(row,tokenizer);controls.append(row)
        panel.append(dict(id=row['example_id'],origin='archived_sft',question=question,
            reference_sql=row['reference_sql'],mysql_schema=definitions,sft_schema=views['sft_schema'],
            database_id=row['database_id'],original_prompt_ids=prompts[i],sft_prompt_ids=views['sft_prompt_ids']))
    if any(max(len(r['original_prompt_ids']),len(r['sft_prompt_ids']))>=4092 for r in panel):
        raise ValueError('A selected prompt exceeds the context guard')
    meta=dict(training_tasks=50,archived_controls=10,seed=428,checkpoint=str(CHECKPOINT),
        reference_queries_unchanged=True,dataset_modified=False,greedy=True,
        serializers=['analyze.schema_only','messages.sql_messages','tokenize.prompt_ids'],
        difficulty=dict(Counter(r['difficulty'] for r in panel if r['origin']=='rl')),
        sources=dict(Counter(r['source'] for r in panel if r['origin']=='rl')),
        identical_prompt_ids={o:sum(r['original_prompt_ids']==r['sft_prompt_ids'] for r in panel if r['origin']==o)
                              for o in ('rl','archived_sft')},schema_policy='Exact SFT serializer; all identifiers, qualifiers, types and relationships retained')
    write_json(OUT/'panel.json',panel);write_json(OUT/'control-fixtures.json',controls);write_json(OUT/'metadata.json',meta)
    volume.commit();print(json.dumps(meta),flush=True);return meta


def reference_diagnostics(row,sql):
    """Static name checks supplement native 1146/1054 errors on parseable SQL.

    Unparseable SQL gets unknown diagnostics, never a fabricated clean bill.
    Source database qualifiers are stripped only in a temporary checker AST.
    """
    import sqlglot
    from sqlglot import exp
    from sqlglot.optimizer.qualify import qualify
    from sqlglot.optimizer.scope import traverse_scope
    from RL.data_preparation.validation import schema_definitions,lower_identifiers
    result=dict(parseable=False,invalid_tables=None,column_resolution_error=None)
    try:tree=sqlglot.parse_one(sql,read='mysql')
    except Exception as exc:result['parse_error']=str(exc)[:250];return result
    if tree is None or not isinstance(tree,exp.Query):return result
    result['parseable']=True
    _,_,schema=schema_definitions(row['mysql_schema'],row.get('database_id'))
    result['invalid_tables']=sorted({source.name for scope in traverse_scope(tree) for source in scope.sources.values()
                                    if isinstance(source,exp.Table) and source.name.casefold() not in schema})
    lowered=lower_identifiers(tree)
    for node in list(lowered.find_all(exp.Table))+list(lowered.find_all(exp.Column)):node.set('db',None);node.set('catalog',None)
    try:qualify(lowered,dialect='mysql',schema=schema,identify=False,validate_qualify_columns=True,allow_partial_qualification=False)
    except Exception as exc:result['column_resolution_error']=str(exc)[:250]
    return result


@app.function(image=image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=240,scaledown_window=2)
def report():
    """Native RL rewards use the deployed server; archived fixtures use its code."""
    from RL.verifier.policy import extract_sql
    from RL.verifier.service import Verifier,Limits
    volume.reload();panel=json.loads((OUT/'panel.json').read_text());lookup={r['id']:r for r in panel}
    generated=[r for arm in ('original','sft') for r in json.loads((OUT/(arm+'-generations.json')).read_text())]
    service=verifier();scored=[]
    # Reuse the same read-only engine for archived fixtures, outside the frozen
    # dataset registry. No old dataset or deployed verifier capability is edited.
    controls=json.loads((OUT/'control-fixtures.json').read_text())
    control_engine=Verifier(controls,OUT/'control-reference-cache',Limits(max_rows=20000))
    try:
        for origin in ('rl','archived_sft'):
            selected=[r for r in generated if lookup[r['id']]['origin']==origin]
            items=[dict(example_id=r['id'],rollout_id=r['arm']+':'+r['id'],response=r['response']) for r in selected]
            rewards=service.verify_batch.remote(items,split='train') if origin=='rl' else control_engine.verify_batch(items)
            for row,reward in zip(selected,rewards,strict=True):
                row.update(reward)
                try:sql,_=extract_sql(row['response'])
                except Exception:sql=''
                row.update(reference_diagnostics(lookup[row['id']],sql));scored.append(row)
    finally:control_engine.close()
    table=[]
    for origin in ('rl','archived_sft'):
        for arm in ('original','sft'):
            rows=[r for r in scored if r['origin']==origin and r['arm']==arm]
            table.append(dict(origin=origin,arm=arm,n=len(rows),parseable=sum(r['parseable'] for r in rows),
                execution_correct=sum(r['reward']==1 for r in rows),unavailable=sum(r['reward'] is None for r in rows),
                native_invalid_table=sum(r['failure_reason'] in ('mysql_error_1146','mysql_error_1109') for r in rows),
                native_invalid_column=sum(r['failure_reason']=='mysql_error_1054' for r in rows),
                static_invalid_table=sum(bool(r['invalid_tables']) for r in rows),
                static_column_resolution_errors=sum(bool(r['column_resolution_error']) and not r['invalid_tables'] for r in rows),
                unparseable_name_checks_unknown=sum(not r['parseable'] for r in rows)))
    paired=[]
    for row in panel:
        a=next(r for r in scored if r['id']==row['id'] and r['arm']=='original')
        b=next(r for r in scored if r['id']==row['id'] and r['arm']=='sft')
        paired.append(dict(id=row['id'],origin=row['origin'],question=row['question'],reference_sql=row['reference_sql'],
            parse_before=a['parseable'],parse_after=b['parseable'],reward_before=a['reward'],reward_after=b['reward'],
            original_sql=a['extracted_sql'],sft_sql=b['extracted_sql'],original_reason=a['failure_reason'],sft_reason=b['failure_reason']))
    result=dict(metadata=json.loads((OUT/'metadata.json').read_text()),table=table,
        gains=sum(r['reward_before']==0 and r['reward_after']==1 for r in paired if r['origin']=='rl'),
        losses=sum(r['reward_before']==1 and r['reward_after']==0 for r in paired if r['origin']=='rl'),pairs=paired)
    write_json(OUT/'scored.json',scored);write_json(OUT/'report.json',result);volume.commit()
    print(json.dumps(result,indent=2),flush=True);return result


@app.local_entrypoint()
def main():
    prepare.remote();list(generate.map(['original','sft']));report.remote()


@app.local_entrypoint()
def finish():report.remote()
