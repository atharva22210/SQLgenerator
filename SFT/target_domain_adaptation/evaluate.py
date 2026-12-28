"""CPU scoring with the unchanged deployed reward verifier and historical SFT judge."""
from collections import Counter
import json
import statistics
import time
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image
from .common import RUN,ARCHIVE,TOKENIZER,volume,write,verifier,digest

app=modal.App('sqlgen-sft2-scoring')
image=mysql_image.add_local_python_source('SFT','RL')


def parseable(text):
    """Exactly one query AST; syntax validity is independent of correctness."""
    import sqlglot
    from sqlglot import exp
    from RL.verifier.policy import extract_sql
    try:
        query,_=extract_sql(text);nodes=sqlglot.parse(query,read='mysql')
        return len(nodes)==1 and isinstance(nodes[0],exp.Query)
    except Exception:return False


def summarize_groups(groups):
    """Keep unavailable rewards distinct from model mistakes, including pass@k."""
    from RL.baseline_goldilocks.metrics import describe,pass_at_k
    flat=[r for g in groups for r in g['rollouts']]
    scored=[r for r in flat if r.get('reward') in (0,1)]
    eight=[g for g in groups if len(g['rollouts'])==8 and all(r.get('reward') in (0,1) for r in g['rollouts'])]
    counts=[sum(r['reward'] for r in g['rollouts']) for g in eight]
    return dict(groups=len(groups),rollouts=len(flat),scored_rollouts=len(scored),unavailable=len(flat)-len(scored),
        execution_accuracy=sum(r['reward'] for r in scored)/len(scored) if scored else None,
        parseability=sum(r['parseable'] for r in flat)/len(flat) if flat else None,
        format_adherence=sum(r['format_adherent'] for r in flat)/len(flat) if flat else None,
        length_adherence=sum(r['length_adherent'] for r in flat)/len(flat) if flat else None,
        response_tokens=describe([len(r['token_ids']) for r in flat]),
        reasoning_tokens=describe([r['thinking_tokens'] for r in flat if r['thinking_tokens'] is not None]),
        truncation_rate=sum(r['truncated'] for r in flat)/len(flat) if flat else None,
        schema_grounding_errors=dict(invalid_table=sum(r.get('failure_reason') in ('mysql_error_1146','mysql_error_1109') for r in flat),
            invalid_column=sum(r.get('failure_reason')=='mysql_error_1054' for r in flat),
            static_checks_unknown_for_unparseable=sum(not r['parseable'] for r in flat)),
        failure_reasons=dict(Counter(r.get('failure_reason','unknown') for r in flat)),
        eight_sample_groups=len(eight),correct_histogram={str(i):counts.count(i) for i in range(9)},
        mixed_reward_percent=100*sum(0<c<8 for c in counts)/len(counts) if counts else None,
        pass_at_k={str(k):statistics.mean(pass_at_k(c,8,k) for c in counts) if counts else None for k in (1,4,8)})


def score_archive(groups,fixtures,directory,deadline):
    """Use historical row/order equality, privileges and SQL mode verbatim.

    This benchmark comparator differs from the stricter RL verifier and its
    percentages are reported in a separate table. Cached completed chunks resume.
    """
    import os
    import pymysql
    from unittest.mock import patch
    from pretraining_experiments.mysql_sft_pilot.judge import judge_rows
    from SFT.sequential_behavioral_forgetting.mysql_runtime import isolated_mysql_server
    selected=[g for g in groups if g['origin']=='archive']
    if not selected:return
    def connect(role):
        connection=pymysql.connect(user='root' if role=='admin' else 'valreader',unix_socket=socket,autocommit=True)
        with connection.cursor() as cursor:cursor.execute('SET SESSION max_execution_time=5000')
        return connection
    with isolated_mysql_server() as (_,socket):
        admin=None
        for _ in range(120):
            try:admin=connect('admin');break
            except pymysql.Error:time.sleep(.25)
        if admin is None:raise RuntimeError('Historical MySQL startup failed')
        with admin.cursor() as cursor:cursor.execute("CREATE USER 'valreader'@'%'")
        admin.close();os.environ['MYSQL_EVAL_USER']='valreader'
        for start in range(0,len(selected),32):
            if time.time()>deadline-20:raise TimeoutError('Historical evaluation deadline')
            chunk=selected[start:start+32];path=directory/f'archive-scores-{start}.json'
            if path.exists():scored=json.loads(path.read_text())
            else:
                pairs=[(fixtures[g['archive_index']],g['rollouts'][0]) for g in chunk]
                with patch('data.ingest_mysql_benchmarks.connect',connect):
                    scored=judge_rows([r for r,_ in pairs],[dict(index=r['index'],generated_sql=s['generated_sql']) for r,s in pairs])
                write(path,scored);volume.commit()
            for group,result in zip(chunk,scored,strict=True):
                group['rollouts'][0].update(reward=int(result['correct']),historical_execution=result,
                    failure_reason='matched' if result['correct'] else str(result.get('error') or 'execution_result_mismatch'))


@app.function(image=image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=900,scaledown_window=2)
def score(epoch:int,phase:str,deadline:float):
    """Score all eligible saved groups; no data screening or label rewriting."""
    from tokenizers import Tokenizer
    from SFT.sql_finetuning.qwen_sft.completion import score_completion
    volume.reload();directory=RUN/f'evaluation-{epoch}'/phase
    if (directory/'metrics.json').exists():return json.loads((directory/'metrics.json').read_text())
    panel=json.loads((RUN/(phase+'-panel.json')).read_text())
    batches=[json.loads(p.read_text()) for p in sorted(directory.glob('shard-*/batch-*.json'))]
    groups=[g for b in batches for g in b['groups']]
    if phase=='eval' and epoch==0:
        # Reuse all1,752 baseline stochastic validation draws only when model,
        # dataset, prompts and every material sampling parameter match.
        from RL.baseline_goldilocks.common import RUN as previous
        metadata=json.loads((previous/'preparation.json').read_text())
        manifest=json.loads((RUN/'manifest.json').read_text())
        if metadata['checkpoint_sha256']!=manifest['checkpoint_sha256'] or metadata['dataset_sha256']!=manifest['dataset_sha256']:
            raise ValueError('Baseline stochastic artifacts do not match checkpoint/dataset')
        settings=metadata['settings']
        if any(settings[k]!=v for k,v in dict(n=8,temperature=1.,top_p=1.,top_k=-1,max_new_tokens=1536).items()):
            raise ValueError('Baseline sampling settings differ')
        old=[json.loads(s) for s in (previous/'rollouts.jsonl').read_text().splitlines() if s.strip()]
        old={r['example_id']:r for r in old if r['split']=='validation'}
        for row in panel:
            if row['arm']!='sampled':continue
            prior=old[row['example_id']]
            if prior['prompt_ids']!=row['prompt_ids']:raise ValueError('Baseline prompt mismatch')
            groups.append(dict(row,rollouts=prior['rollouts'],reused_baseline=True))
    expected={r['group_id'] for r in panel}
    if len(groups)!=len(expected) or {g['group_id'] for g in groups}!=expected:raise ValueError('Inference panel incomplete')
    groups.sort(key=lambda r:r['group_id'])
    raw=Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    class Encoder:
        def encode(self,text,add_special_tokens=False):return raw.encode(text,add_special_tokens=add_special_tokens).ids
    archive=json.loads((RUN/'archived-panel.json').read_text())
    for group in groups:
        caps=archive[group['archive_index']]['caps'] if group['origin']=='archive' else dict(zero=0)
        for rollout in group['rollouts']:
            metrics=score_completion(rollout['response'],group['budget'],'sql',
                'eos' if rollout['finish_reason']=='stop' else 'length',Encoder(),budget_caps=caps)
            rollout.update(metrics,parseable=parseable(rollout['response']))
    service=verifier();latencies=[]
    for split in ('validation','train'):
        pending=[(g,s) for g in groups if g['split']==split and not g.get('reused_baseline') for s in g['rollouts']]
        for start in range(0,len(pending),128):
            if time.time()>deadline-15:raise TimeoutError('Native evaluation deadline')
            chunk=pending[start:start+128]
            items=[dict(example_id=g['example_id'],rollout_id=s['rollout_id'],response=s['response']) for g,s in chunk]
            before=time.perf_counter();results=service.verify_batch.remote(items,split=split);latencies.append(time.perf_counter()-before)
            for (_,sample),item,result in zip(chunk,items,results,strict=True):
                if result['rollout_id']!=item['rollout_id']:raise ValueError('Verifier output order changed')
                sample.update(result)
    score_archive(groups,archive,directory,deadline)
    if phase=='eval':
        result=dict(epoch=epoch,greedy=summarize_groups([g for g in groups if g['origin']=='target' and g['arm']=='greedy']),
            sampled=summarize_groups([g for g in groups if g['origin']=='target' and g['arm']=='sampled']),
            archived={b:summarize_groups([g for g in groups if g['origin']=='archive' and g['budget']==b])
                      for b in ('zero','low','medium','high')})
    else:
        result=dict(epoch=epoch,overall=summarize_groups(groups),by_difficulty={d:summarize_groups([g for g in groups if g['difficulty']==d])
                                                                                  for d in ('easy','medium','hard')})
    from RL.baseline_goldilocks.metrics import describe
    result['runtime']=dict(generated_tokens=sum(b['generated_tokens'] for b in batches),
        active_generation_seconds=sum(b['generation_seconds'] for b in batches),verifier_batch_seconds=describe(latencies),
        gpu_allocations=[json.loads(p.read_text()) for p in directory.glob('shard-*/summary.json')])
    (directory/'rollouts.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in groups))
    write(directory/'metrics.json',result);volume.commit()
    print(json.dumps(result,indent=2),flush=True);return result
