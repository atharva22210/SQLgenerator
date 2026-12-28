"""CPU scoring with the unchanged deployed reward verifier and historical SFT judge."""
from collections import Counter
import json
import statistics
import time
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image
from .common import RUN,TOKENIZER,volume,write,verifier,digest

app=modal.App('sqlgen-sft3-scoring')
image=mysql_image.add_local_python_source('SFT','RL')


from SFT.target_domain_adaptation.evaluate import parseable, summarize_groups, score_archive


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
    if phase=='eval' and epoch%2:panel=[p for p in panel if p['arm']!='sampled']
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
            import hashlib
            cache=directory/('native-'+split+'-'+hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()+'.json')
            before=time.perf_counter()
            if cache.exists():results=json.loads(cache.read_text())
            else:
                results=service.verify_batch.remote(items,split=split);write(cache,results);volume.commit()
            latencies.append(time.perf_counter()-before)
            for (_,sample),item,result in zip(chunk,items,results,strict=True):
                if result['rollout_id']!=item['rollout_id']:raise ValueError('Verifier output order changed')
                sample.update(result)
    score_archive(groups,archive,directory,deadline)
    if phase=='eval':
        result=dict(epoch=epoch,greedy=summarize_groups([g for g in groups if g['origin']=='target' and g['arm']=='greedy']),
            sampled=summarize_groups([g for g in groups if g['origin']=='target' and g['arm']=='sampled']),
            archived={b:summarize_groups([g for g in groups if g['origin']=='archive' and g['budget']==b])
                      for b in ('zero','low','medium','high')})
        result['by_difficulty']={d:{arm:summarize_groups([g for g in groups if g['origin']=='target'
            and g['difficulty']==d and g['arm']==arm]) for arm in ('greedy','sampled')}
            for d in ('easy','medium')}
    else:
        result=dict(epoch=epoch,overall=summarize_groups(groups),by_difficulty={d:summarize_groups([g for g in groups if g['difficulty']==d])
                                                                                  for d in ('easy','medium')})
    from RL.baseline_goldilocks.metrics import describe
    result['runtime']=dict(generated_tokens=sum(b['generated_tokens'] for b in batches),
        active_generation_seconds=sum(b['generation_seconds'] for b in batches),verifier_batch_seconds=describe(latencies),
        gpu_allocations=[json.loads(p.read_text()) for p in directory.glob('shard-*/summary.json')])
    (directory/'rollouts.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in groups))
    write(directory/'metrics.json',result);volume.commit()
    print(json.dumps(dict(epoch=epoch,phase=phase,metrics=str(directory/'metrics.json'))),flush=True);return result
