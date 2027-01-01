"""Orchestrate verified initial and refreshed GAW-PO training blocks."""

from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

import modal

from RL.baseline_goldilocks.common import volume,write_json
from RL.preference_sql.judge import ValidationJudge,app as validation_judge_app
from RL.verifier.launch import image
from .conditioned import app as conditioned_app,compare as conditional_compare
from .evaluate import app as eval_app,run as evaluate
from .mine import app as mining_app,mine
from .mining_judge import app as miner_judge_app,MiningJudge
from .pool import app as pool_app,add_mining,freeze,plan_block
from .settings import ARTIFACTS,CONFIG,OUTPUT
from .train import app as train_app,train_block

app=modal.App('sqlgen-gawpo-semi-online')
for component in (pool_app,mining_app,miner_judge_app,train_app,eval_app,validation_judge_app,conditioned_app):
    app.include(component)


@app.function(image=image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=300,block_network=True)
def prepare(block_index, refresh=''):
    """Select a deterministic, verified active set and freeze its complete answers."""
    from tokenizers import Tokenizer
    from RL.baseline_goldilocks.common import TOKENIZER
    from .token_tags import annotate

    volume.reload()
    name=f'{block_index:02}'
    path=OUTPUT/'blocks'/name/'selection.json'
    if path.is_file():
        raw=path.read_bytes()
        audit=json.loads(raw)['audit']
        if audit['block']!=block_index or audit.get('refresh_run','')!=refresh:
            raise ValueError('Existing active selection belongs to a different refresh')
        return dict(block=name,sha256=sha256(raw).hexdigest(),audit=audit)
    initial=json.loads((OUTPUT/'initial-selection.json').read_text())
    refresh_pairs=None
    if refresh:
        refresh_pairs,replay,_=add_mining([refresh],initial['audit']['candidate_sha256'])
        previous={r['example_id']:r for r in initial['replay']}
        previous.update(replay)
        initial['replay']=list(previous.values())
    pool=plan_block(initial,refresh_pairs,block_index,CONFIG['block'])
    tok=Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    pool['pairs']=[r if 'token_roles' in r else annotate(r,tok) for r in pool['pairs']]
    pool['audit']=dict(block=block_index,refresh_run=refresh,actual_families=dict(Counter(p['focus_family'] for p in pool['pairs'])),
                       sources=dict(Counter(p['sample_mode'] for p in pool['pairs'])),
                       positive_sources=dict(Counter(p['chosen_source'] for p in pool['pairs'])),
                       refreshed=sum(p['provenance']['policy_sha256']!=initial['pairs'][0]['provenance']['policy_sha256']
                                     for p in pool['pairs']))
    if path.exists() and json.loads(path.read_text())!=pool:
        raise ValueError('A different active selection is already frozen for this block')
    write_json(path,pool)
    volume.commit()
    return dict(block=name,sha256=sha256(path.read_bytes()).hexdigest(),audit=pool['audit'])


@app.function(image=image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=220,block_network=True)
def refresh_deck(number):
    """Sample a broad unrestricted deck with immutable initial positives."""
    volume.reload()
    initial=json.loads((OUTPUT/'initial-selection.json').read_text())
    groups=defaultdict(list)
    for row in initial['pairs']:
        groups[row['focus_family'],row['style'],row['budget']].append(row)
    rng=Random(CONFIG['seed']+1303*number)
    for g in groups.values():rng.shuffle(g)
    selected=[]
    while groups and len(selected)<480:
        for k in sorted(groups):
            selected.append(groups[k].pop())
            if not groups[k]:del groups[k]
            if len(selected)==480:break
    path=OUTPUT/'blocks'/f'refresh-{number:02}'/'selection.json'
    write_json(path,dict(pairs=selected))
    volume.commit()
    return [r['example_id'] for r in selected]


def volume_read(path):
    """Read one immutable artifact from the experiment volume."""
    remote=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
    return json.loads(b''.join(remote.read_file(str(OUTPUT.relative_to('/vol')/path))))


def evaluate_models(judge,verification,checkpoints,*,full=False):
    """Run matched end-to-end probes for each saved checkpoint."""
    jobs=[(judge.score,verification,ckpt,label,identity,full,lane,2)
          for ckpt,label,identity in checkpoints for lane in (0,1)]
    return list(evaluate.starmap(jobs,order_outputs=False))


def panel_scores(label,full):
    rows={}
    greedy={}
    for lane in range(2):
        base=f"validation/{'full' if full else 'sentinel'}/{label}/lane-{lane:02}"
        for r in volume_read(base+'/sampled.json'):
            rows[r['example'],r['budget']]=r
        for r in volume_read(base+'/greedy.json'):
            greedy[r['example'],r['budget']]=r['correct']
    return rows,greedy


def attach_metrics(label,full=False):
    """Measure real execution on common completed responses only."""
    from RL.baseline_goldilocks.metrics import pass_at_k

    baseline,base_g=panel_scores('step8',full)
    current,cur_g=panel_scores(label,full) if label!='step8' else (baseline,base_g)
    if baseline.keys()!=current.keys():
        raise ValueError('Evaluation prompts changed')
    tables={}
    for source in ('all','shop_sql','unused_filtered_gretel'):
        ids=[k for k,r in baseline.items() if source=='all' or r['source']==source]
        shared=[k for k in ids if all(len(x[k]['answers'])==8 and
                    all(a['reward'] in (0,1) for a in x[k]['answers']) for x in (baseline,current))]
        scores={}
        for name,model,greedy in (('step8',baseline,base_g),(label,current,cur_g)):
            answers=[a for k in shared for a in model[k]['answers']]
            hits=[sum(a['reward'] for a in model[k]['answers']) for k in shared]
            scores[name]=dict(greedy=mean(greedy[k] for k in ids if greedy[k] in (0,1)),
                              pass_at={str(j):mean(pass_at_k(c,8,j) for c in hits) for j in (1,4,8)},
                              parseable=mean(a['parseable'] is True for a in answers),
                              executable=mean(a.get('reason') in (None,'execution_result_mismatch') for a in answers),
                              formatted=mean(a['formatted'] for a in answers),
                              adherent=mean(a['adherent'] for a in answers),
                              truncation=mean(a['truncated'] for a in answers),
                              response_tokens=mean(a['response_tokens'] for a in answers))
        tables[source]=dict(groups=len(shared),planned=len(ids),scores=scores)
    root=ARTIFACTS/'metrics'
    root.mkdir(parents=True,exist_ok=True)
    (root/f"{'full' if full else 'sentinel'}-{label}.json").write_text(json.dumps(tables,indent=2)+'\n')
    return tables['all']


def degradation(history):
    """Stop for a large single collapse or repeated paired drops."""
    recent=[]
    for label,m in history:
        first,last=m['scores']['step8'],m['scores'][label]
        recent.append((last['parseable']-first['parseable'],
                       last['pass_at']['1']-first['pass_at']['1']))
    if len(recent)>=1 and min(recent[-1])<=-.10:
        return 'one check showed a decline of at least 10 points'
    if len(recent)>=2:
        if all(p<-.035 for p,_ in recent[-2:]):
            return 'SQL parseability declined on two consecutive checks'
        if all(a<-.035 for _,a in recent[-2:]):
            return 'unrestricted execution accuracy declined on two consecutive checks'
    return None


@app.local_entrypoint()
def main(stage: str='run', target: int=6000, runs: str='initial', blocks: int=4):
    """Freeze verified data, evaluate before updates, refresh after each block."""
    if stage not in ('baseline','full-baseline','freeze','run') or not 1<=blocks<=CONFIG['updates']//CONFIG['block']:
        raise ValueError('Unknown stage or optimization blocks outside the frozen schedule')
    if stage in ('freeze','run'):
        receipt=freeze.remote(runs.split(','),target)
        ARTIFACTS.mkdir(parents=True,exist_ok=True)
        (ARTIFACTS/'pool-summary.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('GAW_FROZEN',json.dumps(receipt),flush=True)
        if stage=='freeze':
            return
        focus=receipt['focus']
        if (receipt['pairs']<target*.95 or receipt['replay']<160 or
                any(focus.get(k,0)<400 for k in ('identifiers','expressions_aggregations_joins','predicate_values'))):
            print('GAW_DATA_GATE',json.dumps(dict(reason='Insufficient verified size, replay, or priority coverage',
                                                  pairs=receipt['pairs'],replay=receipt['replay'],focus=focus)),flush=True)
            return

    judge=ValidationJudge(scope='all')
    verification=judge.ready.remote()
    if stage=='full-baseline':
        evaluate_models(judge,verification,[(None,'step8',None)],full=True)
        base=attach_metrics('step8',full=True)
        print('GAW_FULL_BASELINE',json.dumps(base),flush=True)
        return
    evaluate_models(judge,verification,[(None,'step8',None)])
    base=attach_metrics('step8')
    print('GAW_BASELINE',json.dumps(base),flush=True)
    if stage=='baseline':
        return

    history=[]
    before=None
    identity=None
    refresh=''
    best=(-float('inf'),None,None)
    stop=None
    diagnostic_best=(-float('inf'),None,None)
    for i in range(blocks):
        start=i*CONFIG['block']
        if i:
            scope=refresh_deck.remote(i)
            folder=f'refresh-{i:02}'
            judges=[MiningJudge(lane=lane,lanes=4,fixed_round=folder) for lane in range(4)]
            ready=[j.ready.spawn() for j in judges]
            jobs=[mine.spawn(j.grade,r.get(),folder,lane,4,0,4,before,identity,scope)
                  for lane,(j,r) in enumerate(zip(judges,ready,strict=True))]
            print('GAW_REFRESH_CALLS',folder,[call.object_id for call in jobs],flush=True)
            results=[call.get() for call in jobs]
            print('GAW_REFRESH',folder,json.dumps(results),flush=True)
            refresh=folder
        try:
            selected=prepare.remote(i,refresh)
        except ValueError as exc:
            if i and ('fresh negatives' in str(exc) or 'fresh block' in str(exc)):
                stop=str(exc)
                print('GAW_EARLY_STOP',stop,flush=True)
                break
            raise
        print('GAW_BLOCK_SELECTION',json.dumps(selected),flush=True)
        training=train_block.remote(selected['block'],start,before,selected['sha256'])
        identity=training['identity']
        before=training['checkpoints'][-1]
        markers=[(path,Path(path).stem,identity) for path in training['checkpoints']]
        evaluate_models(judge,verification,markers)
        for path,label,_ in markers:
            score=attach_metrics(label)
            history.append((label,score))
            last=score['scores'][label]
            old=score['scores']['step8']
            print('GAW_METRICS',label,json.dumps(score),flush=True)
            if last['pass_at']['1']>diagnostic_best[0]:
                diagnostic_best=(last['pass_at']['1'],path,label)
            if (last['parseable']>=old['parseable']-.025 and last['pass_at']['1']>=old['pass_at']['1']
                    and last['pass_at']['1']>best[0]):
                best=(last['pass_at']['1'],path,label)
        stop=degradation(history)
        if stop:
            print('GAW_EARLY_STOP',stop,flush=True)
            break
    example=best if best[1] else diagnostic_best
    if example[1]:
        evaluate_models(judge,verification,[(None,'step8',None),(example[1],example[2],identity)],full=True)
        result=attach_metrics(example[2],full=True)
        print('GAW_FULL_RESULTS',example[2],json.dumps(result),flush=True)
        local=conditional_compare(judge,example[2],example[1],identity)
        print('GAW_CONDITIONAL',json.dumps(local),flush=True)
    receipt=dict(best_sentinel=best if best[1] else None,diagnostically_evaluated=example if example[1] else None,
                 history=history,stopped=stop)
    (ARTIFACTS/'trial-summary.json').write_text(json.dumps(receipt,indent=2)+'\n')
