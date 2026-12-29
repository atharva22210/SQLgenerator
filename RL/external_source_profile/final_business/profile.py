"""Freeze audited records, register frozen fixtures, and report bounded profiles."""

from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import time
import traceback

import modal

from RL.baseline_goldilocks.common import volume,write_json
from RL.baseline_goldilocks.metrics import describe
from RL.external_source_profile.run import INPUT,cpu_image
from RL.external_source_profile.scoring import parseable,summarize_profiles

from .export import PROFILE_SHARDS,freeze,frozen_rows
from .gpu import app as gpu_app,generate
from .prepare import BUDGETS,ROOT
from .launch import SHARDS

app=modal.App('sqlgen-final-business-profile')
app.include(gpu_app)


@app.function(image=cpu_image,volumes={'/vol':volume},cpu=.25,memory=1024,
              timeout=1060,scaledown_window=2)
def wait_for_screening(cutoff: float):
    """Overlap screen orchestration with launching the inference app."""
    while True:
        volume.reload()
        queue = ROOT/'screening-queue.json'
        completed = sorted((ROOT/'screen').glob('*/summary.json'))
        proven = queue.exists() and json.loads(queue.read_text())['coverage_complete']
        if proven and len(completed)>=SHARDS:
            return len(completed)
        if time.time()>=cutoff:
            return len(completed) if proven else 0
        time.sleep(12)


@app.function(image=cpu_image,volumes={'/vol':volume},cpu=4,memory=12000,timeout=300,scaledown_window=2)
def freeze_records(minimum_shards: int):
    """Freeze only completed, verified rows and the exact tokenizer variants."""
    volume.reload()
    done=list((ROOT/'screen').glob('*/summary.json'))
    if len(done)<minimum_shards:
        raise ValueError(f'Only {len(done)} screening shards completed')
    result=freeze(INPUT)
    volume.commit()
    print(json.dumps(dict(screening_shards_completed=len(done),**result)),flush=True)
    return result


def parser_crash(error):
    """Recognize the two observed SQLGlot errors and let unrelated failures propagate."""
    if isinstance(error, AttributeError):
        return str(error) == "'NoneType' object has no attribute 'error_messages'"
    return isinstance(error, RecursionError) and any(
        frame.f_globals.get('__name__', '').startswith('sqlglot.')
        for frame, _ in traceback.walk_tb(error.__traceback__)
    )


def guarded_batch(verifier, items, split, *, trace_retries=False):
    """On the observed parser exception, retry through the same guard serially.

    With trace_retries, mark all answers replayed by the fallback so callers
    can distinguish one parser crash from the number of repeated verifications.
    Individual persistent parser failures produce unavailable rewards. No
    query skips the original parser, SQL policy, or scoped MySQL privileges.
    """
    try:
        return verifier.verify_batch(items,split=split)
    except (AttributeError, RecursionError) as error:
        if not parser_crash(error):
            raise
    results=[]
    for item in items:
        try:
            results.append(verifier.verify_one(item,split))
        except (AttributeError, RecursionError) as error:
            if not parser_crash(error):
                raise
            results.append(dict(example_id=item['example_id'],rollout_id=item['rollout_id'],
                                reward=None, execution_status='unavailable',
                                failure_reason='sql_parser_internal_error'))
        if trace_retries:
            results[-1]['parser_replay'] = True
    return results


@app.function(image=cpu_image,volumes={'/vol':volume},cpu=1,memory=2048,timeout=80,scaledown_window=2)
def missing_scoring():
    volume.reload()
    return [i for i in range(PROFILE_SHARDS)
            if list((ROOT/'generation'/f'{i:02}').glob('batch-*.json'))
            and not (ROOT/'scored'/f'{i:02}.json').exists()]


@app.function(image=cpu_image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=400,
              max_containers=12,scaledown_window=2)
def score_shard(shard: int):
    """Register this shard's supplied fixtures through the shared native verifier."""
    from RL.verifier.service import Limits,Verifier

    volume.reload()
    output=ROOT/'scored'/f'{shard:02}.json'
    batches=sorted((ROOT/'generation'/f'{shard:02}').glob('batch-*.json'))
    if output.exists():
        return dict(shard=shard,scored=len(json.loads(output.read_text())),reused=True)
    groups=[group for path in batches for group in json.loads(path.read_text())]
    if not groups:
        return dict(shard=shard,scored=0)
    ids={g['example_id'] for g in groups}
    rows=list(frozen_rows(ids))
    if {r['example_id'] for r in rows}!=ids:
        raise ValueError('Profile included unknown fixture identities')
    verifier=Verifier(rows,ROOT/'frozen/reference-cache',Limits(workers=8,max_rows=20000))
    try:
        for split in ('train','validation'):
            pairs=[(g['example_id'],r) for g in groups if g['split']==split for r in (g['greedy'],*g['samples'])]
            for offset in range(0,len(pairs),120):
                batch=pairs[offset:offset+120]
                results=guarded_batch(verifier,[dict(example_id=eid,rollout_id=str(offset+i),
                    response=r['response']) for i,(eid,r) in enumerate(batch)],split)
                for i,((eid,row),judgment) in enumerate(zip(batch,results,strict=True)):
                    if (judgment['example_id'],judgment['rollout_id'])!=(eid,str(offset+i)):
                        raise ValueError('Verifier changed response order')
                    try:
                        parsed = parseable(row['response'])
                    except (AttributeError, RecursionError) as error:
                        if not parser_crash(error):
                            raise
                        parsed = False
                        row['parseability_status'] = 'parser_unavailable'
                    row.update(judgment,parseable=parsed)
    finally:
        verifier.close()
    write_json(output,groups)
    volume.commit()
    result=dict(shard=shard,scored=len(groups),typed_cache=verifier.stats)
    print(json.dumps(result),flush=True)
    return result


def metrics(groups):
    """Keep reward denominators, formatting parse, reasoning and truncation separate."""
    report=summarize_profiles(groups)
    for name,rows in [('sampled',[r for g in groups for r in g['samples']]),
                      ('greedy',[g['greedy'] for g in groups])]:
        report[name]=dict(response_tokens=describe([r['response_tokens'] for r in rows]),
                          reasoning_tokens=describe([r['reasoning_tokens'] for r in rows]),
                          truncated=sum(r['truncated'] for r in rows),
                          truncation_rate=sum(r['truncated'] for r in rows)/len(rows) if rows else None,
                          unavailable_reasons=dict(Counter(r['failure_reason'] for r in rows if r['reward'] is None)))
    report['constant_groups']=report['all_correct_groups']+report['all_incorrect_groups']
    return report


@app.function(image=cpu_image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=160,scaledown_window=2)
def report(recover: bool = False):
    """Publish profiles by split, source and budget, with honest incomplete counts."""
    volume.reload()
    grouped=defaultdict(list)
    all_groups=[]
    wrong_value_errors=0
    for path in sorted((ROOT/'scored').glob('*.json')):
        for row in json.loads(path.read_text()):
            if recover:
                for response in (row['greedy'], *row['samples']):
                    # MySQL 1525 came from an attempted generated query. It is
                    # ER_WRONG_VALUE, a query failure. Keep raw scoring evidence
                    # intact and apply the correction in the aggregate only.
                    if (response['reward'] is None and response.get('extracted_sql')
                            and response['failure_reason'] == 'mysql_unavailable_1525'):
                        response.update(reward=0, execution_status='invalid',
                                        failure_reason='mysql_error_1525')
                        wrong_value_errors += 1
            all_groups.append(row)
            grouped[row['split'],row['budget'],'overall'].append(row)
            grouped[row['split'],row['budget'],row['source']].append(row)
    identities={(g['split'],g['occurrence'],g['budget']) for g in all_groups}
    if len(identities)!=len(all_groups):
        raise ValueError('Repeated scored group identity')
    plan=[json.loads(line) for file in sorted((ROOT/'profile-panels').glob('*.jsonl')) for line in file.read_text().splitlines()]
    planned=Counter((row['split'],source) for row in plan for source in ('overall',row['source']))
    output={}
    baseline={}
    for split in ('train','validation'):
        output[split]={}
        baseline[split]={}
        for budget in BUDGETS:
            block={source:dict(metrics(grouped[split,budget,source]),planned_groups=n)
                   for (part,source),n in planned.items() if part==split}
            output[split][budget]=block
            baseline[split][budget]={source:dict(planned_groups=stats['planned_groups'],
                greedy_accuracy=stats['greedy_accuracy'],greedy_scored=stats['greedy_scored'],
                greedy_parseability=stats['greedy_parseability'],**stats['greedy']) for source,stats in block.items()}
    summary=dict(planned_groups=4*len(plan), scored_groups=len(all_groups),
                 evaluation_complete=len(all_groups)==4*len(plan),eight_rollouts=True,
                 temperature=1,profiles=output)
    if recover:
        summary['mysql_wrong_value_reclassified'] = wrong_value_errors
        previous = ROOT/'reports-before-finch-scoring-recovery'
        previous.mkdir(exist_ok=True)
        for name in ('goldilocks-metrics.json', 'baseline-metrics.json'):
            source = ROOT/'frozen'/name
            if source.is_file() and not (previous/name).exists():
                shutil.copyfile(source, previous/name)
    write_json(ROOT/'frozen/goldilocks-metrics.json',summary)
    write_json(ROOT/'frozen/baseline-metrics.json',baseline)
    volume.commit()
    concise={split:{budget:{source:{k:r[k] for k in ('planned_groups','scored_groups',
        'greedy_accuracy','pass_at_k','mixed_groups','mixed_reward_percentage','constant_groups',
        'parseability')} for source,r in block.items()} for budget,block in budgets.items()}
        for split,budgets in output.items()}
    print(json.dumps(dict(planned=summary['planned_groups'],scored=summary['scored_groups'],
                          tables=concise)),flush=True)
    return summary


@app.local_entrypoint()
def main(deadline: float, minimum_shards: int=SHARDS, report_only: bool=False,
         wait_screen: bool=False, recover_scores: bool=False):
    """Run on the frozen data without training or adjusting its composition."""
    if report_only:
        report.remote()
        return
    if recover_scores:
        retries={i:score_shard.spawn(i) for i in missing_scoring.remote()}
        for i,call in retries.items():
            try:
                call.get(timeout=max(1,deadline-45-time.time()))
            except Exception as error:
                print(f'Scoring retry {i}: {type(error).__name__}: {error}',flush=True)
        report.spawn(True).get(timeout=max(1,deadline-time.time()))
        return
    if wait_screen:
        available = wait_for_screening.remote(deadline-1080)
        if available < minimum_shards:
            if not available:
                raise TimeoutError('No completed screening artifacts before profiling cutoff')
            print(f'Freezing evidence from {available}/{SHARDS} completed screening shards.',flush=True)
            minimum_shards = available
    freeze_records.remote(minimum_shards)
    calls={shard:generate.spawn(shard,deadline-180) for shard in range(PROFILE_SHARDS)}
    def finish(item):
        shard,call=item
        try:
            call.get(timeout=max(1,deadline-170-time.time()))
        except Exception as error:
            print(f'Generation shard {shard}: {type(error).__name__}; checking saved batches',flush=True)
        try:
            return score_shard.spawn(shard).get(timeout=max(1,deadline-45-time.time()))
        except Exception as error:
            print(f'Scoring shard {shard}: {type(error).__name__}: {error}',flush=True)
    with ThreadPoolExecutor(max_workers=PROFILE_SHARDS) as pool:
        list(pool.map(finish,calls.items()))
    report.spawn().get(timeout=max(1,deadline-time.time()))
