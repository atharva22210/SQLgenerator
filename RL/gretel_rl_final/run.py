"""Pilot-gated preparation with absolute deadlines and partial-result freezing."""
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image
from RL.baseline_goldilocks.common import volume
from .profile_gpu import generate,app as profile_app

app=modal.App('sqlgen-gretel-final-preparation')
app.include(profile_app)
image=mysql_image.add_local_python_source('RL','SFT')
ROOT=Path('/vol/rl_data/gretel-rl-20261228-v1')
DEADLINE=datetime(2026,12,27,21,44,0,tzinfo=timezone.utc).timestamp()
historical=modal.Volume.from_name('sqlgen-data',environment_name='main')
posttrain=modal.Volume.from_name('post-train-data',environment_name='main')


def read(path):return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


@app.function(image=image,volumes={'/vol':volume,'/historical':historical,'/posttrain':posttrain},
              cpu=4,memory=8192,timeout=300,scaledown_window=2)
def prepare():
    from .selection import prepare as select
    volume.reload();os.environ['RL_GRETEL_AUDIT_CACHE']=str(ROOT/'audit-cache')
    if (ROOT/'pilot.jsonl').exists():return dict(reused=True,pilot=len(read(ROOT/'pilot.jsonl')))
    result=select(ROOT,min(DEADLINE-600,time.time()+290));volume.commit();print(json.dumps(result),flush=True);return result


@app.function(image=image,volumes={'/vol':volume},secrets=[modal.Secret.from_name('typesafe-jev')],
              cpu=4,memory=8192,timeout=480,max_containers=8,scaledown_window=2)
def validate(phase,shard=0):
    from .validation import validate_records
    volume.reload()
    records=read(ROOT/('pilot.jsonl' if phase=='pilot' else 'candidates.jsonl'))
    if phase!='pilot':records=records[200:][shard::8][:300]
    cutoff=min(DEADLINE-260,time.time()+240) if phase=='pilot' else DEADLINE-180
    result=validate_records(ROOT,records,cutoff,volume.commit,phase=phase,shard=shard)
    print(json.dumps(result['report']),flush=True);return result['report']


def accepted_records():
    accepted={}
    for path in sorted((ROOT/'gretel_final_validation').glob('*/accepted.jsonl')):
        for row in read(path):accepted[row['example_id']]=row
    # A hard stop may prevent an aggregate accepted file; per-record completed
    # checks still permit freezing precisely those rows whose gates all passed.
    candidates={r['example_id']:r for r in read(ROOT/'candidates.jsonl')} if (ROOT/'candidates.jsonl').exists() else {}
    for path in (ROOT/'gretel_final_validation').glob('*/records/*.json'):
        result=json.loads(path.read_text());key=result['example_id']
        if result.get('accepted') and key in candidates and key not in accepted:
            row=dict(candidates[key]);row['final_validation']=dict(policy=result['policy'],
                jev_request_sha256=result['semantic']['request_sha256'],strength=result['native']['strength'])
            accepted[key]=row
    supplement=ROOT/'supplemental-overlap.json'
    excluded=set(json.loads(supplement.read_text()).get('excluded_example_ids',[])) if supplement.exists() else set()
    return [r for key,r in accepted.items() if key not in excluded]


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=4096,timeout=90,scaledown_window=2)
def prepare_profile(phase):
    from .selection import diverse_order
    volume.reload();rows=[r for r in accepted_records() if r['verifier_split']=='train']
    if phase!='pilot' and (ROOT/'profiles/pilot/panel.json').exists():
        previous={r['example_id'] for r in json.loads((ROOT/'profiles/pilot/panel.json').read_text())}
        rows=[r for r in rows if r['example_id'] not in previous]
    chosen=diverse_order(rows)[:64]
    for i,r in enumerate(chosen):r['profile_index']=i
    out=ROOT/'profiles'/phase;out.mkdir(parents=True,exist_ok=True)
    (out/'panel.json').write_text(json.dumps(chosen));volume.commit()
    print(json.dumps(dict(phase=phase,accepted_train=len(rows),selected=len(chosen))),flush=True)
    return len(chosen)


@app.function(image=image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=150,scaledown_window=2)
def score_profile(phase):
    from .validation import digest
    from RL.verifier.service import Verifier,Limits
    from RL.verifier.policy import extract_sql
    from RL.baseline_goldilocks.metrics import pass_at_k
    import sqlglot
    volume.reload();out=ROOT/'profiles'/phase;panel=json.loads((out/'panel.json').read_text())
    groups=[];gpu_seconds=0;tokens=0
    for path in sorted(out.glob('generations-*.json')):
        data=json.loads(path.read_text());groups.extend(data['groups']);gpu_seconds+=data['gpu_seconds'];tokens+=data['generated_tokens']
    engine=Verifier(panel,ROOT/'references',Limits(workers=8,max_rows=20000))
    try:
        for start in range(0,len(groups),16):
            subset=groups[start:start+16];pairs=[(g,r) for g in subset for r in g['rollouts']]
            judged=engine.verify_batch([dict(example_id=g['example_id'],rollout_id=r['rollout_id'],response=r['response']) for g,r in pairs])
            for (g,r),result in zip(pairs,judged,strict=True):
                r.update(result)
                try:q,_=extract_sql(r['response']);sqlglot.parse_one(q,read='mysql');r['parseable']=True
                except Exception:r['parseable']=False
    finally:engine.close()
    valid=[g for g in groups if len(g['rollouts'])==8 and all(r['reward'] in (0,1) for r in g['rollouts'])]
    correct=[sum(r['reward'] for r in g['rollouts']) for g in valid]
    mixed=sum(0<c<8 for c in correct);flat=[r for g in groups for r in g['rollouts']]
    result=dict(phase=phase,groups=len(groups),scored_groups=len(valid),mixed_groups=mixed,
        mixed_reward_percent=100*mixed/len(valid) if valid else 0,
        correct_histogram={str(c):correct.count(c) for c in range(9)},
        pass_at_k={str(k):sum(pass_at_k(c,8,k) for c in correct)/len(correct) if correct else None for k in (1,4,8)},
        parseability=sum(r['parseable'] for r in flat)/len(flat) if flat else None,
        grpo_ready=len(valid)==64 and mixed>=13,gpu_seconds=gpu_seconds,generated_tokens=tokens,
        by_difficulty={d:dict(groups=sum(g['difficulty']==d for g in valid),mixed=sum(g['difficulty']==d and 0<sum(r['reward'] for r in g['rollouts'])<8 for g in valid)) for d in ('easy','medium','hard')})
    (out/'scored.json').write_text(json.dumps(groups));(out/'report.json').write_text(json.dumps(result,indent=2));volume.commit()
    print(json.dumps(result,indent=2),flush=True);return result


@app.function(image=image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=150,scaledown_window=2)
def freeze(reason):
    from .export import freeze as export
    volume.reload()
    if (ROOT/'frozen/manifest.json').exists():
        existing=json.loads((ROOT/'frozen/manifest.json').read_text())
        if existing.get('rows')==0 and accepted_records():
            (ROOT/'frozen').rename(ROOT/'frozen-empty-aborted-initial-attempt')
        else:return existing
    rows=accepted_records();profiles={}
    for name in ('pilot','expanded'):
        path=ROOT/'profiles'/name/'report.json'
        if path.exists():profiles[name]=json.loads(path.read_text())
    profile=profiles.get('expanded',profiles.get('pilot',{}))
    if 'pilot' in profiles and profiles['pilot'].get('grpo_ready') and len(rows)>200 and 'expanded' not in profiles:
        profile=dict(profile,grpo_ready=False,reason='Expanded pool not reprofiled')
    # Quotas cap a release, never change schema assignment or admit a failed row.
    train=[r for r in rows if r['verifier_split']=='train'][:2000]
    val=[r for r in rows if r['verifier_split']=='validation'][:200]
    result=export(ROOT,train+val,profile=profile,metadata=dict(stop_reason=reason,profiles=profiles))
    frozen=ROOT/'frozen'
    capabilities=dict(dataset=str(frozen),application='sqlgen-gretel-rl-verifier',
        registered=len(train)+len(val),reference_caches=result['typed_reference_caches'],
        grpo_ready=result['grpo_ready'],split_counts=dict(train=len(train),validation=len(val)),
        security='Unchanged RL.verifier.service scoped read-only sandbox; max1000ms,20000rows,4MiB')
    (frozen/'verifier-capabilities.json').write_text(json.dumps(capabilities,indent=2))
    bins={}
    for d in ('easy','medium','hard'):
        chosen=[r for r in train if r['difficulty']==d];(frozen/'bins').mkdir(exist_ok=True)
        (frozen/'bins'/(d+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in chosen));bins[d]=len(chosen)
    observed=profile.get('by_difficulty',{});weights={d:(observed.get(d,{}).get('mixed',0)+1)/(observed.get(d,{}).get('groups',0)+2) for d,n in bins.items() if n}
    norm=sum(weights.values());sampling=dict(grpo_training_recommended=result['grpo_ready'],
        probabilities={d:w/norm for d,w in weights.items()} if norm else {},unit='prompt groups',
        policy='Smoothed measured mixed-group yield by nonempty difficulty bin; provisional small-sample heuristic')
    (frozen/'sampling-plan.json').write_text(json.dumps(sampling,indent=2));volume.commit()
    print(json.dumps(result,indent=2),flush=True);return result


@app.local_entrypoint()
def main():
    reason='deadline';profile={}
    try:
        prepare.remote();validate.remote('pilot')
        if prepare_profile.remote('pilot')<64:reason='Fewer than64 accepted training prompts'
        elif time.time()<DEADLINE-210:
            list(generate.starmap([('pilot',i,DEADLINE-100) for i in (0,1)]));profile=score_profile.remote('pilot')
            if not profile['grpo_ready']:reason='Pilot mixed-reward gate failed'
            elif time.time()<DEADLINE-300:
                list(validate.starmap([('expansion',i) for i in range(8)]))
                if prepare_profile.remote('expanded')==64 and time.time()<DEADLINE-160:
                    list(generate.starmap([('expanded',i,DEADLINE-65) for i in (0,1)]));score_profile.remote('expanded')
                    reason='Expansion and confirmation completed'
                else:reason='Expansion frozen without confirmation: time or accepted-count limit'
    except Exception as exc:
        reason='Stopped after '+type(exc).__name__;print(reason,flush=True)
    finally:
        if time.time()<DEADLINE-30:freeze.remote(reason)


@app.local_entrypoint()
def final():freeze.remote('Explicit freeze of completed checks')
