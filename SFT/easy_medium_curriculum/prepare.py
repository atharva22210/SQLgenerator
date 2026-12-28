"""Filter cached SFT-2 artifacts only: no collection, JEV or reference queries."""
from collections import Counter
import json
import random
import shutil
import time
import modal
from SFT.target_domain_adaptation.prepare import image as base_image
from .common import RUN, SOURCE, CHECKPOINT, CHECKPOINT_SHA, TOKENIZER, volume, write, digest
from .planning import assert_disjoint, make_plan, plan_hash

app=modal.App('sqlgen-sft3-prepare')
image=base_image.add_local_python_source('SFT','RL')


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=8192,timeout=300,scaledown_window=2)
def prepare(deadline:float):
    """Save filtered records, reused encoded labels, an immutable draw plan and panels."""
    volume.reload()
    if (RUN/'manifest.json').exists():
        manifest=json.loads((RUN/'manifest.json').read_text())
        if digest(CHECKPOINT)!=CHECKPOINT_SHA:raise ValueError('SFT-1 changed')
        for name,sha in manifest['artifacts'].items():
            if digest(RUN/name)!=sha:raise ValueError('SFT-3 artifact changed: '+name)
        return manifest
    old=json.loads((SOURCE/'manifest.json').read_text())
    if digest(CHECKPOINT)!=CHECKPOINT_SHA or old['checkpoint_sha256']!=CHECKPOINT_SHA:
        raise ValueError('Initializer is not unchanged SFT-1')
    for name,sha in old['artifacts'].items():
        if digest(SOURCE/name)!=sha:raise ValueError('Frozen SFT-2 input changed: '+name)
    splits={};reserve=[];before={}
    for name in ('adaptation','grpo-exclusive','validation'):
        rows=json.loads((SOURCE/(name+'.json')).read_text())
        before[name]=dict(Counter(r['difficulty'] for r in rows))
        if any(r['difficulty'] not in ('easy','medium','hard') for r in rows):
            raise ValueError('Unknown difficulty requires an explicit rubric decision')
        splits[name]=[r for r in rows if r['difficulty'] in ('easy','medium')]
        reserve.extend(dict(r,reserved_from=name) for r in rows if r['difficulty']=='hard')
    assert_disjoint(splits)
    if before['validation']!={'easy':158,'medium':61}:
        raise ValueError('Validation differs from previously reported158 easy/61 medium')
    if splits['validation']!=json.loads((SOURCE/'validation.json').read_text()):
        raise ValueError('The unchanged easy/medium validation split must be preserved')
    ids={r['example_id'] for r in splits['adaptation']}
    encoded=[r for r in json.loads((SOURCE/'adaptation-tokenized.json').read_text()) if r['example_id'] in ids]
    if len(encoded)!=len(ids) or {r['example_id'] for r in encoded}!=ids:
        raise ValueError('Cached adaptation tokens do not join one-to-one')
    difficulty={r['example_id']:r['difficulty'] for r in splits['adaptation']}
    replay=json.loads((SOURCE/'replay-tokenized.json').read_text())
    pools={d:[r for r in encoded if difficulty[r['example_id']]==d] for d in ('easy','medium')}
    pools['replay']=replay
    plan,stats=make_plan(pools)
    archived=json.loads((SOURCE/'archived-panel.json').read_text())
    eval_panel=json.loads((SOURCE/'eval-panel.json').read_text())
    if any(p['origin']=='target' and p['difficulty']=='hard' for p in eval_panel):
        raise ValueError('Hard example in validation inference panel')
    # A70:30 easy/medium diagnostic is intentional: it covers38/46 medium
    # GRPO records rather than masking medium failure behind natural93.8% easy.
    rng=random.Random(3043);chosen=[]
    for d,n in [('easy',90),('medium',38)]:
        pool=sorted((r for r in splits['grpo-exclusive'] if r['difficulty']==d),key=lambda r:r['example_id'])
        if len(pool)<n:raise ValueError('Insufficient non-hard GRPO profile pool')
        chosen+=rng.sample(pool,n)
    profile=[dict(group_id=f'profile:{i:04d}',example_id=r['example_id'],origin='target',split='train',
        difficulty=r['difficulty'],arm='profile',n=8,temperature=1.,seed=3043+i,budget='zero',prompt_ids=r['prompt_ids'])
        for i,r in enumerate(chosen)]
    files={name+'.json':rows for name,rows in splits.items()}
    files.update({'hard-reserve.json':reserve,'adaptation-tokenized.json':encoded,
        'easy-tokenized.json':pools['easy'],'medium-tokenized.json':pools['medium'],
        'replay-tokenized.json':replay,'archived-panel.json':archived,
        'epoch-plans.json':plan,'sampling-plan-statistics.json':stats,
        'eval-panel.json':eval_panel,'profile-panel.json':profile,
        'selected-panel.json':[p for p in eval_panel if p['origin']=='target' and p['arm']=='sampled'],
        'difficulty-bins.json':{name:{d:[r['example_id'] for r in rows if r['difficulty']==d]
                                    for d in ('easy','medium')} for name,rows in splits.items()}})
    for name,value in files.items():write(RUN/name,value)
    best=json.loads((SOURCE/'best.json').read_text())
    # Reuse predictions AND judgments from identical219 validation/128 archive
    # prompts. The new128 GRPO panel is generated separately for BOTH models.
    for stage,source_epoch in [(0,0),(-2,best['epoch'])]:
        for name in ('metrics.json','rollouts.jsonl'):
            src=SOURCE/f'evaluation-{source_epoch}'/'eval'/name
            dest=RUN/f'evaluation-{stage}'/'eval'/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dest)
    manifest=dict(experiment=RUN.name,source_sft2=str(SOURCE),source_manifest_sha256=digest(SOURCE/'manifest.json'),
        checkpoint=str(CHECKPOINT),checkpoint_sha256=CHECKPOINT_SHA,model_config=old['model_config'],
        tokenizer_sha256=digest(TOKENIZER/'tokenizer.json'),dataset_sha256=old['dataset_sha256'],
        capability_sha256=old['capability_sha256'],before_difficulty=before,
        counts={**{name:len(rows) for name,rows in splits.items()},'replay':len(replay),'hard_reserve':len(reserve)},
        difficulty={name:dict(Counter(r['difficulty'] for r in rows)) for name,rows in splits.items()},
        replay_budgets=dict(Counter(r['budget'] for r in replay)),
        reserve_difficulty=dict(Counter(r['difficulty'] for r in reserve)),
        reserve_by_original_split=dict(Counter(r['reserved_from'] for r in reserve)),
        profile=dict(total=128,easy=90,medium=38,sampling='fixed stratified diagnostic; identical IDs/seeds across SFT-2/3'),
        settings=dict(peak_lr=2e-5,total_input_tokens=6_000_000,warmup_tokens=180_000,
            checkpoint_interval=500_000,global_batch_examples=16,microbatch_examples=2,
            weight_decay=.01,adamw_betas=[.9,.999],eps=1e-8,grad_clip=1.,seed=42,bf16=True,world_size=2,
            source_example_shares=dict(easy=.56,medium=.24,replay=.20),
            early_stop='Three consecutive greedy checks at least2 percentage points below best; nonfinite loss/gradients stop immediately',
            selection='Highest target greedy validation accuracy; earliest checkpoint wins ties',
            context_tokens=4096,response_cap=1536,runtime_cap_seconds=5400),
        planned_input_tokens=stats['input_tokens'],total_updates=stats['total_updates'],
        plan_sha256={s:plan_hash(p) for s,p in plan.items()},
        artifacts={name:digest(RUN/name) for name in files},deadline=deadline,prepared_at=time.time(),
        token_accounting='Full nonpadding prompt+assistant+true EOS per presentation across ranks; padding excluded; CE only assistant targets',
        checks_reused='Exact SFT-2 artifacts and encoded labels; no JEV/reference execution repeated',
        screened_replay_policy=old['replay_policy'],conditional_replay=old['conditional_replay'])
    write(RUN/'manifest.json',manifest);volume.commit()
    print(json.dumps(dict(counts=manifest['counts'],difficulty=manifest['difficulty'],
                          planned_tokens=stats['input_tokens'],updates=stats['total_updates'])),flush=True)
    return manifest


@app.function(image=image,volumes={'/vol':volume},cpu=1,memory=2048,timeout=90,scaledown_window=2)
def merge_selected(stage:int):
    """Add best-checkpoint stochastic validation when selection falls between1M checks.

    Greedy/archive predictions stay byte-for-byte equivalent; only the missing
    stochastic arm is added. No predictions are resampled or rewards invented.
    """
    volume.reload();folder=RUN/f'evaluation-{stage}'
    old=json.loads((folder/'eval/metrics.json').read_text())
    extra=json.loads((folder/'selected/metrics.json').read_text())
    original=[json.loads(s) for s in (folder/'eval/rollouts.jsonl').read_text().splitlines() if s.strip()]
    sampled=[json.loads(s) for s in (folder/'selected/rollouts.jsonl').read_text().splitlines() if s.strip()]
    if any(g['arm']=='sampled' for g in original):raise ValueError('Selected checkpoint already has sampled predictions')
    old['sampled']=extra['overall'];old['sampled_after_selection']=True
    old['selected_runtime']=extra['runtime']
    (folder/'eval/rollouts.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in original+sampled))
    write(folder/'eval/metrics.json',old);volume.commit();return dict(stage=stage,added_groups=len(sampled))
