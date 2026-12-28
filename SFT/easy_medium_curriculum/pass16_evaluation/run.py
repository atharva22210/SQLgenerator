"""Reuse frozen n8 validation, generate another n8 and measure pass@16."""
import json
from pathlib import Path
import time
import modal
from SFT.easy_medium_curriculum.common import RUN,volume,write,digest,checkpoint
from SFT.easy_medium_curriculum.prepare import image
from SFT.easy_medium_curriculum.inference import generate,app as inference_app
from SFT.easy_medium_curriculum.evaluate import score,app as score_app
from .metrics import combine,summarize

app=modal.App('sqlgen-sft3-pass16')
app.include(inference_app);app.include(score_app)
PHASE='pass16-extra'


def read_groups(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=4096,timeout=120,scaledown_window=2)
def prepare_pass16():
    """Freeze checkpoint identity, original scored groups and independent seeds."""
    volume.reload();best=json.loads((RUN/'best.json').read_text());stage=best['epoch']
    original_path=RUN/f'evaluation-{stage}/eval/rollouts.jsonl'
    original=[g for g in read_groups(original_path) if g['origin']=='target' and g['arm']=='sampled']
    manifest=json.loads((RUN/'manifest.json').read_text())
    if len(original)!=manifest['counts']['validation'] or len(original)!=219:
        raise ValueError('Expected all219 frozen validation prompts')
    if digest(checkpoint(stage))!=best['sha256']:raise ValueError('Selected checkpoint changed')
    if any(r.get('reward') not in (0,1) for g in original for r in g['rollouts']):
        raise ValueError('The reused baseline needs complete cached native judgments')
    panel=[dict({k:v for k,v in g.items() if k!='rollouts'},group_id=f'pass16-extra:{i:04d}',
                arm='pass16-extra',n=8,seed=g['seed']+100_000) for i,g in enumerate(original)]
    # Assert eligible easy/medium membership before allocating either GPU.
    if any(g['difficulty'] not in ('easy','medium') for g in panel):raise ValueError('Hard validation prompt')
    path=RUN/f'evaluation-{stage}/pass16/manifest.json'
    frozen=dict(stage=stage,checkpoint_sha256=best['sha256'],original_rollouts_sha256=digest(original_path),
        vllm_weights_sha256=digest(RUN/f'evaluation-{stage}/model/model.safetensors'),
        vllm_config_sha256=digest(RUN/f'evaluation-{stage}/model/config.json'),
        original_rollouts_path=str(original_path),panel=panel,temperature=1.,top_p=1.,top_k=-1,
        max_new_tokens=1536,context_tokens=4096,seed_offset=100_000,extra_rollouts=1752,
        method='Reuse cached8 + independent additional8; same checkpoint, prompts, verifier and vLLM protocol')
    if path.exists():
        if json.loads(path.read_text())!=frozen:raise ValueError('Frozen pass16 inputs changed')
    else:write(path,frozen)
    write(RUN/(PHASE+'-panel.json'),panel);volume.commit();return dict(stage=stage,groups=len(panel))


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=4096,timeout=120,scaledown_window=2)
def aggregate(stage:int):
    """Compute on saved native judgments and document unknown-outcome bounds."""
    volume.reload();folder=RUN/f'evaluation-{stage}/pass16'
    manifest=json.loads((folder/'manifest.json').read_text())
    original_path=Path(manifest['original_rollouts_path'])
    if digest(original_path)!=manifest['original_rollouts_sha256']:raise ValueError('Original validation changed')
    original=[g for g in read_groups(original_path) if g['origin']=='target' and g['arm']=='sampled']
    extra=read_groups(RUN/f'evaluation-{stage}/{PHASE}/rollouts.jsonl')
    joined=combine(original,extra);metrics=summarize(joined)
    metrics['by_difficulty']={d:summarize([g for g in joined if g['difficulty']==d]) for d in ('easy','medium')}
    metrics['checkpoint_sha256']=manifest['checkpoint_sha256'];metrics['stage']=stage
    metrics['original_pass8']=sum(any(r.get('reward')==1 for r in g['rollouts']) for g in original)/len(original)
    metrics['artifact_root']=str(folder)
    (folder/'rollouts.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in joined))
    write(folder/'metrics.json',metrics)
    p=metrics['full_population_pass_at_k_bounds']['16']
    lines=['# SFT-3 pass@16 validation','','## Question','',
        'How often does at least one of16 temperature-one SQL samples execute correctly on the219 eligible validation prompts?',
        '','## Prediction','',
        'Pass@16 cannot be lower than the cached pass@8 on the same samples. The size of the gain was unmeasured before this extension.',
        '','## Controlled settings','',
        f"Selected SFT-3 checkpoint: segment{stage}, SHA256 `{manifest['checkpoint_sha256']}`. Reuse the eight scored samples and generate eight more per prompt with a100,000 seed offset. Two A10 vLLM replicas; T1/top_p1/top_k-1;1536 response cap and4096 context guards. Unchanged native MySQL verifier. No training, data changes or checkpoint reselection.",
        '','## Measured results','',f"- Cached pass@8: {100*metrics['original_pass8']:.2f}%.",
        f"- Pass@16 full219-prompt bounds: **{100*p['lower']:.2f}%–{100*p['upper']:.2f}%**.",
        f"- Known success groups: {metrics['known_success_groups']}/219. Fully scored16-sample groups: {metrics['fully_scored_groups']}/219.",
        f"- Unavailable individual rewards: {metrics['unavailable_rollouts']}; unresolved pass@16 groups: {metrics['unresolved_pass16_groups']}.",
        '','| Difficulty | Prompts | Pass@16 lower bound | Upper bound |','|---|---:|---:|---:|']
    for d,r in metrics['by_difficulty'].items():
        v=r['full_population_pass_at_k_bounds']['16'];lines.append(f"| {d} | {r['groups']} | {100*v['lower']:.2f}% | {100*v['upper']:.2f}% |")
    lines+=['','## Explanation','',
        'At n=16, pass@16 is the fraction of prompt groups with at least one correct query. Missing verifier outcomes remain unknown. A group with a known success is determined even if another reward is unavailable; otherwise the report provides lower/upper bounds rather than fabricating a binary label.',
        '','## Limitations','',
        'One fixed prompt set and one sampling seed scheme; this does not establish generalization to new databases or GRPO readiness. The original evaluation/checkpoint selection remains frozen.',
        '','## Next experiment','',
        'Review these results before deciding whether additional training or RL is justified. No GRPO or weight update is launched.',
        '','## Artifacts','',str(folder),'',
        '`manifest.json`, `metrics.json`, merged `rollouts.jsonl`; additional generation and native reward caches are in the adjacent `pass16-extra/` directory.']
    (folder/'Takeaways.md').write_text('\n'.join(lines)+'\n');volume.commit();return metrics


@app.function(image=image,volumes={'/vol':volume},cpu=1,memory=2048,timeout=1260,scaledown_window=2)
def orchestrate():
    """Bound evaluation to20 minutes; own only inference/scoring calls, never training."""
    deadline=time.time()+1200;active=[]
    try:
        info=prepare_pass16.remote();stage=info['stage']
        active=[generate.spawn(stage,PHASE,s,deadline-35) for s in (0,1)]
        for call in list(active):call.get(timeout=max(1,deadline-time.time()-30));active.remove(call)
        scored=score.spawn(stage,PHASE,deadline-25);active.append(scored)
        scored.get(timeout=max(1,deadline-time.time()-20));active.remove(scored)
        return aggregate.remote(stage)
    finally:
        for call in active:
            try:call.cancel(terminate_containers=True)
            except Exception:pass


@app.local_entrypoint()
def main():
    call=orchestrate.spawn();print(json.dumps(dict(call_id=call.object_id,inference_only=True)),flush=True)
