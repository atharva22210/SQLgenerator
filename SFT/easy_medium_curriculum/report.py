"""Measured SFT-3 comparisons, paired forgetting and token-wise offline curves."""
import json
import shutil
import time
import modal
from .common import RUN,SOURCE,volume,write,digest

app=modal.App('sqlgen-sft3-report')
image=(modal.Image.debian_slim(python_version='3.13').pip_install('matplotlib==3.10.8')
       .add_local_python_source('SFT','RL'))


def select_best(evaluations):
    """Predeclared target greedy rule; ties favor the earlier checkpoint."""
    eligible=[s for s,r in evaluations.items() if s>0 and r['greedy']['execution_accuracy'] is not None
              and not r['greedy']['unavailable']]
    return max(eligible,key=lambda s:(evaluations[s]['greedy']['execution_accuracy'],-s)) if eligible else None


@app.function(image=image,volumes={'/vol':volume},cpu=1,memory=3072,timeout=240,scaledown_window=2)
def report(status='running',error=''):
    """Publish partial/final evidence without treating missing metrics as zero."""
    from SFT.target_domain_adaptation.analysis import paired_changes,full_population_bounds,matched_sampled
    volume.reload();manifest=json.loads((RUN/'manifest.json').read_text())
    evaluations={int(p.parents[1].name.removeprefix('evaluation-')):json.loads(p.read_text())
                 for p in RUN.glob('evaluation-*/eval/metrics.json')}
    profiles={int(p.parents[1].name.removeprefix('evaluation-')):json.loads(p.read_text())
              for p in RUN.glob('evaluation-*/profile/metrics.json')}
    best=select_best(evaluations)
    if best is not None:
        source=RUN/f'epoch-{best}'/'checkpoint.pt';dest=RUN/'best.pt'
        prior=json.loads((RUN/'best.json').read_text()) if (RUN/'best.json').exists() else {}
        if prior.get('epoch')!=best:
            temp=RUN/'best-writing.pt';shutil.copyfile(source,temp);temp.replace(dest)
        write(RUN/'best.json',dict(epoch=best,checkpoint=str(dest),sha256=digest(dest),source_checkpoint=str(source),
                                 selection=manifest['settings']['selection']))
    saved={s:[json.loads(line) for line in (RUN/f'evaluation-{s}/eval/rollouts.jsonl').read_text().splitlines() if line.strip()]
           for s in evaluations}
    paired={}
    for s,groups in saved.items():
        sampled=[g for g in groups if g['origin']=='target' and g['arm']=='sampled']
        paired[str(s)]=dict(sampled_full_population=full_population_bounds(sampled))
        if s>0:
            paired[str(s)]['target_vs_sft1']=paired_changes([g for g in saved[0] if g['origin']=='target'],
                                                           [g for g in groups if g['origin']=='target'])
            paired[str(s)]['archive_vs_sft1']={b:paired_changes(
                [g for g in saved[0] if g['origin']=='archive' and g['budget']==b],
                [g for g in groups if g['origin']=='archive' and g['budget']==b]) for b in ('zero','low','medium','high')}
            if sampled:
                paired[str(s)]['matched_sampled_vs_sft2']=matched_sampled(
                    [g for g in saved[-2] if g['origin']=='target'],[g for g in groups if g['origin']=='target'])
    write(RUN/'paired-analysis.json',paired)
    history=sorted([json.loads(line) for p in RUN.glob('epoch-*/history.jsonl')
                    for line in p.read_text().splitlines() if line.strip()],key=lambda r:r['optimizer_update'])
    checkpoints={int(p.parent.name.removeprefix('epoch-')):json.loads(p.read_text()) for p in RUN.glob('epoch-*/result.json')}
    tokens={s:r['last_metrics']['input_tokens'] for s,r in checkpoints.items()}
    curve=[dict(stage=s,input_tokens=tokens[s],greedy=r['greedy'],sampled=r['sampled'],archived=r['archived'])
           for s,r in sorted(evaluations.items()) if s>0]
    write(RUN/'validation-curve.json',curve)
    (RUN/'training-curve.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
    split_index={}
    for name in ('adaptation','grpo-exclusive','validation','hard-reserve'):
        path=RUN/(name+'.json');rows=json.loads(path.read_text())
        split_index[name]=dict(example_ids=[r['example_id'] for r in rows],record_file=str(path),sha256=digest(path))
    write(RUN/'split-id-index.json',split_index)
    allocations=list(RUN.glob('epoch-*/gpu-allocation.json'))+list(RUN.glob('evaluation-*/*/shard-*/summary.json'))
    if (RUN/'smoke-gpu-allocation.json').exists():allocations.append(RUN/'smoke-gpu-allocation.json')
    gpu_seconds=sum(json.loads(p.read_text()).get('gpu_seconds',0) for p in allocations)
    def pct(v):return 'pending' if v is None else f'{v*100:.2f}%'
    def label(s):return 'SFT-1' if s==0 else 'SFT-2 best' if s==-2 else f'SFT-3 {tokens.get(s,0):,} tokens'
    lines=['# SFT-3: Easy/Medium Curriculum Adaptation','','## Question','',
        'Does concentrating new-domain adaptation on easy/medium queries improve held-out execution and mixed-reward signal compared with SFT-2, while replay preserves old-domain behavior?',
        '','## Prediction','',
        'Before measurement: excluding hard examples may improve approachable query competence and completion reliability. Repeated medium examples may also overfit; neither improvement nor GRPO readiness is assumed.',
        '','## Controlled settings','',f'- Status: **{status}**. {error}',
        f"- Unchanged SFT-1 initializer: `{manifest['checkpoint']}`; SHA256 `{manifest['checkpoint_sha256']}`. Fresh optimizer; no SFT-2 or collapsed-distillation weights initialize training.",
        f"- Exact filtered counts: {manifest['counts']}; difficulty: {manifest['difficulty']}.",
        f"- Hard reserve: {manifest['reserve_by_original_split']}. Database/schema/question identities remain disjoint; source release and validation/test files are untouched.",
        '- Sample56% easy /24% medium /20% screened replay by example draws, with replacement. Each100 draws has that source mix; replay budgets are balanced in four-draw blocks. Actual input-token shares are measured separately.',
        f"- Reused screened replay budgets: {manifest['replay_budgets']}. {manifest['conditional_replay']} conditional cached judgments remain a limitation. No JEV/reference validation or tokenization was repeated.",
        '- AdamW peak2e-5, betas0.9/0.999, eps1e-8, weight decay0.01, clip1. Two A10 GPUs, synchronous DDP, BF16 autocast with FP32 weights/optimizer; global batch16, microbatch2/rank, accumulation and global completion-token normalization.',
        f"- Token budget≤6M additional; frozen plan totals {manifest['planned_input_tokens']:,}. 180K-token linear warmup then cosine decay to6M. Input accounting: {manifest['token_accounting']}.",
        '- Checkpoints at the first complete optimizer update crossing each500K boundary; final whole-example update stays within6M. Pause/resume preserves Adam moments, per-rank RNG, draw plan and token schedule.',
        '- Greedy validation219 and archived128 every500K; eight T=1 samples per validation prompt every1M. Native MySQL verifier unchanged. Archived32 questions×4 budgets retain their historical MySQL comparator and are reported separately.',
        '- vLLM0.11, independent A10 replicas, KV/prefix caching, chunked prefill,64 active sequences,4096 context,1536 response cap. Native/export four-token parity is checked before inference.',
        '- Select highest completely scored target greedy accuracy; earlier checkpoint wins ties. Stop nonfinite loss/gradients immediately, or after three greedy checks≥2pp below best.90-minute cloud deadline reserves final profiling/report time.',
        '- Final profile: fixed128 unseen GRPO-exclusive records,90 easy/38 medium; n8 T1 zero-thinking. SFT-2 and selected SFT-3 use identical IDs, seeds and protocol. This stratified profile is not a natural-pool weighted estimate.',
        '','## Measured results','',
        '| Checkpoint | Target greedy | Sampled pass@1 | pass@4 | pass@8 | Fully scored sampled groups | Greedy parseability | Greedy truncation |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s,r in sorted(evaluations.items(),key=lambda item:(item[0]>0,item[0]==-2,item[0])):
        g=r['greedy'];v=r['sampled'];p=v['pass_at_k']
        lines.append(f"| {label(s)} | {pct(g['execution_accuracy'])} | {pct(p['1'])} | {pct(p['4'])} | {pct(p['8'])} | {v['eight_sample_groups']} | {pct(g['parseability'])} | {pct(g['truncation_rate'])} |")
    lines+=['','Sampled pass@k uses the unbiased eight-draw subset estimator on fully scored groups. Unavailable infrastructure outcomes are not mistakes; counts and full-population bounds are saved in `paired-analysis.json`.500K-only checks deliberately omit sampled evaluation.',
        '','| Checkpoint | Budget | Original-domain accuracy | Format adherence | Length adherence |',
        '|---|---|---:|---:|---:|']
    for s,r in sorted(evaluations.items()):
        for b,v in r['archived'].items():lines.append(f"| {label(s)} | {b} | {pct(v['execution_accuracy'])} | {pct(v['format_adherence'])} | {pct(v['length_adherence'])} |")
    lines+=['','| Profile | Difficulty | Groups | pass@1 | pass@4 | pass@8 | Mixed groups | Histogram0–8 |',
            '|---|---|---:|---:|---:|---:|---:|---|']
    for s,r in sorted(profiles.items()):
        for d,v in [('all',r['overall']),*r['by_difficulty'].items()]:
            p=v['pass_at_k'];mix=v['mixed_reward_percent']
            lines.append(f"| {label(s)} | {d} | {v['groups']} | {pct(p['1'])} | {pct(p['4'])} | {pct(p['8'])} | {mix:.2f}% | {v['correct_histogram']} |")
    lines+=['','## Explanation','']
    if best is None:lines.append('No fully evaluated SFT-3 checkpoint is available yet. Smoke/finite loss alone cannot establish accuracy.')
    else:
        current=evaluations[best];baseline=evaluations[-2]
        lines.append(f"Selected checkpoint: stage{best}, {tokens[best]:,} additional tokens, `best.pt`. Greedy change versus SFT-2: {(current['greedy']['execution_accuracy']-baseline['greedy']['execution_accuracy'])*100:+.2f}pp.")
        g=current['greedy'];lines.append(f"Remaining greedy errors: {g['schema_grounding_errors']}; failure categories: {g['failure_reasons']}. Parseability alone does not establish correctness.")
        lines.append('Matched correct→wrong and wrong→correct transitions versus SFT-1, by old thinking budget, are in `paired-analysis.json`; net accuracy can hide forgetting.')
        if history:
            last=history[-1];total=sum(last['source_input_tokens'].values())
            lines.append(f"Actual final input-token shares: { {k:round(v/total,6) for k,v in last['source_input_tokens'].items()} }. Example presentations: {last['source_examples']}; maximum individual repeat count: {last['maximum_repeat_count']}.")
        if best in profiles:
            mixed=profiles[best]['overall']['mixed_reward_percent']
            recommendation='reasonable for a bounded easy/medium GRPO pilot' if mixed is not None and mixed>=20 else 'insufficient mixed-reward signal for a broad GRPO launch'
            lines.append(f'GRPO readiness heuristic: **{recommendation}**. Twenty percent mixed groups is a diagnostic threshold, not proof of learning success. No GRPO was launched.')
            if -2 in profiles:
                before=profiles[-2]['overall']['mixed_reward_percent']
                lines.append(f'Matched128-prompt mixed-group frequency: SFT-2 {before:.2f}% → SFT-3 {mixed:.2f}%.')
        else:lines.append('Final matched profiling is pending; no GRPO-readiness claim yet.')
        if len(curve)>1:
            lines.append('Interpret the token-wise curves jointly: lower training CE with stagnant/falling held-out correctness is consistent with memorization or insufficient transfer. This single arm cannot isolate the effect of removing hard data from the changed number of repeated easy/medium presentations.')
    lines+=['','## Limitations','',
        '- One seed; finite populated fixtures; execution equality is not universal semantic proof. Difficulty uses the existing frozen rubric, not a newly inferred complexity scale.',
        '- Validation has158 easy/61 medium; final profile90/38; results do not establish hard-query competence. All505 hard records are reserved.',
        '- Archive32 distinct questions are repeated across four budgets; per-budget accuracy moves in3.125pp increments. No causal claim or statistical significance is implied by small changes.',
        '- Existing historical/pretraining overlap coverage and conditional replay screening limitations carry over from SFT-2.',
        f'- Logged allocation time: {gpu_seconds:.1f} A10 GPU-seconds. CPU/RAM/startup/idle and any interrupted unlogged allocation are additional. Exact billed cost was not retrieved.',
        '','## Next experiment','',
        'Review validation, paired forgetting, repetition and the matched reward histogram before explicitly authorizing GRPO. Do not automatically launch it.',
        '','## Artifacts','',f'Workspace `rl-exp`, volume `sqlgen-sft-data`, root `{RUN}`.',
        '- `manifest.json`, filtered split JSONs, `split-id-index.json`, `difficulty-bins.json`, `hard-reserve.json`, reused tokenized pools and frozen `epoch-plans.json`.',
        '- `epoch-N/checkpoint.pt`, `history.jsonl`, `result.json`, `gpu-allocation.json`; `best.pt` and checksum-bound `best.json`.',
        '- `evaluation-N/{eval,profile}/rollouts.jsonl`, `metrics.json`, exact-request native judgment caches, raw inference batches and parity records.',
        '- `training-curve.jsonl`, `validation-curve.json`, `token-curves.png`, `paired-analysis.json`, `summary.json`, `state.json`, `implementation.json`, `Takeaways.md`.',
        f'- Historical baselines are copied from `{SOURCE}`; original experiment artifacts and checkpoints remain untouched.']
    (RUN/'Takeaways.md').write_text('\n'.join(lines)+'\n')
    if history:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        axes[0,0].plot([r['input_tokens'] for r in history],[r['loss'] for r in history]);axes[0,0].set_ylabel('Completion CE / token')
        axes[0,1].plot([r['input_tokens'] for r in history],[r['learning_rate'] for r in history]);axes[0,1].set_ylabel('Learning rate')
        if curve:
            axes[1,0].plot([r['input_tokens'] for r in curve],[100*r['greedy']['execution_accuracy'] for r in curve],marker='o',label='Greedy')
            for k in ('1','4','8'):
                measured=[r for r in curve if r['sampled']['pass_at_k'][k] is not None]
                axes[1,0].plot([r['input_tokens'] for r in measured],[100*r['sampled']['pass_at_k'][k] for r in measured],marker='.',label='pass@'+k)
            axes[1,0].legend();axes[1,0].set_ylabel('Target accuracy (%)')
            for b in ('zero','low','medium','high'):
                axes[1,1].plot([r['input_tokens'] for r in curve],[100*r['archived'][b]['length_adherence'] for r in curve],marker='.',label=b)
            axes[1,1].legend();axes[1,1].set_ylabel('Old length adherence (%)')
        for ax in axes.flat:ax.set_xlabel('Additional nonpadding input tokens');ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(RUN/'token-curves.png',dpi=160);plt.close(fig)
    summary=dict(status=status,error=error,best_epoch=best,counts=manifest['counts'],difficulty=manifest['difficulty'],
        completed_evaluations=sorted(evaluations),completed_profiles=sorted(profiles),
        trained_input_tokens=max(tokens.values(),default=0),gpu_seconds=gpu_seconds,
        evaluations=evaluations,profiles=profiles,artifact_root=str(RUN),updated_at=time.time())
    write(RUN/'summary.json',summary);volume.commit()
    return {k:v for k,v in summary.items() if k not in ('evaluations','profiles')}
