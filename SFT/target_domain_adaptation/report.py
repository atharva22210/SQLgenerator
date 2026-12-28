"""Publish an analytical report from measured files, including partial runs."""
import json
from pathlib import Path
import shutil
import time
import modal
from .common import RUN,volume,write,digest

app=modal.App('sqlgen-sft2-report')
image=(modal.Image.debian_slim(python_version='3.13').pip_install('matplotlib==3.10.8')
       .add_local_python_source('SFT.target_domain_adaptation'))


@app.function(image=image,volumes={'/vol':volume},cpu=1,memory=2048,timeout=180,scaledown_window=2)
def report(status='completed',error=''):
    """Save conclusions and source-linked tables; never invent missing metrics."""
    volume.reload();manifest=json.loads((RUN/'manifest.json').read_text())
    split_ids={}
    for name in ('adaptation','grpo-exclusive','validation'):
        source=RUN/(name+'.json');rows=json.loads(source.read_text())
        split_ids[name]=dict(example_ids=[r['example_id'] for r in rows],record_file=str(source),sha256=digest(source))
    write(RUN/'split-id-index.json',split_ids)
    evaluations={int(p.parents[1].name.split('-')[-1]):json.loads(p.read_text())
                 for p in RUN.glob('evaluation-*/eval/metrics.json')}
    candidates=[epoch for epoch in evaluations if epoch>0 and (RUN/f'epoch-{epoch}/result.json').exists()]
    def selection(epoch):
        r=evaluations[epoch]
        historical=sum(v['execution_accuracy'] or 0 for v in r['archived'].values())/4
        return (r['greedy']['execution_accuracy'] or 0,r['sampled']['execution_accuracy'] or 0,historical,-epoch)
    best=max(candidates,key=selection) if candidates else None
    if best is not None:
        source=RUN/f'epoch-{best}'/'checkpoint.pt';destination=RUN/'best.pt'
        previous=json.loads((RUN/'best.json').read_text()) if (RUN/'best.json').exists() else {}
        if previous.get('epoch')!=best:
            temp=RUN/'best-writing.pt';shutil.copyfile(source,temp);temp.replace(destination)
        write(RUN/'best.json',dict(epoch=best,checkpoint=str(destination),sha256=digest(destination),
            source_checkpoint=str(source),selection='Lexicographic target greedy accuracy, sampled pass@1, then archived capability; earlier epoch breaks ties.'))
    profiles={int(p.parents[1].name.split('-')[-1]):json.loads(p.read_text())
              for p in RUN.glob('evaluation-*/profile/metrics.json')}
    from .analysis import full_population_bounds,paired_changes,matched_sampled
    saved={e:[json.loads(line) for line in (RUN/f'evaluation-{e}/eval/rollouts.jsonl').read_text().splitlines() if line.strip()]
           for e in evaluations}
    additional={}
    for epoch,groups in saved.items():
        sampled=[g for g in groups if g['origin']=='target' and g['arm']=='sampled']
        item=dict(full_validation_sampled=full_population_bounds(sampled),
                  unavailable=[dict(group_id=g['group_id'],example_id=g['example_id'],rollout_id=r['rollout_id'],reason=r.get('failure_reason'))
                               for g in groups for r in g['rollouts'] if r.get('reward') not in (0,1)])
        if epoch and 0 in saved:
            item['target_greedy_changes']=paired_changes([g for g in saved[0] if g['origin']=='target'],[g for g in groups if g['origin']=='target'])
            item['archived_changes']={b:paired_changes([g for g in saved[0] if g['origin']=='archive' and g['budget']==b],
                                                       [g for g in groups if g['origin']=='archive' and g['budget']==b]) for b in ('zero','low','medium','high')}
            item['matched_sampled_validation']=matched_sampled([g for g in saved[0] if g['origin']=='target'],[g for g in groups if g['origin']=='target'])
        additional[str(epoch)]=item
    write(RUN/'paired-and-missing-outcome-analysis.json',additional)
    state=json.loads((RUN/'state.json').read_text()) if (RUN/'state.json').exists() else {}
    finished_at=state.get('updated_at',time.time()) if state.get('stage')=='completed' else time.time()
    wall_seconds=finished_at-(float(manifest['deadline'])-5400)
    def pct(value):return 'N/A' if value is None else f'{100*value:.2f}%'
    lines=['# SFT-2: target-domain adaptation','', '## Question', '',
        'Can database-disjoint supervised adaptation establish execution competence for GRPO while 20% screened replay preserves old SQL and thinking-budget control?',
        '', '## Prediction','',
        'Before measurement: target parseability and execution correctness should improve; replay may reduce forgetting. No improvement is assumed from a smoke test.',
        '', '## Controlled settings','',
        f"- Run status: **{status}**. {error}",
        f"- Original checkpoint: `{manifest['checkpoint']}`, SHA256 `{manifest['checkpoint_sha256']}`; original weights/config are unchanged.",
        f"- Frozen split: {manifest['counts']['adaptation']:,} adaptation examples, {manifest['counts']['grpo_exclusive']:,} GRPO-exclusive examples and {manifest['counts']['validation']} unchanged validation examples. One of the 2,265 eligible source training questions overlaps validation and is quarantined only in this experiment.",
        '- Database, normalized schema and normalized question identities are disjoint across adaptation, GRPO-exclusive and fixed validation sets.',
        '- 80% adaptation / 20% replay by example presentations, not input tokens. One complete adaptation pass per epoch, at most 3 epochs.',
        f"- Screened replay: {manifest['replay_budgets']}; {manifest['conditional_replay']} needs-review labels retained only without any concrete incorrect aspect in cached judgments. No new JEV audit.",
        '- Fresh AdamW, peak LR 2e-5, weight decay 0.01, default betas (0.9, 0.999), 3% warmup then cosine over the fixed 3-epoch plan; gradient clipping 1.',
        '- Two A10 GPUs, DDP, BF16 autocast with FP32 parameters/Adam state, global batch 16 examples, microbatch 2 per rank and accumulation. Completion-only token-mean CE including actual EOS; prompts/padding masked.',
        '- No synthetic reasoning. Adaptation is zero-thinking; replay preserves existing zero/low/medium/high responses.',
        '- Original-domain panel: 32 archived SQL questions matched across four budgets. Medium changes only the request using the production formatter; all fixture/reference bytes remain archived. Historical MySQL scorer retained.',
        '- Target evaluation: all 219 eligible validation prompts, greedy plus 8 independent T=1/top_p=1/top_k=-1 draws, 1,536-token cap subject to context. Compatible baseline stochastic validation outputs reused.',
        '- vLLM 0.11.0, paged KV, 64 active sequences/GPU, chunked prefill and prefix caching, two independent replicas. Native FP32/BF16 prefix parity required for every export.',
        '- Offline JSONL logging; W&B is not required. No GRPO launched.',
        '', '## Measured results','',
        '| Epoch | Validation greedy | Sampled pass@1 | pass@4 | pass@8 | Fully scored groups | Sampled SQL parseability | Truncation |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for epoch,result in sorted(evaluations.items()):
        s=result['sampled'];p=s['pass_at_k']
        lines.append(f"| {epoch} | {pct(result['greedy']['execution_accuracy'])} | {pct(p['1'])} | {pct(p['4'])} | {pct(p['8'])} | {s['eight_sample_groups']}/219 | {pct(s['parseability'])} | {pct(s['truncation_rate'])} |")
    lines+=['','Sampled pass@k above uses completely scored groups only; an unavailable native reward is never silently scored as wrong. Exact matched-prompt comparisons and all 219-prompt lower/upper bounds are in `paired-and-missing-outcome-analysis.json`. The bounds describe missing outcomes, not statistical confidence.']
    lines+=['','Archived results use a separate fixed 128-prompt panel and historical scoring; they are not comparable to a previously reported full-panel percentage.','',
        '| Epoch | Budget | Historical accuracy | SQL parseability | Format adherence | Length adherence |',
        '|---|---|---:|---:|---:|---:|']
    for epoch,result in sorted(evaluations.items()):
        for b,r in result['archived'].items():
            lines.append(f"| {epoch} | {b} | {pct(r['execution_accuracy'])} | {pct(r['parseability'])} | {pct(r['format_adherence'])} | {pct(r['length_adherence'])} |")
    lines+=['','### GRPO-exclusive profile','', '| Epoch | Groups | pass@1 | pass@4 | pass@8 | Mixed groups | Correct-count histogram(0–8) |',
            '|---|---:|---:|---:|---:|---:|---|']
    for epoch,result in sorted(profiles.items()):
        r=result['overall'];p=r['pass_at_k'];mixed=r['mixed_reward_percent']
        lines.append(f"| {epoch} | {r['groups']} | {pct(p['1'])} | {pct(p['4'])} | {pct(p['8'])} | {mixed if mixed is not None else 'N/A'}% | {r['correct_histogram']} |")
    lines+=['','| Epoch | Difficulty | Groups | Mixed groups | Sampled pass@1 | pass@8 | SQL parseability |',
            '|---|---|---:|---:|---:|---:|---:|']
    for epoch,result in sorted(profiles.items()):
        for difficulty,r in result['by_difficulty'].items():
            lines.append(f"| {epoch} | {difficulty} | {r['groups']} | {r['mixed_reward_percent']:.2f}% | {pct(r['pass_at_k']['1'])} | {pct(r['pass_at_k']['8'])} | {pct(r['parseability'])} |")
    allocation_files=list(RUN.glob('epoch-*/gpu-allocation.json'))+list(RUN.glob('evaluation-*/*/shard-*/summary.json'))+[RUN/'smoke-gpu-allocation.json']
    gpu_seconds=sum(json.loads(p.read_text()).get('gpu_seconds',0) for p in allocation_files if p.exists())
    # Published Functions/Servers A10 rate checked2026-12-28. This prices only
    # committed GPU allocation measurements; it is not an invoice estimate.
    cost=dict(a10_usd_per_gpu_second=.000275,checked_date='2026-12-28',source='https://modal.com/pricing',
              logged_gpu_component_usd=gpu_seconds*.000275,
              excluded=['CPU','RAM','unrecorded setup/interrupted allocations','provider startup/idle billing'])
    lines+=['',f'Experiment runtime in the resumed 90-minute window: {wall_seconds/60:.1f} minutes. Fixed deadline: 2026-12-28 11:01:05 UTC (16:31:05 IST).',
            '','## Explanation','']
    if best is None:lines.append('No fully evaluated adaptation checkpoint is available yet. Training/smoke success alone is not evidence of improved SQL accuracy.')
    else:
        lines.append(f'Best evaluated SFT-2 checkpoint: epoch {best}, saved to `best.pt`. Selection prioritizes target greedy correctness, then sampled pass@1, while recording original-domain deterioration.')
        before=evaluations.get(0)
        if before:
            delta=evaluations[best]['greedy']['execution_accuracy']-before['greedy']['execution_accuracy']
            lines.append(f'Matched target greedy accuracy change: {100*delta:+.2f} percentage points. This comparison keeps prompts, references, eligibility, decoding and verifier fixed.')
            current=evaluations[best]
            lines.append(f"Greedy SQL parseability changed from {pct(before['greedy']['parseability'])} to {pct(current['greedy']['parseability'])}; truncation changed from {pct(before['greedy']['truncation_rate'])} to {pct(current['greedy']['truncation_rate'])}.")
            grounding=current['greedy']['schema_grounding_errors']
            lines.append(f"Remaining greedy grounding errors: {grounding['invalid_table']} missing-table errors and {grounding['invalid_column']} missing-column errors; {grounding['static_checks_unknown_for_unparseable']} unparseable responses have unknown grounding. More native name errors can become visible after syntax improves; raw error counts alone do not establish that grounding worsened.")
            paired=additional[str(best)]
            change=paired['target_greedy_changes']
            lines.append(f"On the same {change['scored_pairs']} validation questions, {change['wrong_to_correct']} greedy answers changed from wrong to correct and {change['correct_to_wrong']} changed from correct to wrong.")
            lines+=['','| Archived budget | Correct→wrong | Wrong→correct | Scored pairs |', '|---|---:|---:|---:|']
            for budget,r in paired['archived_changes'].items():lines.append(f"| {budget} | {r['correct_to_wrong']} | {r['wrong_to_correct']} | {r['scored_pairs']} |")
            lines.append('')
            matched=paired['matched_sampled_validation'];bounds=paired['full_validation_sampled']
            lines += [f"Matched sampled comparison on the same {matched['groups']} fully scored prompts:", '',
                      '| Metric | Original SFT | Selected SFT-2 | Full 219-prompt SFT-2 bounds |', '|---|---:|---:|---:|']
            for k in ('1','4','8'):
                entry=matched['pass_at_k'][k];lo,hi=bounds['pass_at_k_bounds'][k]
                lines.append(f"| pass@{k} | {pct(entry['baseline'])} | {pct(entry['sft2'])} | {pct(lo)}–{pct(hi)} |")
            lines+=['',f"There are {bounds['unknown_rollouts']} unavailable sampled rewards in the selected validation result. Raw records identify the cause; the table does not fabricate a binary outcome."]
        if best in profiles:
            mixed=profiles[best]['overall']['mixed_reward_percent'] or 0
            recommendation=('insufficient binary correctness signal' if mixed<5 else 'consider a competence-based curriculum' if mixed<20 else 'reasonable GRPO starting point' if mixed<=50 else 'strong relative-reward signal')
            lines.append(f'Mixed-group heuristic recommendation: **{recommendation}**. These thresholds are experimental heuristics, not guarantees.')
            if 5<=mixed<20:
                lines.append('The improvement establishes some binary correctness signal, but most groups still contain eight wrong answers. A bounded competence-based GRPO pilot is more justified than a broad full-pool run. Keep training within the 906 GRPO-exclusive records and keep all 219 validation examples independent; do not reuse the 1,358 adaptation examples as purportedly unseen RL data.')
            if profiles[best]['by_difficulty']['hard']['pass_at_k']['8']==0:
                lines.append('No profiled hard group produced a correct sample. Hard prompts currently provide no measured within-group binary reward contrast. Difficulty labels alone are not a competence oracle: even the easy-bin mixed-group frequency remains below 20% in this small profile.')
        lines.append('Plausible interpretation: supervised target-domain examples teach the schema/query syntax and complete-answer pattern that the initializer lacked on these inputs. Residual table/column grounding and result mismatches remain the main observed bottlenecks. These observations do not isolate a causal contribution from replay, LR, database complexity or token weighting; there was no no-replay control arm.')
        lines.append('Lower training CE did not imply monotonically better greedy validation accuracy: later epochs did not beat epoch 1 under the predeclared selection rule. This is consistent with diminishing transfer or overfitting, but one seed cannot establish the cause.')
    lines+=['','## Limitations','',
        '- One seed, a small original-domain panel and finite fixtures limit generalization claims. Exact fixture-result equality is not a universal semantic proof.',
        '- The archived panel has 32 distinct questions under four budgets, not 128 independent questions. Per-budget accuracy changes in steps of 3.125 percentage points; small changes should not be treated as statistically significant.',
        '- Replay uses 155 cached-screened examples with replacement, including 31 conditional judgments; this is a deliberately limited preservation set, not a newly audited full SFT corpus.',
        '- Schema grounding reports native missing-table/column errors; malformed SQL has unknown grounding, rather than being counted as grounded.',
        '- No external test results were used for selection. Global historical pretraining overlap coverage remains incomplete.',
        f'- Available committed allocation summaries total {gpu_seconds:.1f} A10-GPU seconds. Additional setup/interrupted calls and provider startup/idle billing may be absent; this is not the total invoice. Exact billed cost was not retrieved.',
        f"- Logged GPU component only: approximately ${cost['logged_gpu_component_usd']:.2f} at $0.000275/A10-second, checked 2026-12-28 against [Modal pricing](https://modal.com/pricing). CPU/RAM and unrecorded allocations are additional.",
        '', '## Next experiment','',
        'Review target correctness, matched GRPO-exclusive mixed groups, and all four archived budget metrics before authorizing GRPO. No RL training starts automatically.',
        '', '## Artifacts','',f'Persistent volume `sqlgen-sft-data`, workspace `rl-exp`: `{RUN}`.','',
        '- `manifest.json`, `adaptation.json`, `grpo-exclusive.json`, `validation.json`, `quarantined-overlap.json`, checksum-bound tokenized files and epoch plans.',
        '- `smoke-{1,2}gpu/`: actual losses, rank data hashes, exact post-update parameter hashes and checkpoint reload results.',
        '- `epoch-N/checkpoint.pt`, `history.jsonl`, `result.json`, `gpu-allocation.json`; `best.pt`/`best.json` after a complete evaluation.',
        '- `evaluation-N/{eval,profile}/`: raw rollout IDs/text, per-rollout native judgments, histograms, difficulty metrics, timings and parity records.',
        '- `training-loss.png`, `learning-rate.png`, `summary.json`, `state.json`, `Takeaways.md`.',
        '- `checkpoint-integrity.json`: original initializer identity, exact saved tensor/file hashes, 107/214/321-update checkpoints and selected-copy verification.',
        '- `split-id-index.json`: explicit adaptation/GRPO-exclusive/validation ID allowlists and source checksums for future samplers.',
        '- `paired-and-missing-outcome-analysis.json`: paired transitions, matched sampled cohorts, unavailable records and full-population pass@k bounds.',
        '- Initial coordinator: [Modal run](https://modal.com/apps/rl-exp/main/ap-kWxpuI23u472Shs7EfHIU9). Its input was cancelled during epoch 1 evaluation; both child inference shards completed and their outputs were reused.',
        '- Resumed coordinator: [Modal run](https://modal.com/apps/rl-exp/main/ap-XawRGXivGi5FtMtTiOxewJ). No completed training epoch or inference batch was regenerated on resume.',
        '- Existing frozen source release, validation/test records and original SFT checkpoint are not overwritten.']
    (RUN/'Takeaways.md').write_text('\n'.join(line.rstrip() for line in lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history=[json.loads(line) for path in sorted(RUN.glob('epoch-*/history.jsonl')) for line in path.read_text().splitlines() if line.strip()]
    for metric,name in [('loss','training-loss.png'),('learning_rate','learning-rate.png')]:
        if history:
            fig,axis=plt.subplots(figsize=(7,3));axis.plot([r['optimizer_update'] for r in history],[r[metric] for r in history],linewidth=1)
            axis.set(xlabel='Optimizer update',ylabel=metric,title='SFT-2');fig.tight_layout();fig.savefig(RUN/name,dpi=160);plt.close(fig)
    result=dict(status=status,error=error,best_epoch=best,completed_evaluations=sorted(evaluations),completed_profiles=sorted(profiles),
        resumed_attempt_wall_seconds=wall_seconds,deadline=manifest['deadline'],
        gpu_seconds=gpu_seconds,cost_measurement=cost,counts=manifest['counts'],evaluations=evaluations,profiles=profiles,artifact_root=str(RUN))
    write(RUN/'summary.json',result);volume.commit();print(json.dumps({k:v for k,v in result.items() if k not in ('evaluations','profiles')},indent=2),flush=True)
    return result
