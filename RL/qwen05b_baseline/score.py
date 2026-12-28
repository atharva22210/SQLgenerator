"""Score unchanged Qwen SQL with the same persistent native MySQL verifier."""
from collections import Counter
import hashlib
import json
import statistics
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image
from .common import OUT,SFT2,volume,write,verifier

app=modal.App('sqlgen-qwen05b-rl-score')
image=mysql_image.add_local_python_source('RL','SFT')


def summarize(groups,arm):
    """Aggregate one output-format arm; unknown verification is never zero."""
    from SFT.target_domain_adaptation.evaluate import parseable
    from SFT.target_domain_adaptation.analysis import full_population_bounds
    from RL.baseline_goldilocks.metrics import describe,pass_at_k
    samples=[s for g in groups for s in g['rollouts']]
    known=[s for s in samples if s[arm]['reward'] in (0,1)]
    complete=[g for g in groups if len(g['rollouts'])==8 and all(s[arm]['reward'] in (0,1) for s in g['rollouts'])]
    counts=[sum(s[arm]['reward'] for s in g['rollouts']) for g in complete]
    rendered='response' if arm=='strict' else 'normalized_response'
    bounds=full_population_bounds([dict(rollouts=[dict(reward=s[arm]['reward']) for s in g['rollouts']]) for g in groups])
    return dict(groups=len(groups),rollouts=len(samples),scored_rollouts=len(known),unavailable=len(samples)-len(known),
        execution_accuracy=sum(s[arm]['reward'] for s in known)/len(known) if known else None,
        parseability=sum(parseable(s[rendered]) for s in samples)/len(samples) if samples else None,
        completed_sampled_groups=len(complete),correct_histogram={str(c):counts.count(c) for c in range(9)},
        mixed_reward_percent=100*sum(0<c<8 for c in counts)/len(counts) if counts else None,
        pass_at_k={str(k):statistics.mean(pass_at_k(c,8,k) for c in counts) if counts else None for k in (1,4,8)},
        full_population_bounds=bounds,
        truncation_rate=sum(s['truncated'] for s in samples)/len(samples) if samples else None,
        response_tokens=describe([len(s['token_ids']) for s in samples]),
        response_characters=describe([len(s['response']) for s in samples]),
        missing_tables=sum(s[arm].get('failure_reason') in ('mysql_error_1146','mysql_error_1109') for s in samples),
        missing_columns=sum(s[arm].get('failure_reason')=='mysql_error_1054' for s in samples),
        failure_reasons=dict(Counter(s[arm].get('failure_reason') or ('matched' if s[arm]['reward']==1 else 'unknown') for s in samples)))


@app.function(image=image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=1200,scaledown_window=2)
def score():
    """Preserve raw and wrapper-only normalized scores; do not repair queries."""
    volume.reload()
    if (OUT/'metrics.json').exists():return json.loads((OUT/'metrics.json').read_text())
    panel=json.loads((OUT/'panel.json').read_text())
    batches=[json.loads(p.read_text()) for p in sorted((OUT/'generation').glob('batch-*.json'))]
    groups=[g for b in batches for g in b['groups']]
    if len(groups)!=len(panel) or {g['group_id'] for g in groups}!={g['group_id'] for g in panel}:
        raise ValueError('Qwen inference panel incomplete')
    service=verifier();latencies=[]
    import time
    for arm in ('strict','normalized'):
        field='response' if arm=='strict' else 'normalized_response'
        for split in ('validation','train'):
            pending=[]
            for group in groups:
                if group['split']!=split:continue
                for sample in group['rollouts']:
                    if arm=='normalized' and sample['normalized_response']==sample['response']:
                        sample[arm]=dict(sample['strict'])
                    else:pending.append((group,sample))
            for start in range(0,len(pending),128):
                selected=pending[start:start+128]
                items=[dict(example_id=g['example_id'],rollout_id=s['rollout_id'],response=s[field]) for g,s in selected]
                identity=hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()
                path=OUT/'scoring'/f'{arm}-{split}-{start:04d}.json'
                if path.exists():
                    previous=json.loads(path.read_text())
                    if previous['request_sha256']!=identity:raise ValueError('Cached judgment input changed')
                    results=previous['results']
                else:
                    before=time.perf_counter();results=service.verify_batch.remote(items,split=split)
                    elapsed=time.perf_counter()-before;latencies.append(elapsed)
                    write(path,dict(request_sha256=identity,results=results,seconds=elapsed));volume.commit()
                for (_,sample),item,result in zip(selected,items,results,strict=True):
                    if result['rollout_id']!=item['rollout_id']:raise ValueError('Verifier reordered responses')
                    sample[arm]=result
    metrics={}
    for arm in ('strict','normalized'):
        metrics[arm]={name:summarize([g for g in groups if g['arm']==selection],arm)
                      for name,selection in [('validation_greedy','greedy'),('validation_sampled','sampled'),('grpo_profile','profile')]}
        metrics[arm]['profile_by_difficulty']={d:summarize([g for g in groups if g['arm']=='profile' and g['difficulty']==d],arm)
                                             for d in ('easy','medium','hard')}
        metrics[arm]['validation_by_difficulty']={d:summarize([g for g in groups if g['arm']=='sampled' and g['difficulty']==d],arm)
                                                for d in ('easy','medium','hard')}
    from RL.baseline_goldilocks.metrics import describe
    manifest=json.loads((OUT/'manifest.json').read_text())
    metrics['manifest']=manifest;metrics['wrapper_normalized_rollouts']=sum(s['response']!=s['normalized_response'] for g in groups for s in g['rollouts'])
    metrics['runtime']=dict(generation=json.loads((OUT/'generation.json').read_text()),
        generated_tokens=sum(b['generated_tokens'] for b in batches),active_generation_seconds=sum(b['generation_seconds'] for b in batches),
        verifier_batch_seconds=describe(latencies))
    (OUT/'rollouts.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in groups))
    write(OUT/'metrics.json',metrics)
    before=json.loads((SFT2/'summary.json').read_text())
    def percent(x):return 'N/A' if x is None else f'{100*x:.2f}%'
    lines=['# Qwen2.5-Coder-0.5B-Instruct: RL dataset baseline','','## Question','',
        'Does a larger, unchanged instruction-tuned code model solve our frozen RL questions more reliably than the native50M checkpoints?',
        '', '## Prediction','',
        'Before measurement: native Qwen chat formatting should avoid the earlier custom-tag mismatch. Higher accuracy is plausible but is not assumed.',
        '', '## Controlled settings','',
        f"- Model: [{manifest['model']}](https://huggingface.co/{manifest['model']}), pinned revision `{manifest['revision']}`. Original public weights; no training.",
        '- Exact same219 validation questions/schemas and64 GRPO-exclusive profile prompts as SFT-2; original native50M prompt IDs are preserved as provenance.',
        '- Qwen uses its own tokenizer and chat template. The user content is unchanged; an SQL-only system instruction is added. No reference SQL or fixture rows are inserted into model input.',
        '- Greedy T=0 with one answer; sampled T=1/top_p=1/top_k=-1 with eight independent draws per prompt. A10 GPU, vLLM0.11.0, paged KV/prefix cache,64 active sequences and chunked prefill.',
        '-4096-token context and1536-token response cap, measured in Qwen tokens. These caps do not represent identical byte lengths under the native50M BPE.',
        '- Same persistent native MySQL verifier and sandbox restrictions. No reference revalidation, dataset filtering, schema retrieval, answer generation for training or weight updates.',
        '- Strict raw scoring is the primary protocol. A separate diagnostic removes only an entire SQL Markdown fence; it never changes SQL, chooses an answer from prose, or uses the reference.',
        '', '## Measured results','',
        '| Configuration | Validation greedy accuracy | Validation sampled pass@1 | pass@4 | pass@8 | Profile mixed groups |',
        '|---|---:|---:|---:|---:|---:|']
    for label,epoch in [('Original50M SFT',0),('Selected50M SFT-2',before['best_epoch'])]:
        r=before['evaluations'][str(epoch)];p=before['profiles'][str(epoch)]['overall']
        lines.append(f"| {label} | {percent(r['greedy']['execution_accuracy'])} | {percent(r['sampled']['pass_at_k']['1'])} | {percent(r['sampled']['pass_at_k']['4'])} | {percent(r['sampled']['pass_at_k']['8'])} | {p['mixed_reward_percent']:.2f}% |")
    for arm in ('strict','normalized'):
        r=metrics[arm];sample=r['validation_sampled'];profile=r['grpo_profile']
        lines.append(f"| Qwen0.5B {arm} | {percent(r['validation_greedy']['execution_accuracy'])} | {percent(sample['pass_at_k']['1'])} | {percent(sample['pass_at_k']['4'])} | {percent(sample['pass_at_k']['8'])} | {profile['mixed_reward_percent']:.2f}% |")
    lines+=['','Pass@k uses completely scored eight-sample groups only. Unknown verifier outcomes are reported separately and full-population bounds are stored in metrics.json; they are not converted to zero.',
        '', '| Qwen arm | Difficulty | Profile groups | Mixed groups | pass@1 | pass@8 | SQL parseability |',
        '|---|---|---:|---:|---:|---:|---:|']
    for arm in ('strict','normalized'):
        for d,r in metrics[arm]['profile_by_difficulty'].items():
            lines.append(f"| {arm} | {d} | {r['groups']} | {r['mixed_reward_percent']:.2f}% | {percent(r['pass_at_k']['1'])} | {percent(r['pass_at_k']['8'])} | {percent(r['parseability'])} |")
    lines+=['','## Explanation','',
        'A high score shows these questions are tractable for this larger pretrained model under the recorded prompt. A low score alone does not prove intrinsic dataset difficulty: model competence, SQL grounding, prompt conventions and finite-fixture scoring remain possible causes.',
        f"Wrapper-only normalization changed {metrics['wrapper_normalized_rollouts']} of2483 response strings. The strict/normalized gap isolates that packaging issue without SQL repair.",
        '', '## Limitations','',
        '- This is not an architecture-only comparison: model size, pretraining, instruction tuning, tokenizer and chat/system formatting differ. Possible public-benchmark pretraining overlap is unknown.',
        '- Same question/schema populations do not imply identical token budgets across vocabularies. Truncation rates and raw outputs are retained.',
        '- Native MySQL result equality on supplied fixtures is a correctness proxy, not a universal semantic proof. Unavailable outcomes and denominators remain explicit.',
        '- One checkpoint, one seed and64 profiled prompts; no prompt or temperature sweep. Actual provider billing was not retrieved.',
        '', '## Next experiment','',
        'Use the observed difference to decide whether grounding/curriculum work or a stronger teacher baseline is warranted. No further evaluation, data collection or training launches automatically.',
        '', '## Artifacts','',f'Workspace `rl-exp`, volume `sqlgen-sft-data`: `{OUT}`.','',
        '- `manifest.json`, `panel.json`: pinned source identities, exact native chat prompts and original50M prompt IDs.',
        '- `generation/batch-*.json`, `generation.json`: unchanged raw completions, token IDs, EOS/length stops and cache/timing statistics.',
        '- `scoring/*.json`, `rollouts.jsonl`, `metrics.json`: per-response native judgments, strict/normalized outcomes, histograms, difficulty statistics and missing-outcome bounds.',
        '- `Takeaways.md`: this analysis. Existing datasets and checkpoints remain unchanged.']
    (OUT/'Takeaways.md').write_text('\n'.join(lines)+'\n');volume.commit()
    print(json.dumps({arm:{k:v for k,v in metrics[arm].items() if k.startswith('validation_') and k not in ('validation_by_difficulty',)} for arm in ('strict','normalized')},indent=2),flush=True)
    return dict(status='completed',artifact_root=str(OUT),strict=metrics['strict']['validation_greedy'],
                sampled=metrics['strict']['validation_sampled'],profile=metrics['strict']['grpo_profile'])


@app.function(image=image,volumes={'/vol':volume},cpu=1,memory=2048,timeout=90,scaledown_window=2)
def conclude():
    """Interpret already saved measurements; no generation or verifier calls."""
    volume.reload();metrics=json.loads((OUT/'metrics.json').read_text())
    old=json.loads((SFT2/'summary.json').read_text());epoch=str(old['best_epoch'])
    qwen=metrics['strict'];greedy=qwen['validation_greedy'];sampled=qwen['validation_sampled'];profile=qwen['grpo_profile']
    baseline=old['evaluations'][epoch];before_profile=old['profiles'][epoch]['overall']
    correct=round(greedy['execution_accuracy']*greedy['scored_rollouts'])
    mixed=sum(v for k,v in profile['correct_histogram'].items() if 0<int(k)<8)
    positive=profile['completed_sampled_groups']-profile['correct_histogram']['0']
    lines=['## Dataset interpretation from this run','',
        f"The unchanged Qwen model answers **{correct}/{greedy['scored_rollouts']} validation questions correctly greedily ({100*greedy['execution_accuracy']:.2f}%)**, versus {100*baseline['greedy']['execution_accuracy']:.2f}% for the selected50M SFT-2 checkpoint. Sampled validation pass@1 is {100*sampled['pass_at_k']['1']:.2f}% and pass@8 is {100*sampled['pass_at_k']['8']:.2f}%.",
        '',f"On exactly the same64 GRPO-exclusive prompts, Qwen produces **{mixed}/64 mixed groups ({profile['mixed_reward_percent']:.2f}%)**, versus {before_profile['mixed_reward_percent']:.2f}% for SFT-2. It finds at least one correct answer for {positive}/64 prompts; {profile['correct_histogram']['8']} groups have eight correct answers. These64 groups have no unavailable rewards.",
        '',f"The dataset is therefore **challenging but tractable for this larger pretrained model**. It is not a universally zero-reward benchmark. The native50M model still has a substantial capability/domain-grounding gap. This does not prove that changing parameter count alone would close it, because pretraining and prompting also differ.",
        '',f"Greedy Qwen SQL is parseable in {100*greedy['parseability']:.2f}% of responses, with no greedy truncation. Its remaining failures include {greedy['missing_tables']} missing-table errors, {greedy['missing_columns']} missing-column errors and {greedy['failure_reasons'].get('execution_result_mismatch',0)} executed result mismatches. Thus syntactic validity is much stronger than reference correctness; schema grounding remains a major bottleneck.",
        '',f"Code-fence normalization leaves greedy accuracy unchanged at {100*metrics['normalized']['validation_greedy']['execution_accuracy']:.2f}% and raises sampled pass@1 to {100*metrics['normalized']['validation_sampled']['pass_at_k']['1']:.2f}%. Packaging is not the main explanation for the score gap.",
        '', 'These results support a GRPO starting point for Qwen under the earlier mixed-group heuristic, but do not establish readiness for the50M model on the full pool. No model weights, dataset records or reward-verifier policies were changed.']
    path=OUT/'Takeaways.md';text=path.read_text();marker='## Dataset interpretation from this run'
    if marker in text:text=text.split(marker,1)[0].rstrip()+'\n'
    path.write_text(text.rstrip()+'\n\n'+'\n'.join(lines)+'\n');volume.commit()
    result=dict(greedy_correct=correct,greedy_total=greedy['scored_rollouts'],
                validation_greedy=greedy['execution_accuracy'],validation_sampled_pass_at_k=sampled['pass_at_k'],
                profile_mixed_groups=mixed,profile_groups=64,profile_mixed_percent=profile['mixed_reward_percent'])
    print(json.dumps(result,indent=2),flush=True);return result
