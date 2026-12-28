"""Explain saved predictions through paired outcomes and observable failure types."""
from collections import Counter
import json
from .common import RUN,SOURCE,write


def analyze_saved():
    """Read existing predictions only; never run models, queries, or label checks.

    Difficulty/database/length slices are descriptive, not independent experiments.
    Representative examples are selected by outcome transition, not cherry-picked
    as evidence that an entire error category has been solved.
    """
    best=json.loads((RUN/'best.json').read_text())['epoch']
    rows={r['example_id']:r for r in json.loads((RUN/'validation.json').read_text())}
    def load(stage):
        return {g['example_id']:g['rollouts'][0] for g in
            (json.loads(s) for s in (RUN/f'evaluation-{stage}/eval/rollouts.jsonl').read_text().splitlines() if s.strip())
            if g['origin']=='target' and g['arm']=='greedy'}
    old=load(-2);new=load(best);transitions=Counter();by_difficulty={};by_database={};by_length={};examples={}
    from SFT.target_domain_adaptation.evaluate import summarize_groups
    selected_groups=[json.loads(s) for s in (RUN/f'evaluation-{best}/eval/rollouts.jsonl').read_text().splitlines() if s.strip()]
    selected_sampled=summarize_groups([g for g in selected_groups if g['origin']=='target' and g['arm']=='sampled'])
    sampled_by_difficulty={d:summarize_groups([g for g in selected_groups if g['origin']=='target'
        and g['arm']=='sampled' and g['difficulty']==d]) for d in ('easy','medium')}
    manifest=json.loads((RUN/'manifest.json').read_text())
    pool=manifest['difficulty']['grpo-exclusive'];weights={d:pool[d]/sum(pool.values()) for d in pool}
    profiles={};weighted={}
    for stage in (-2,best):
        path=RUN/f'evaluation-{stage}/profile/metrics.json'
        if not path.exists():continue
        profiles[stage]=json.loads(path.read_text())
        slices=profiles[stage]['by_difficulty']
        weighted[str(stage)]=dict(pool_weights=weights,
            mixed_reward_percent=sum(weights[d]*slices[d]['mixed_reward_percent'] for d in weights),
            pass_at_k={k:sum(weights[d]*slices[d]['pass_at_k'][k] for d in weights) for k in ('1','4','8')},
            interpretation='Stratified-profile estimate reweighted to the742-record pool; not a full-pool measurement')
    original_metrics=json.loads((RUN/'evaluation-0/eval/metrics.json').read_text())
    current_metrics=json.loads((RUN/f'evaluation-{best}/eval/metrics.json').read_text())
    paired=json.loads((RUN/'paired-analysis.json').read_text())[str(best)]['archive_vs_sft1']
    old_domain_changes={b:dict(baseline_accuracy=original_metrics['archived'][b]['execution_accuracy'],
        current_accuracy=current_metrics['archived'][b]['execution_accuracy'],
        delta=current_metrics['archived'][b]['execution_accuracy']-original_metrics['archived'][b]['execution_accuracy'],
        paired=paired[b]) for b in ('zero','low','medium','high')}
    for identity,row in rows.items():
        before=old[identity];after=new[identity];a=before.get('reward');b=after.get('reward')
        transition='unavailable' if a not in (0,1) or b not in (0,1) else ('correct' if a else 'wrong')+'_to_'+('correct' if b else 'wrong')
        transitions[transition]+=1
        item=dict(example_id=identity,difficulty=row['difficulty'],database_id=row.get('database_id'),
            question=row['question'],reference_sql=row['reference_sql'],
            sft2_response=before['response'],sft3_response=after['response'],
            sft2_reward=a,sft3_reward=b,sft2_failure=before.get('failure_reason'),sft3_failure=after.get('failure_reason'))
        if len(examples.setdefault(transition,[]))<5:examples[transition].append(item)
        length=len(row['prompt_ids']);length_bin='<=256' if length<=256 else '257-1024' if length<=1024 else '>1024'
        for target,key in [(by_difficulty,row['difficulty']),(by_database,str(row.get('database_id','unknown'))),(by_length,length_bin)]:
            entry=target.setdefault(key,dict(prompts=0,sft2_correct=0,sft3_correct=0,unavailable=0,transitions=Counter(),failures=Counter()))
            entry['prompts']+=1;entry['sft2_correct']+=a==1;entry['sft3_correct']+=b==1
            entry['unavailable']+=a not in (0,1) or b not in (0,1)
            failure=after.get('failure_reason') or ('matched' if b==1 else 'unavailable' if b is None else 'unspecified_failure')
            entry['transitions'][transition]+=1;entry['failures'][str(failure)]+=1
    from SFT.target_domain_adaptation.analysis import matched_sampled
    budget_comparisons=[]
    for source_stage,new_stage in [(1,2),(2,4),(3,6)]:
        new_path=RUN/f'evaluation-{new_stage}/eval/metrics.json'
        if not new_path.exists():continue
        before=json.loads((SOURCE/f'evaluation-{source_stage}/eval/metrics.json').read_text())
        after=json.loads(new_path.read_text())
        left=[json.loads(s) for s in (SOURCE/f'evaluation-{source_stage}/eval/rollouts.jsonl').read_text().splitlines() if s.strip()]
        right=[json.loads(s) for s in (new_path.parent/'rollouts.jsonl').read_text().splitlines() if s.strip()]
        cohort=matched_sampled([g for g in left if g['origin']=='target'],[g for g in right if g['origin']=='target'])
        cohort['pass_at_k']={k:dict(sft2=v['baseline'],sft3=v['sft2']) for k,v in cohort['pass_at_k'].items()}
        budget_comparisons.append(dict(sft2_epoch=source_stage,sft3_stage=new_stage,
            sft2_input_tokens=json.loads((SOURCE/f'epoch-{source_stage}/result.json').read_text())['last_metrics']['input_tokens'],
            sft3_input_tokens=json.loads((RUN/f'epoch-{new_stage}/result.json').read_text())['last_metrics']['input_tokens'],
            sft2_greedy=before['greedy']['execution_accuracy'],sft3_greedy=after['greedy']['execution_accuracy'],
            matched_sampled=cohort))
    result=dict(comparator='SFT-2 selected checkpoint vs selected SFT-3; same219 greedy prompts',
        best_stage=best,transitions=dict(transitions),by_difficulty=by_difficulty,by_database=by_database,by_prompt_length=by_length,
        representative_examples=examples,selected_sampled_overall=selected_sampled,
        selected_sampled_by_difficulty=sampled_by_difficulty,
        natural_pool_weighted_profile_estimates=weighted,
        original_domain_changes=old_domain_changes,
        approximately_budget_matched_comparisons=budget_comparisons)
    write(RUN/'error-analysis.json',result)
    report=RUN/'Takeaways.md';text=report.read_text()
    marker='\n## Saved-prediction and exposure audit\n'
    text=text.split(marker)[0]
    lines=[marker,'',f'Matched greedy transitions versus SFT-2 across all219 prompts: {dict(transitions)}.',
        '', '| Difficulty | Prompts | SFT-2 correct | SFT-3 correct | SFT-3 failure categories |',
        '|---|---:|---:|---:|---|']
    for d,r in by_difficulty.items():lines.append(f"| {d} | {r['prompts']} | {r['sft2_correct']} | {r['sft3_correct']} | {dict(r['failures'])} |")
    lines+=['','### What changed, and what still fails','',
        f"Relative to SFT-2, {transitions.get('wrong_to_correct',0)} target greedy answers became correct and {transitions.get('correct_to_wrong',0)} previously correct answers became wrong. The net gain therefore hides regressions.",
        'In the saved city/county example (`spiderman:031bffaf`), SFT-2 returned only city names; SFT-3 correctly joined `city` to `county_public_safety` and returned both names. In the Alex-name example (`spiderman:06b44df3`), SFT-2 correctly copied `%Alex%`, while SFT-3 corrupted the literal into an unterminated string. The course-code example (`spiderman:0327cc7c`) remained wrong: both models chose the wrong table and corrupted `ACCT-211`. These are concrete query construction and copying failures; improving wrapper format alone cannot fix them.',
        f"Medium validation greedy correctness changed from {by_difficulty['medium']['sft2_correct']}/{by_difficulty['medium']['prompts']} to {by_difficulty['medium']['sft3_correct']}/{by_difficulty['medium']['prompts']}, while easy changed from {by_difficulty['easy']['sft2_correct']}/{by_difficulty['easy']['prompts']} to {by_difficulty['easy']['sft3_correct']}/{by_difficulty['easy']['prompts']}. Gains do not establish uniform improvement across database/difficulty slices."]
    worst=min(old_domain_changes,key=lambda b:old_domain_changes[b]['delta']);change=old_domain_changes[worst];counts=change['paired']
    lines+=['',f"On the original-domain panel, the largest accuracy drop versus SFT-1 was {worst}: {100*change['baseline_accuracy']:.2f}% → {100*change['current_accuracy']:.2f}%, with {counts['correct_to_wrong']} correct→wrong and {counts['wrong_to_correct']} wrong→correct transitions. Format adherence at the selected checkpoint remained100% in all four budgets. Preserved formatting is not the same as preserved query correctness; each budget has only32 questions, so uncertainty is substantial."]
    def pct(value):return 'unavailable' if value is None else f'{100*value:.2f}%'
    lines+=['','| Selected SFT-3 validation difficulty | Fully scored sampled groups | pass@1 | pass@4 | pass@8 |',
        '|---|---:|---:|---:|---:|']
    for d,r in sampled_by_difficulty.items():
        p=r['pass_at_k'];lines.append(f"| {d} | {r['eight_sample_groups']} | {pct(p['1'])} | {pct(p['4'])} | {pct(p['8'])} |")
    histogram=selected_sampled['correct_histogram'];scored=selected_sampled['eight_sample_groups']
    if scored:
        lines+=['',f"Selected-checkpoint stochastic validation: {histogram['0']}/{scored} completely scored prompt groups had eight wrong answers; {histogram['8']}/{scored} had eight correct answers. Mixed-reward frequency was {selected_sampled['mixed_reward_percent']:.2f}%.",
            'This describes how concentrated success is: a better average score does not by itself establish that most prompts provide useful within-group binary reward contrast. Greedy accuracy and temperature-one sampling measure different decoding policies.']
    if best in profiles:
        profile=profiles[best];overall=profile['overall'];slices=profile['by_difficulty']
        lines+=['','### Interpreting the matched Goldilocks result','',
            f"Selected SFT-3: {overall['correct_histogram']['0']}/128 all-wrong groups, {overall['correct_histogram']['8']}/128 all-correct groups, and {round(overall['mixed_reward_percent']*128/100)}/128 mixed groups. All {overall['rollouts']} rewards were scored; unavailable={overall['unavailable']}.",
            f"Easy mixed frequency: {slices['easy']['mixed_reward_percent']:.2f}% ({slices['easy']['eight_sample_groups']} groups); medium: {slices['medium']['mixed_reward_percent']:.2f}% ({slices['medium']['eight_sample_groups']} groups). Dataset difficulty is not the same thing as model-specific reward usefulness.",
            f"The diagnostic intentionally sampled90 easy/38 medium, whereas the full GRPO pool has {pool}. Its natural-pool weighted mixed-frequency estimate is {weighted[str(best)]['mixed_reward_percent']:.2f}%. This is an estimate from the stratified sample, not another evaluation or evidence from all742 prompts.",
            f"Of the profiled responses, {overall['schema_grounding_errors']['invalid_table']+overall['schema_grounding_errors']['invalid_column']}/{overall['rollouts']} had native missing-table/column errors, SQL parseability was {100*overall['parseability']:.2f}%, and truncation was {100*overall['truncation_rate']:.2f}%. The observed bottleneck is query grounding/correctness, rather than widespread response truncation.",
            'The change is not a controlled causal test of removing hard examples: sampling repetitions, training-token budget and the LR schedule also differ from SFT-2. A small number of newly mixed groups is useful evidence of progress, not proof of broad GRPO readiness.']
        if overall['mixed_reward_percent']<20:
            lines+=['','Recommendation: do not launch a broad uniform GRPO run from this result. If the team chooses to proceed, first review a bounded capability-focused pilot and its sampling cost; the medium slice has only38 measured groups and46 available records, so repeated sampling can overfit quickly. No curriculum or model weights were changed after seeing this profile.']
    lines+=['','### Approximately matched training-token comparisons','',
        '| SFT-2 input tokens | SFT-3 input tokens | SFT-2 greedy | SFT-3 greedy | Same fully scored sampled groups | SFT-2 pass@1 | SFT-3 pass@1 |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for r in budget_comparisons:
        p=r['matched_sampled']['pass_at_k']['1']
        lines.append(f"| {r['sft2_input_tokens']:,} | {r['sft3_input_tokens']:,} | {100*r['sft2_greedy']:.2f}% | {100*r['sft3_greedy']:.2f}% | {r['matched_sampled']['groups']} | {100*p['sft2']:.2f}% | {100*p['sft3']:.2f}% |")
    lines+=['','These token budgets are close, not identical. SFT-2 used epoch passes and a three-epoch LR schedule; SFT-3 uses replacement sampling and a 6M-token schedule. The comparison cannot causally isolate removal of hard examples.']
    exposure_path=RUN/'repetition-statistics.json'
    if exposure_path.exists():
        exposure=json.loads(exposure_path.read_text())['epoch-'+str(best)]
        lines+=['','### Actual exposure at the selected checkpoint','',
            '| Source | Pool | Unique seen | Presentations | Median repeats over pool | p90 repeats | Maximum repeats | Input-token share | Supervised-token share |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for source in ('easy','medium','replay'):
            r=exposure[source];q=r['repetition']
            lines.append(f"| {source} | {r['pool_size']} | {r['unique_seen']} | {r['presentations']} | {q['median']:.1f} | {q['p90']:.1f} | {q['maximum']} | {100*exposure['input_token_shares'][source]:.2f}% | {100*exposure['supervised_token_shares'][source]:.2f}% |")
        lines+=['',f"Actual selected-checkpoint replay budget presentations: {exposure['replay_budget_presentations']}.",
            'The draw ratio is not the loss ratio: prompt tokens do not receive CE, while longer replay completions contribute more supervised tokens. This exposure table describes weighting; it does not prove which source caused an accuracy change.']
    lines+=['','`error-analysis.json` contains per-database outcomes and up to five examples per transition with full questions, references and both model responses. These records support inspection of remaining grounding, result and syntax failures without rerunning evaluation.',
        '','The preservation panel covers SQL questions across four thinking budgets. It does not measure the entire original SFT task distribution or establish preserved abstention behavior.',
        '','`checkpoint-integrity.json` verifies original initializer identity, every saved tensor/file hash, DDP replica agreement, Adam step counters and the selected exact copy. `repetition-statistics.json` derives actual input and supervision shares from checkpoint presentation counters. No model weights were changed by this audit.']
    report.write_text('\n'.join(line.rstrip() for line in (text+'\n'.join(lines)).splitlines())+'\n')
    return result
