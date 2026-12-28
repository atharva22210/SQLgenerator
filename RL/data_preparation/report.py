"""Publish reviewable dataset splits and an honest source-quality report."""
from collections import Counter
import json
from pathlib import Path
from .sources import rows, save, jsonl, digest
from .dedup import split


def finalize(root, commit=lambda: None):
    """Reject known failures, label unreviewed records, and stop for human review.

    A source audit evaluates at most 100 examples. Remaining records retain an
    explicit not_reviewed semantic status. No hidden full-dataset judging occurs.
    """
    root = Path(root)
    preparation = json.loads((root/'preparation.json').read_text())
    primary = {r['example_id']:r for _,r in rows(root/'audit/primary.jsonl')}
    secondary = {r['example_id']:r for _,r in rows(root/'audit/secondary.jsonl')}
    executions = {r['example_id']:r for _,r in rows(root/'execution/results.jsonl')}
    examples = {r['example_id']:r for _,r in rows(root/'audit/examples.jsonl')}
    source_stats = {}
    for source in sorted({r['source'] for r in primary.values()}):
        values = [r for r in primary.values() if r['source']==source]
        comparisons = [(r,secondary[r['example_id']]) for r in values if r['example_id'] in secondary]
        correct_subset = [(a,b) for a,b in comparisons if a['verdict']=='correct']
        source_stats[source] = dict(audited=len(values), verdicts=dict(Counter(r['verdict'] for r in values)),
            observed_incorrect_rate=sum(r['verdict']=='incorrect' for r in values)/len(values),
            observed_uncertain_rate=sum(r['verdict']=='uncertain' for r in values)/len(values),
            second_judge_cases=len(comparisons), agreement=sum(a['verdict']==b['verdict'] for a,b in comparisons)/len(comparisons) if comparisons else None,
            accepted_sample_second_judge_cases=len(correct_subset),
            accepted_sample_agreement=sum(a['verdict']==b['verdict'] for a,b in correct_subset)/len(correct_subset) if correct_subset else None)
    retained, quarantine = [], []
    for _, original in rows(root/'prepared/candidates.jsonl'):
        row = dict(original)
        row['validation'] = dict(original['validation'])
        result = executions.get(row['example_id'])
        if result:
            row['validation'].update(result)
            row['validation'].pop('example_id',None)
            row['validation'].pop('source',None)
            if result['execution_status'].endswith('_failed'):
                quarantine.append(dict(reason=result['execution_status'], record=row))
                continue
        first = primary.get(row['example_id'])
        second = secondary.get(row['example_id'])
        if first:
            row['validation']['primary_judge'] = first
            if second:
                row['validation']['secondary_judge'] = second
            accepted = (first['verdict']=='correct' and (second is None or second['verdict']=='correct')) or (
                first['verdict']=='uncertain' and second is not None and second['verdict']=='correct')
            if not accepted:
                quarantine.append(dict(reason='semantic_audit_incorrect_or_uncertain', record=row))
                continue
            row['validation']['semantic_status'] = 'accepted_in_model_audit_sample'
        retained.append(row)
    training, validation = split(retained)
    # Every selected reserve with supplied population data was execution-checked
    # before this final sampling pass. Others retain an explicit unchecked label.
    jsonl(root/'train.jsonl', training)
    jsonl(root/'validation.jsonl', validation)
    jsonl(root/'quarantined.jsonl', quarantine)
    def distribution(values):
        return dict(n=len(values), sources=dict(Counter(r['source'] for r in values)),
                    difficulty=dict(Counter(r['difficulty'] for r in values)),
                    execution=dict(Counter(r['validation']['execution_status'] for r in values)),
                    semantics=dict(Counter(r['validation']['semantic_status'] for r in values)))
    report = dict(status='prepared_for_review', train=distribution(training), validation=distribution(validation),
        source_audits=source_stats, quarantine_count=len(quarantine), preparation=preparation,
        quality_review_required=any(s['verdicts'].get('incorrect',0) or s['verdicts'].get('uncertain',0) for s in source_stats.values()),
        limitations=['Only up to 100 examples per source received semantic judging.',
            'Judge confidence is uncalibrated and judge agreement is not proof of correctness.',
            'Historical pretraining records are unavailable in this workspace. No pretraining-disjointness guarantee.',
            'DataFramer is officially test-only and is kept out of training.',
            'Difficulty is estimated from SQL structure, not reasoning length.',
            'Finite schema fingerprints and lexical near matching cannot rule out all paraphrases or renamed tasks.'],
        api_usage=dict(calls=0, cost_usd=0., models='Self-hosted Qwen32B and independent-family DeepSeek16B'),
        compute_usage='Read per-stage duration metadata. GPU/CPU compute uses Modal credits and is not free.',
        next_step='Review source audit findings before any broader validation or RL training')
    save(root/'report.json', report)
    lines = ['# RL dataset preparation', '', '## Question', '',
             'Can the proposed sources supply a distinct MySQL dataset for RL?', '', '## Prediction', '',
             'Static checks and a small source audit may expose issues before training.', '',
             '## Controlled settings', '',
             'Pinned source revisions, seed42, official TRAIN-only candidates, schema-separated validation. '
             'At most100 semantic audit examples per available source. DataFramer remains official test data.', '',
             '## Measured results', '', f'Training examples: {len(training)}. Validation examples: {len(validation)}.', '',
             '| Source | Audited | Incorrect | Uncertain | Second-judge agreement |',
             '|---|---:|---:|---:|---:|']
    for source, stat in source_stats.items():
        agreement = 'unmeasured' if stat['agreement'] is None else f"{100*stat['agreement']:.1f}% ({stat['second_judge_cases']} cases)"
        lines.append(f"| {source} | {stat['audited']} | {stat['verdicts'].get('incorrect',0)} | {stat['verdicts'].get('uncertain',0)} | {agreement} |")
    lines.extend(['', '## Explanation', '',
        'Audit rates describe statically valid, deduplicated candidates. Unsampled records remain semantically unreviewed. '
        'Execution-valid SQL may still answer the wrong question. Read individual cached verdicts before attributing errors to a source.',
        '', '## Limitations', '', *['- '+item for item in report['limitations']], '', '## Next experiment', '', report['next_step']])
    (root/'Takeaways.md').write_text('\n'.join(lines)+'\n')
    outputs = {p.name: dict(bytes=p.stat().st_size,sha256=digest(p)) for p in
               [root/'train.jsonl',root/'validation.jsonl',root/'quarantined.jsonl',root/'report.json',root/'Takeaways.md']}
    save(root/'completion.json', dict(status='prepared_for_review', outputs=outputs,
         quality_review_required=report['quality_review_required'], rl_training_started=False))
    commit()
    return report
