"""D2 reports contain only the five evaluation groups selected by the user."""
import csv
import json
from pathlib import Path
import modal
from .train import image,volume
from .config import BASELINE_EVAL
from .metrics import evaluation_metrics
from .pass4 import aggregate_pass4

app=modal.App('sqlgen-d2-report')


@app.function(image=image,volumes={'/vol':volume},cpu=1,memory=2048,timeout=300)
def report(label,evaluation_name,with_pass4=True):
    """Write measured metrics; omitted sampling is never represented as zero.

    Greedy-only reports have a separate suffix so recovering this cheaper stage
    cannot overwrite an earlier report that also measured sampled pass@4.
    """
    volume.reload();source=Path('/vol/sft/evaluations')/evaluation_name
    rows=json.loads((source/'scored.json').read_text())
    baseline=json.loads((source.parent/BASELINE_EVAL/'scored.json').read_text())
    metrics=evaluation_metrics(rows,baseline)
    sampled=source.parent/(evaluation_name+'-pass4')
    if with_pass4:
        pass4=aggregate_pass4(json.loads((sampled/'scored.json').read_text()))
        if set(pass4)!={key for key in metrics if key.startswith('sql/')}:
            raise ValueError('pass@4 is missing SQL budget groups')
        for key,value in pass4.items():
            if metrics[key]['n']!=value['n']:raise ValueError('pass@4 and greedy prompt counts differ')
            metrics[key]['pass_at_4']=value['pass_at_4']
    manifest=json.loads((Path('/vol/sft/distillation/off_policy_kd')/label/'manifest.json').read_text())
    result=dict(metrics=metrics,initializer=manifest['resolved_settings']['initializer'],
        source_evaluation=str(source),baseline_evaluation=BASELINE_EVAL,
        pass4_evaluated=with_pass4,
        pass4_sampling=json.loads((sampled/'sampling.json').read_text()) if with_pass4 else None)
    report_name=evaluation_name if with_pass4 else evaluation_name+'-greedy'
    out=Path('/vol/sft/distillation/off_policy_kd')/label/'results'/report_name
    out.mkdir(parents=True,exist_ok=True)
    lines=['# D2 off-policy distillation','', '## Question','',
        'Does distillation improve the selected four-budget SFT checkpoint while preserving its behavior?',
        '', '## Prediction','',
        'SQL execution may improve; behavior retention and the effects of teacher errors remain uncertain.',
        '', '## Controlled settings','',
        'Filtered-high token-share SFT initializer, frozen Qwen 7B, custom student BPE, fixed responses, '
        '85/15 high/old input tokens. All sampled examples receive GOLD loss, with no hard CE.',
        '', '## Measured results','',
        '| Request | N | SQL accuracy / abstention proxy | Pass@4 | Format | Length adherence | Reasoning median/p90 | False abstention | Correct→wrong | Wrong→correct |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,s in metrics.items():
        accuracy=s.get('sql_execution_accuracy',s.get('abstention_correctness_proxy'))
        false=f"{100*s['false_abstention']:.2f}%" if 'false_abstention' in s else '—'
        pass_value=f"{100*s['pass_at_4']:.2f}%" if 'pass_at_4' in s else '—'
        lines.append(f"| {key} | {s['n']} | {100*accuracy:.2f}% | {pass_value} | {100*s['format_adherent']:.2f}% | {100*s['length_adherent']:.2f}% | {s['reasoning_tokens_median']}/{s['reasoning_tokens_p90']} | {false} | {s['correct_to_wrong']} | {s['wrong_to_correct']} |")
    lines += ['', '## Explanation','',
        'Changes are paired against the selected initializer on the same frozen prompts. '
        'Inspect transitions and adherence separately; no combined strict score is used.',
        '', '## Limitations','',
        'One seed, reused validation, fixture-result agreement and lexical abstention proxy. '
        'No equal-compute SFT-continuation control. Reasoning quantiles use parseable traces. '+
        ('Pass@4 uses four sampled completed SQL candidates (temperature 0.8, top-p 0.95, seed 42); '
         'it measures execution success, with format/length scored separately on greedy outputs.'
         if with_pass4 else 'Sampled pass@4 was not evaluated in this greedy-only recovery.'),
        '', '## Next experiment','',
        'Review the 2M screen before continuing with the same settings.',
        '', f'Source: {source}; initializer: {result["initializer"]}.']
    (out/'Takeaways.md').write_text('\n'.join(lines)+'\n')
    (out/'results.json').write_text(json.dumps(result,indent=2))
    fields=['request','n','sql_execution_accuracy','pass_at_4','format_adherent','length_adherent',
        'reasoning_tokens_median','reasoning_tokens_p90','abstention_correctness_proxy',
        'false_abstention','correct_to_wrong','wrong_to_correct']
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for key,s in metrics.items():writer.writerow(dict(request=key,**s))
    volume.commit();return str(out)
