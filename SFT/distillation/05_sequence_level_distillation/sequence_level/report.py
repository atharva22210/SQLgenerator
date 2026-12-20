"""Project the shared MySQL journals onto comparable analytical metrics."""
import csv
import json
from pathlib import Path
from SFT.distillation.off_policy_kd.metrics import evaluation_metrics
from SFT.distillation.off_policy_kd.pass4 import aggregate_pass4

def write_report(root,baseline_root,destination):
    """Read completed greedy/pass4 artifacts; never infer pass@4 from mean accuracy."""
    root,baseline_root,destination=map(Path,(root,baseline_root,destination))
    rows=json.loads((root/'scored.json').read_text())
    baseline=json.loads((baseline_root/'scored.json').read_text())
    metrics=evaluation_metrics(rows,baseline)
    sampled=aggregate_pass4(json.loads((root.parent/(root.name+'-pass4')/'scored.json').read_text()))
    for key,value in sampled.items():
        if metrics[key]['n']!=value['n']:raise ValueError('Greedy/pass4 prompt panels differ')
        metrics[key]['pass_at_4']=value['pass_at_4']
    destination.mkdir(parents=True,exist_ok=True)
    result=dict(metrics=metrics,evaluation=str(root),baseline=str(baseline_root))
    (destination/'results.json').write_text(json.dumps(result,indent=2))
    fields=['request',*sorted(set().union(*(r.keys() for r in metrics.values())))]
    with (destination/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for key,row in metrics.items():writer.writerow(dict(request=key,**row))
    lines=['# Sequence-level distillation evaluation','','## Question','',
        'Does complete-text distillation improve the unchanged SFT initializer?',
        '', '## Prediction','', 'Improvement and retention remain empirical questions.',
        '', '## Controlled settings','',f'Paired panel: {root}; initializer panel: {baseline_root}.',
        '', '## Measured results','',
        '| Budget/type | N | SQL accuracy / abstention proxy | Pass@4 | Format | Length | Reasoning median/p90 | Correct→wrong | Wrong→correct |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,m in metrics.items():
        accuracy=m.get('sql_execution_accuracy',m.get('abstention_correctness_proxy'))
        pass4=f"{100*m['pass_at_4']:.2f}%" if 'pass_at_4' in m else '—'
        lines.append(f"| {name} | {m['n']} | {100*accuracy:.2f}% | {pass4} | {100*m['format_adherent']:.2f}% | {100*m['length_adherent']:.2f}% | {m['reasoning_tokens_median']}/{m['reasoning_tokens_p90']} | {m['correct_to_wrong']} | {m['wrong_to_correct']} |")
    lines+=['','## Explanation','','Inspect paired correctness changes alongside response behavior.',
        '', '## Limitations','', 'Single seed; fixture agreement is not proof of semantic equivalence. '
        'Abstention correctness is a lexical proxy. This panel does not establish independent OOD performance.',
        '', '## Next experiment','', 'Review retained behavior before extending training.']
    (destination/'Takeaways.md').write_text('\n'.join(lines)+'\n')
    return result
