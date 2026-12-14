"""Produce measured Markdown, CSV and a Pareto figure without hosted tracking."""
import csv
import json
from pathlib import Path
import modal
from .config import BASE, STAGE1_EVAL, NAIVE_EVAL
from SFT.sequential_behavioral_forgetting.protocol import summarize, forgetting

app = modal.App('sqlgen-forgetting-mitigation-report')
volume = modal.Volume.from_name('sqlgen-sft-data')
image = (modal.Image.debian_slim(python_version='3.13')
         .uv_pip_install('matplotlib==3.10.7')
         .add_local_python_source('SFT.catastrophic_forgetting_mitigation', 'SFT.sequential_behavioral_forgetting'))


def quality(summary):
    """Return high strict success and mean no/low strict retention as fractions."""
    return summary['sql/high']['strict_success'], (
        summary['sql/zero']['strict_success']+summary['sql/low']['strict_success'])/2


def accuracy_adherence_table(results):
    """Separate SQL execution accuracy from thinking-length adherence.

    Input summaries contain fractions for each requested budget; formatting
    them independently exposes correct SQL with over-budget reasoning.
    """
    lines = ['| Configuration | Zero SQL accuracy | Low SQL accuracy | High SQL accuracy | Zero adherence | Low adherence |',
             '|---|---:|---:|---:|---:|---:|']
    for result in results:
        summary = result['summary']
        values = [summary['sql/'+b]['correct'] for b in ('zero','low','high')]
        values += [summary['sql/'+b]['length_adherent'] for b in ('zero','low')]
        lines.append('| '+result['name']+' | '+' | '.join(f'{100*v:.2f}%' for v in values)+' |')
    return lines


def mechanism_summary(root):
    """Describe measured mechanism changes without turning correlation into cause."""
    before_path = root/'diagnostics/stage1/results.json'
    after_path = root/'diagnostics/naive_stage2/results.json'
    if not before_path.exists() or not after_path.exists(): return []
    before,after = [json.loads(p.read_text()) for p in (before_path,after_path)]
    lines = ['', '## Investigating why the naive model forgot', '',
        'The following probes were frozen by stable hash before inspecting mitigation failures. These complement behavioral accuracy; they do not uniquely identify a training cause.',
        '', '| Fixed Stage 1 target component | Stage 1 NLL/token | Naive Stage 2 NLL/token | Change |',
        '|---|---:|---:|---:|']
    for budget in ('zero','low'):
        key='baseline_correct_adherent/sql/'+budget
        for component in ('format','reasoning','sql'):
            a,b = before['component_nll'].get(key,{}).get(component),after['component_nll'].get(key,{}).get(component)
            if a is not None and b is not None:
                lines.append(f'| {budget}: {component} | {a:.4f} | {b:.4f} | {b-a:+.4f} |')
    lines += ['', f"Mean budget-marker JS across matched instructions changed from {before['mean_budget_marker_js_nats']:.6f} to {after['mean_budget_marker_js_nats']:.6f} nats.",
        'A drop toward zero means that these three candidate budget-marker preferences became less sensitive to the requested budget. It does not mean the model ignores schemas or questions generally.',
        'Large format-loss increases alongside smaller SQL-loss increases support substantial response-policy drift. SQL NLL is measured given a fixed old prefix; it is an imitation diagnostic, not proof that SQL knowledge was erased. Equivalent SQL rewrites can also change target likelihood.',
        '', '### Local gradient interference', '',
        '| Old training probe versus high probe | Stage 1 cosine | Naive Stage 2 cosine |',
        '|---|---:|---:|']
    for task in ('sql/zero','sql/low','abstention/low'):
        lines.append(f"| {task} | {before['gradient_cosines'][task]['global']:.4f} | {after['gradient_cosines'][task]['global']:.4f} |")
    lines += ['', 'A negative cosine indicates locally opposing raw gradients on these fixed batches. Two examples per task are illustrative only; Muon and momentum transform the actual update, so raw cosine alone cannot establish the cause of forgetting.',
        '', '### SQL-prefix intervention', '',
        'For the same 48 zero-thinking questions, supply only the correct budget/SQL opening, without the answer. Compare SQL execution accuracy with unconstrained generation. A recovery shows that some output capability can be recovered through scaffolding; format adherence is mechanically affected and is not counted as an improvement here.']
    for name in ('stage1','naive_stage2'):
        path = root/'records'/name/'results.json'
        if path.exists():
            values = json.loads(path.read_text()).get('forced_prefix')
            if values:
                lines.append(f"- {name}: free {100*values['free_accuracy']:.2f}%, supplied opening {100*values['forced_accuracy']:.2f}%, change {values['change_pp']:+.2f} percentage points.")
    top = sorted(after['relative_weight_drift'].items(),key=lambda item:item[1],reverse=True)[:5]
    lines += ['', 'Largest relative parameter displacements: '+', '.join(f'{k}={v:.3f}' for k,v in top)+'.',
        'Parameter displacement is descriptive. It does not show which layer caused the observed behavior. Replay, adapter and weight-blend comparisons provide additional interventions, with their exposure/optimizer differences explicitly retained.']
    return lines


@app.function(image=image, volumes={'/vol':volume}, cpu=1, memory=2048, timeout=900)
def update(label: str, name: str, evaluation_name: str, settings: dict):
    """Write a per-arm takeaway and update the comparison using saved judgments.

    All percentages derive from individual predictions. Strict success is
    recomputed for old baselines too, keeping historical scoring compatible.
    No winner is inferred from frozen-backbone retention alone: high-budget
    acquisition must also be visible. Single-seed results remain provisional.
    """
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    volume.reload()
    root = BASE/label
    out = root/'records'/name
    out.mkdir(parents=True,exist_ok=True)
    path = Path('/vol/sft/evaluations')/evaluation_name
    rows = json.loads((path/'scored.json').read_text())
    baseline = json.loads((path.parent/STAGE1_EVAL/'scored.json').read_text())
    summary = summarize(rows)
    delta = forgetting(baseline,rows)
    high, old = quality(summary)
    result = dict(name=name, settings=settings, summary=summary, forgetting=delta,
                  high_strict_success=high, old_strict_retention=old,
                  source_evaluation=str(path), single_seed=True)
    training = Path('/vol/sft/runs')/f'mitigation-{label}-{name}'
    if (training/'history.jsonl').exists():
        history = [json.loads(line) for line in (training/'history.jsonl').read_text().splitlines()]
        previous = 0
        seconds = 0.
        for row in history:
            seconds += (row['non_padding_tokens']-previous)/row['perf/input_tokens_per_second']
            previous = row['non_padding_tokens']
        result['training'] = dict(updates=history[-1]['optimizer_update'],input_tokens=previous,
            measured_update_seconds=seconds,
            actual_source_input_tokens={k:history[-1].get(f'data/{k}_cumulative_tokens',0) for k in ('high','old','pretrain')},
            actual_source_supervised_tokens={k:sum(r.get(f'data/{k}_supervised_tokens',0) for r in history) for k in ('high','old','pretrain')},
            fraction_updates_clipped=sum(r.get('train/clipped',0) for r in history)/len(history))
    (out/'results.json').write_text(json.dumps(result,indent=2))
    lines = [f'# {name}', '', '## Question', '',
        'Can this configuration acquire high-thinking behavior while retaining no/low SQL and abstention?',
        '', '## Prediction', '',
        'Replay may best retain old behavior; adapters and weight blends may trade acquisition for retention. These were unmeasured predictions.',
        '', '## Controlled settings', '', '```json',json.dumps(settings,indent=2),'```',
        '', 'Same Stage 1 initializer, tokenizer, context, held-out questions and MySQL fixtures. Training arms use 8M input tokens and seed 42.',
        '', '## Measured results', '',
        '| Request | N | SQL/result or abstention proxy | Budget adherence | Format adherence | Strict success |',
        '|---|---:|---:|---:|---:|---:|']
    for key,values in summary.items():
        lines.append(f"| {key} | {values['n']} | {100*values['correct']:.2f}% | {100*values['length_adherent']:.2f}% | {100*values['format_adherent']:.2f}% | {100*values['strict_success']:.2f}% |")
    lines += ['', '## Explanation', '',
        f'High-thinking strict success is {100*high:.2f}%; mean no/low strict success is {100*old:.2f}%.',
        'A configuration that preserves old outputs but fails high-format acquisition has not solved both tasks.',
        'Paired correct-to-wrong and wrong-to-correct counts are retained in results.json; net accuracy alone can hide individual failures.']
    if 'training' in result:
        lines += ['', 'Actual training exposure and update-only timing (excludes loading, exports, inference and CPU judgment):',
                  '', '```json', json.dumps(result['training'],indent=2),'```']
    diagnostics = root/'diagnostics'/name/'results.json'
    if diagnostics.exists():
        diag = json.loads(diagnostics.read_text())
        (out/'diagnostics.json').write_text(json.dumps(diag,indent=2))
        lines += ['', f"Budget-marker instruction sensitivity (JS, nats): {diag['mean_budget_marker_js_nats']:.6f}.",
            'The diagnostic JSON separates fixed old-response NLL into format, reasoning and SQL, records relative layer drift, and reports fixed-training-batch gradient cosines.',
            'These measurements support explanations but do not identify a unique cause by themselves.']
    forced_path = path.parent/(evaluation_name+'-forced-sql')/'scored.json'
    if forced_path.exists():
        forced = json.loads(forced_path.read_text())
        lookup = {r['id']:r for r in rows}
        free = sum(lookup[r['id']]['correct'] for r in forced)/len(forced)
        constrained = sum(r['correct'] for r in forced)/len(forced)
        result['forced_prefix'] = dict(n=len(forced),free_accuracy=free,forced_accuracy=constrained,
                                      change_pp=100*(constrained-free))
        lines += ['', f'On the matched {len(forced)}-question intervention subset, free SQL accuracy was {100*free:.2f}% and accuracy after supplying the SQL-only opening was {100*constrained:.2f}%.',
            'Only SQL accuracy is interpretable here: the supplied prefix mechanically fixes part of the format. This is a scaffolding intervention, not an ordinary benchmark improvement.']
    lines += ['', '## Limitations', '',
        'One training seed; reused validation panel; one populated fixture per SQL question. Abstention is a lexical missing-context proxy. Gradient probes use two fixed training examples per task and are illustrative, not population estimates.',
        'Replay changes high-data exposure at fixed total tokens; LoRA recipes also change optimizer/update parameterization. Adapter base weights being frozen does not ensure retention with the adapter active.',
        '', '## Next experiment', '',
        'Inspect the acquisition/retention tradeoff. Confirm small differences with another seed before making a strong ranking claim.']
    (out/'Takeaways.md').write_text('\n'.join(lines)+'\n')
    (out/'results.json').write_text(json.dumps(result,indent=2))
    probe_manifest = json.loads((root/'diagnostics/probes.json').read_text())
    readable_path = root/'diagnostics/readable_prompts.json'
    readable = json.loads(readable_path.read_text()) if readable_path.exists() else {}
    old_lookup,current_lookup = {r['id']:r for r in baseline},{r['id']:r for r in rows}
    examples = ['# Fixed matched examples', '',
        'The first two frozen diagnostic question IDs are shown under zero and low. These examples were not selected for a dramatic failure. Text displays are bounded excerpts; complete outputs remain in scored.json.', '']
    for source in probe_manifest['selected_sql_questions'][:2]:
        for budget in ('zero','low'):
            key = f'sql:{source}:{budget}'
            before,after = old_lookup[key],current_lookup[key]
            examples += [f'## {key}', '', '```text',readable.get(key,'Prompt stored on the Modal volume.')[:2400],'```',
                '', f"Stage 1: correct={before['correct']}, budget_adherent={before['length_adherent']}",
                '', '```text',before['text'][:2400],'```',
                '', f"Current: correct={after['correct']}, budget_adherent={after['length_adherent']}",
                '', '```text',after['text'][:2400],'```','']
    (out/'examples.md').write_text('\n'.join(examples))
    all_results = [json.loads(p.read_text()) for p in sorted((root/'records').glob('*/results.json'))]
    overview = ['# Catastrophic forgetting mitigation', '',
        'Measured validation comparison; one seed. SQL accuracy measures MySQL result correctness. Adherence means thinking-length adherence, including the required presence or absence of a thinking block. It is separate from format adherence and SQL correctness.', '']
    overview += accuracy_adherence_table(all_results)
    overview += ['', 'Each experiment has its own records/<name>/Takeaways.md, results.json and diagnostic source links.',
        'The tradeoff figure compares validation results; selecting a configuration on this panel does not constitute an untouched test result.']
    overview += mechanism_summary(root)
    (root/'Takeaways.md').write_text('\n'.join(overview)+'\n')
    with (root/'comparison.csv').open('w') as file:
        writer = csv.writer(file)
        writer.writerow(['configuration','high_strict_success','mean_no_low_strict_success'])
        for r in all_results: writer.writerow([r['name'],r['high_strict_success'],r['old_strict_retention']])
    fig,ax = plt.subplots(figsize=(9,6))
    for r in all_results:
        x,y = 100*r['old_strict_retention'],100*r['high_strict_success']
        ax.scatter(x,y)
        ax.annotate(r['name'],(x,y),fontsize=7,xytext=(4,4),textcoords='offset points')
    ax.set(xlabel='Mean no/low strict success (%)', ylabel='High-thinking strict success (%)',
           xlim=(-2,102),ylim=(-2,102),title='Acquisition versus retention — one seed, frozen validation panel')
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(root/'acquisition_retention.svg')
    fig.savefig(root/'acquisition_retention.png',dpi=160)
    plt.close(fig)
    volume.commit()
    print(f'Recorded {name}: high={high:.4f}, no/low={old:.4f}',flush=True)
    return result
