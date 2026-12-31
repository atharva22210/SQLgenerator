"""Build an offline dashboard from downloaded runs and corrected validation scores."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from RL.full_cycle.investigate import STYLE, COLORS, figure_card, table
from RL.full_cycle.report import build_report
from .compare import compare
from .schedule import BUDGETS, pair, scores_after
from .signal import draw

STEPS = (0, 24, 48, 72, 96)
SLICES = ['Overall', 'Gretel', 'Shop SQL', *[b.title() for b in BUDGETS]]


def load(path):
    return json.loads(path.read_text())


def sampled(folder, name):
    """Read counts from the corrected panels, or the original eight fresh answers."""
    corrected = folder / 'rechecked' / name
    rows = load(corrected) if corrected.exists() else load(folder/name)['records']
    counts = {}
    for row in rows:
        rewards = row['rewards'] if 'rewards' in row else [a['reward'] for a in row['answers']]
        if len(rewards) != 8 or pair(row) in counts:
            raise ValueError('Expected eight answers per unique validation pair')
        counts[pair(row)] = None if None in rewards else sum(rewards)
    return counts


def interval(keys, deltas):
    """Bootstrap paired changes by question so four related budgets stay together."""
    summed = Counter()
    for (question, _), change in zip(keys, deltas, strict=True):
        summed[question] += change
    weights = Counter(k[0] for k in keys)
    draws = np.random.default_rng(42).integers(len(summed), size=(10000, len(summed)))
    changes = np.array(list(summed.values()))[draws].sum(1)
    sizes = np.array([weights[k] for k in summed])[draws].sum(1)
    return np.percentile(100 * changes / sizes, [2.5, 97.5]).tolist()


def validation(folder):
    """Match greedy and sampled scores by question and budget, never by file order."""
    panels = {}
    for step in STEPS:
        rows = load(folder/f'valid-{step:03}.json')
        greedy = {pair(r): r['correct'] for r in rows}
        name = ('baseline/' if step == 0 else '') + f'probe-{step:03}-full.json'
        counts = sampled(folder, name)
        if len(greedy) != 1000 or greedy.keys() != counts.keys() or None in greedy.values():
            raise ValueError('Incomplete validation manifest')
        panels[step] = greedy, counts
    keys = sorted(panels[0][0])
    if any(set(keys) != g.keys() for g, _ in panels.values()):
        raise ValueError('Checkpoint panels differ')
    sources = {pair(r): r['source'] for r in rows}
    if len({q for q, _ in keys}) != 250 or set(keys) != {(q, b) for q, _ in keys for b in BUDGETS}:
        raise ValueError('Expected the same 250 questions at all four budgets')
    # For a strict trajectory exclude a pair everywhere if even one checkpoint
    # has an unresolved verdict. Keep every greedy case and the original rates.
    common = {k for k in keys if all(c[k] is not None for g, c in panels.values())}
    initial = panels[0][1]
    adaptive = sampled(folder, 'baseline/probe-096-full.json')
    result = compare(initial, adaptive, panels[96][1])
    points = []
    for label in SLICES:
        subset = [k for k in keys if label in ('Overall', k[1].title(),
                  'Shop SQL' if sources[k] == 'shop_sql' else 'Gretel')]
        previous = panels[0][0]
        for step, (g, c) in panels.items():
            valid = [k for k in subset if c[k] is not None]
            hard = [k for k in valid if initial[k] == 0]
            fixed = [k for k in subset if k in common]
            points.append(dict(slice=label, step=step, cases=len(subset), scored=len(valid),
                common=len(fixed), matched_pass1=mean(c[k]/8 for k in fixed),
                matched_pass8=mean(c[k]>0 for k in fixed),
                wrong=sum(c[k] == 0 for k in fixed), mixed=sum(0 < c[k] < 8 for k in fixed),
                perfect=sum(c[k] == 8 for k in fixed),
                greedy=mean(g[k] for k in subset), pass1=mean(c[k]/8 for k in valid),
                pass8=mean(c[k]>0 for k in valid), recovered=sum(c[k]>0 for k in hard),
                initial_zero=len(hard), wins=sum(g[k]>previous[k] for k in subset),
                losses=sum(g[k]<previous[k] for k in subset)))
            previous = g
    for a, b in [(0,96), (72,96)]:
        valid = [k for k in keys if None not in (panels[a][1][k], panels[b][1][k])]
        for i, metric in enumerate(['greedy', 'pass1']):
            index = valid if i else keys
            diff = [(panels[b][i][k]-panels[a][i][k])/(8 if i else 1) for k in index]
            result[f'{metric}_{a}_{b}_pp'] = [100*mean(diff), *interval(index, diff)]
    valid = [k for k in keys if None not in (adaptive[k], panels[96][1][k])]
    diff = [(panels[96][1][k]-adaptive[k])/8 for k in valid]
    result['pass1_vs_adaptive_pp'] = [100*mean(diff), *interval(valid, diff)]
    return points, result


def training(folder):
    """Audit coverage and count first encounters with questions that scored 0/8."""
    scores = scores_after({}, load(folder/'profile.json'))
    seen, visits, summary = set(), set(), []
    for p in range(1,5):
        rows = [r for step in range(24*p-23, 24*p+1)
                for r in load(folder/f'rollouts/{step:03}.json')['questions']]
        expected = load(folder/f'pass-{p}.json')
        if len(rows) != 1481 or list(map(pair, rows)) != list(map(pair, expected)):
            raise ValueError('Schedule differs from completed visits')
        first = Counter()
        for r in rows:
            if pair(r) in visits or len(r['answers']) != 8:
                raise ValueError('Repeated visit or unexpected rollout count')
            visits.add(pair(r))
            key = r['example']
            if key not in seen and scores.get(key) == 0:
                first[r['initial_state']] += 1
            seen.add(key)
        summary.append(dict(number=p, unique=len({r['example'] for r in rows}),
            shop=sum(r['source']=='shop_sql' for r in rows), first_zero=dict(first),
            states=dict(Counter(r['initial_state'] for r in rows))))
    if visits != {(k, b) for k in seen for b in BUDGETS}:
        raise ValueError('Incomplete budget coverage')
    return summary


def timing(folder):
    """Approximate wall-clock intervals with Modal file times and exact step timers."""
    t = {k:v[0] for k,v in load(folder/'timestamps.json').items()}
    cp = load(folder/'timestamps-checkpoints.json')
    elapsed = load(folder/'status.json')['elapsed_s']
    training_s = sum(json.loads(r)['step_s'] for r in (folder/'history.jsonl').read_text().splitlines())
    parts = {'Training updates': training_s,
             'One-time Low profile': t['profile.json']-t['probe-000.json'],
             'Setup and initial validation': t['probe-000.json']-(t['status.json']-elapsed),
             'Four greedy checks': sum(t[f'valid-{i:03}.json']-cp[f'update-{i:03}.pt'][0] for i in STEPS[1:]),
             'Final sampling and close': t['status.json']-t['valid-096.json']}
    parts['Saving, scheduling and other gaps'] = elapsed - sum(parts.values())
    return {k: s/60 for k,s in parts.items()}


def curves(points, metric, groups, title, note):
    """Draw only measured checkpoints. Legend toggles isolate individual slices."""
    fig = go.Figure()
    for label, color in zip(groups, COLORS):
        values = [r[metric] for r in points if r['slice'] == label]
        fig.add_scatter(x=STEPS, y=values, name=label, mode='lines+markers',
                        line=dict(color=color, width=3), marker_size=7,
                        hovertemplate='%{y:.2%}<extra>%{fullData.name}</extra>')
    fig.update_xaxes(tickvals=STEPS, title='Optimizer update')
    fig.update_yaxes(tickformat='.0%')
    return figure_card(fig, title, note)


def build(folder):
    """Write standalone HTML, aggregate CSV and a paired comparison in the run folder."""
    if not (folder/'rechecked/affected.json').exists():
        raise ValueError('Recheck historical panels before comparing verifier versions')
    points, result = validation(folder)
    draw(folder)
    passes = training(folder)
    minutes = timing(folder)
    affected = set(load(folder/'rechecked/affected.json'))
    for name in ('baseline/valid-096.json', 'valid-096.json'):
        # Historical greedy outputs lack token IDs. Exclude the same affected
        # questions from both runs instead of comparing different order rules.
        rows = load(folder/name)
        scores = [r['correct'] for r in rows if r['example'] not in affected]
        result[name] = [sum(scores), len(scores)]
    with (folder/'accuracy.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    (folder/'comparison.json').write_text(json.dumps(dict(result=result, passes=passes, minutes=minutes),
                                                     allow_nan=False, indent=2) + '\n')
    overall = points[:5]
    last = overall[-1]
    best = max(overall, key=lambda r:r['greedy'])
    cards = [('Best greedy', f"{best['greedy']:.1%}", f"Update {best['step']}"),
             ('Final greedy', f"{last['greedy']:.1%}", 'Update 96'),
             ('Final Pass@1', f"{last['pass1']:.2%}", 'Temperature 1'),
             ('Final Pass@8', f"{last['pass8']:.2%}", 'At least one success'),
             ('A10 worker', f'{sum(minutes.values()):.1f} min', 'Original cycle')]
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>SQL GRPO · Curriculum results</title><style>'+STYLE+'</style><script>'+get_plotlyjs()+'</script>',
            '<header><div class="wrap"><p>SQLGEN &nbsp; / &nbsp; GRPO &nbsp; / &nbsp; ONE CYCLE</p>',
            '<h1>Did harder questions help?</h1><p>250 validation questions × four thinking budgets. Each checkpoint uses eight samples per case and a separate greedy answer.</p><div class="stats">']
    for title, value, hint in cards:
        html.append(f'<div class="stat"><span>{title}</span><br><strong>{value}</strong><br><small>{hint}</small></div>')
    html.append('</div></div></header><nav><div class="wrap"><a href="#scores">Accuracy</a><a href="#hard">Unsolved cases</a><a href="#mix">Training mix</a><a href="#time">Runtime</a></div></nav><main>')
    html.append('<section id="scores"><h2>Held-out SQL accuracy</h2><p>Update 0 is SFT-1. Pass@1 averages correctness across eight draws. Gains and losses compare greedy answers with the preceding checkpoint.</p>')
    html.append(table('All budgets combined', ['Update','Greedy','Pass@1','Pass@8','Scored groups','Matched Pass@1','Gains','Losses'],
                      [(r['step'],f"{r['greedy']:.1%}",f"{r['pass1']:.2%}",f"{r['pass8']:.2%}",r['scored'],f"{r['matched_pass1']:.2%}",
                        r['wins'] if r['step'] else '—',r['losses'] if r['step'] else '—') for r in overall]))
    html.append(f"<p>Verified the same 1,000 IDs and budgets at all five checkpoints. The matched column and sampled curves use the same {last['common']} cases with complete verdicts throughout. Greedy uses all 1,000.</p>")
    html.append('<div class="grid">')
    for key, title in [('matched_pass1','Matched Pass@1'), ('greedy','Greedy accuracy')]:
        html.append(curves(points,key,SLICES[:3],title+' by source','167 Gretel and 83 Shop SQL questions. Select a legend entry to hide it.'))
        html.append(curves(points,key,SLICES[3:],title+' by budget','Each budget covers the same 250 questions.'))
    html.append('</div>')
    html.append(table('Fixed validation cases · eight draws each', ['Update','Same pairs','All wrong','Mixed','All correct'],
                      [(r['step'],r['common'],r['wrong'],r['mixed'],r['perfect']) for r in overall]))
    html.append('<p>This table holds the question and budget fixed across checkpoints. The training mix below changes by design.</p>')
    html.append('</section><section id="hard"><h2>What changed on initially unsolved cases?</h2>')
    n = result['initial_zero']
    low, high = result['recovery_interval_pp']
    html.append(f'<p>Of {n} cases with zero correct SFT-1 samples, {result["curriculum_only"]} were solved only by the curriculum and {result["baseline_only"]} only by adaptive sampling. A single correct draw counts as solved.</p>')
    html.append(table('Matched comparison at update 96', ['Run','Recovered','Pass@1 on initial zeros','Lost prior successes','Overall Pass@1','Overall Pass@8'],
                      [(label,f"{r['recovered']} / {n}",f"{r['hard_pass1']:.2%}",r['lost'],f"{r['pass1']:.2%}",f"{r['pass8']:.2%}")
                       for label,r in [('Adaptive 8–16',result['adaptive']),('Curriculum 8',result['curriculum'])]]))
    html.append(f'<p>Recovery difference {result["recovery_delta_pp"]:+.2f} percentage points. The paired 95% interval spans {low:+.2f} to {high:+.2f} points across questions. One training seed. Both sampling and order changed, and the historical model trained with earlier verifier rules.</p></section>')
    html.append(table('Correct sampled answers on the same cases', ['SFT-1 score','Cases','SFT-1','Adaptive','Curriculum','Difference vs adaptive'],
        [(label,v['cases'],v['initial'],v['adaptive'],v['curriculum'],v['difference'])
         for label,v in result['by_initial_score'].items()]))
    html.append('<p>Counts include eight draws per case. The middle row shows whether the model became more reliable on questions it sometimes solved before training.</p>')
    fig = go.Figure()
    for name,label,color in [('mixed','Mixed','#087971'),('all_wrong','All wrong','#c45b2b'),
                             ('all_correct','All correct','#466498'),('unresolved','Unresolved','#858585')]:
        fig.add_bar(x=['Pass '+str(p['number']) for p in passes],
                    y=[p['states'].get(name,0) for p in passes], name=label, marker_color=color)
    fig.update_layout(barmode='stack')
    html.append('<section id="mix"><h2>Training became harder</h2><div class="grid">')
    html.append(figure_card(fig,'Reward groups per pass','Only mixed groups give GRPO a relative correctness signal. Each pass has 1,481 visits.'))
    html.append(table('Training exposure', ['Pass','Unique questions','Shop SQL visits','Mixed','All wrong'],
        [(p['number'], p['unique'], p['shop'], f"{p['states']['mixed']/1481:.1%}",f"{p['states']['all_wrong']/1481:.1%}") for p in passes]))
    html.append('</div><p>Each training question appeared once per budget across the cycle. The changing question mix makes raw training reward hard to compare across passes.</p></section>')
    html.append('<article>'+(folder/'signal.svg').read_text().replace('width="1040" height="810"', 'width="100%"')+'</article>')
    html.append('<section id="time"><h2>Where the A10 time went</h2><p>Training timers measure updates directly. Other intervals use file timestamps. The initial CPU verifier startup and later checkpoint evaluations are separate.</p>')
    html.append(table('Original cycle', ['Stage','Minutes'],[(k,f'{v:.2f}') for k,v in minutes.items()]+[('Total',f'{sum(minutes.values()):.2f}')]))
    html.append('</section><footer>Saved answers affected by incidental ordering were checked again. Intervals use 10,000 resamples of whole questions. Run '+folder.name+'</footer></main></html>')
    (folder/'curriculum.html').write_text('\n'.join(html))
    build_report(folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    build(parser.parse_args().folder)
