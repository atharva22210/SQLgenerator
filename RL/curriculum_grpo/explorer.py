"""Export inspectable counts without SQL, schema text, tokens or model weights."""

import csv
import json
from pathlib import Path
import sys

from plotly.offline import get_plotlyjs

from .report import STEPS, load, sampled, timing
from .schedule import pair, scores_after


def source(row):
    return {'shop_sql': 'Shop SQL', 'unused_filtered_gretel': 'Gretel'}[row['source']]


def build(folder):
    """Join checkpoints by stable IDs and emit one row per real observation.

    The main validation CSV has one row per pair and all five checkpoints.
    Null counts mean at least one unresolved judgment, never a failed answer.
    Training rows use the actual pre-update sampling policy at each step.
    """
    greedy = {s:load(folder/f'valid-{s:03}.json') for s in STEPS}
    ids = list(map(pair, greedy[0]))
    if len(set(ids)) != 1000:
        raise ValueError('Invalid validation IDs')
    affected = set(load(folder/'rechecked/affected.json'))
    cases = [dict(id=r['example'], source=source(r), budget=r['budget'],
                  order_rule_changed=r['example'] in affected) for r in greedy[0]]
    for s, rows in greedy.items():
        name = ('baseline/' if s==0 else '') + f'probe-{s:03}-full.json'
        samples = sampled(folder, name)
        if list(map(pair,rows)) != ids or set(samples) != set(ids):
            raise ValueError('Check the validation panel')
        # Original greedy answers were saved only as verdicts. Keep their old
        # scores and allow the viewer to exclude order-sensitive changes.
        old = load(folder/'baseline'/f'valid-{s:03}.json')
        baseline_scores = {pair(r):r['correct'] for r in old}
        if len(old) != len(ids) or set(baseline_scores) != set(ids) or None in baseline_scores.values():
            raise ValueError('Baseline greedy panel differs from the curriculum panel')
        for case, r in zip(cases, rows, strict=True):
            case[f'adaptive_greedy_{s}'] = baseline_scores[pair(r)]
            case[f'greedy_{s}'] = r['correct']
            case[f'correct_of_8_{s}'] = samples[pair(r)]
            case[f'adherent_{s}'] = int(r['adherent'])
    adaptive = sampled(folder, 'baseline/probe-096-full.json')
    for case,k in zip(cases,ids,strict=True):
        case['adaptive_96'] = adaptive[k]
    visits = []
    scores = scores_after({},load(folder/'profile.json'))
    for p in range(1,5):
        schedule = {pair(r):r for r in load(folder/f'pass-{p}.json')}
        for step in range(24*p-23,24*p+1):
            groups = load(folder/f'rollouts/{step:03}.json')['questions']
            for r in groups:
                plan = schedule.pop(pair(r))
                rewards = [a['reward'] for a in r['answers']]
                visits.append(dict(update=step, cycle_pass=p, id=r['example'], source=source(r),
                    budget=r['budget'], initial_low=scores.get(r['example']), rank_score=plan['score'],
                    band=plan['band']+1, correct_of_8=None if None in rewards else sum(rewards)))
        if schedule:
            raise ValueError('Missing scheduled visits')
    updates = list(map(json.loads,(folder/'history.jsonl').read_text().splitlines()))
    baseline = list(map(json.loads,(folder/'baseline/history.jsonl').read_text().splitlines()))
    if [r['optimizer_update'] for r in updates] != list(range(1,97)) or len(baseline) != 96:
        raise ValueError('Need both complete histories')
    for row, other in zip(updates,baseline,strict=True):
        if row['optimizer_update'] != other['optimizer_update']:
            raise ValueError('Misaligned update histories')
        row['adaptive_first8'] = other['initial_mixed_fraction']
        row['adaptive_final'] = other['final_mixed_fraction']
        row['adaptive_extra_answers'] = other['additional_answers']
    data = dict(cases=cases,visits=visits,updates=updates)
    for name, rows in data.items():
        columns = list(dict.fromkeys(k for r in rows for k in r))
        with (folder/(name+'.csv')).open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    template = Path(__file__).with_name('explorer.html').read_text()
    payload = json.dumps(dict(**data,minutes=timing(folder)),allow_nan=False).replace('<',r'\u003c')
    html = template.replace('/*DATA*/',payload).replace('/*PLOTLY*/',get_plotlyjs())
    (folder/'explore.html').write_text(html)


if __name__ == '__main__':
    build(Path(sys.argv[1]))
