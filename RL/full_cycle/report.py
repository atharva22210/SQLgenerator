"""Summarize downloaded full-cycle artifacts and build the local training views."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

from RL.local_training_dashboards.dashboard import build, read_updates
from .diagnostics import sampled_summary


def slices(rows):
    """Compare baselines overall and within each source and thinking budget."""
    yield 'overall', rows
    for dimension in ('source', 'budget'):
        for value in sorted({row[dimension] for row in rows}):
            yield f'{dimension}/{value}', [row for row in rows if row[dimension] == value]


def greedy_snapshot(rows, baseline):
    """Measure paired changes on the same held-out question and budget."""
    def identity(row):
        return row['example'], row['budget']

    previous = {identity(row): row['correct'] for row in baseline}
    if len(rows) != len(previous) or {identity(row) for row in rows} != previous.keys():
        raise ValueError('Validation prompts differ from the SFT-1 baseline')
    result = {}
    for label, subset in slices(rows):
        scored = [row for row in subset if row['correct'] is not None]
        paired = [row for row in scored if previous[identity(row)] is not None]
        counts = Counter(row['reason'] for row in subset if row['correct'] == 0)
        result[label] = dict(
            cases=len(subset), scored=len(scored), paired=len(paired),
            accuracy=mean(row['correct'] for row in scored) if scored else None,
            wins=sum(row['correct'] > previous[identity(row)] for row in paired),
            losses=sum(row['correct'] < previous[identity(row)] for row in paired),
            adherence=mean(row['adherent'] for row in subset),
            parseability=mean(row['parseable'] for row in subset),
            truncation=mean(row['truncated'] for row in subset),
            reasoning_median=token_median(subset, 'reasoning_tokens'),
            sql_median=token_median(subset, 'sql_tokens'), failures=dict(counts),
        )
    return result


def token_median(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return median(values) if values else None


def token_lengths(rows, key):
    """Give the measured median and nearest-rank P95, excluding unavailable lengths."""
    values = sorted(row[key] for row in rows if row[key] is not None)
    return dict(count=len(values), median=median(values) if values else None,
                p95=values[ceil(.95 * len(values)) - 1] if values else None)


def sampled_snapshot(rows):
    """Use the fixed eight samples for pass rates and count scored reward groups."""
    result = {}
    for label, subset in slices(rows):
        answers = [answer for row in subset for answer in row['answers']]
        states = Counter(row['final_state'] for row in subset)
        result[label] = dict(
            **sampled_summary(subset), states=dict(states),
            adherence=mean(answer['adherent'] for answer in answers),
            parseability=mean(answer['parseable'] for answer in answers),
            truncation=mean(answer['truncated'] for answer in answers),
            reasoning_median=token_median(answers, 'reasoning_tokens'),
            sql_median=token_median(answers, 'sql_tokens'),
            lengths={key: token_lengths(answers, key)
                     for key in ('response_tokens', 'reasoning_tokens', 'sql_tokens')},
        )
    return result


def training_snapshot(rows):
    """Weight group rates by questions, including the small last batch of each pass."""
    questions = sum(row['questions'] for row in rows)
    return dict(updates=len(rows), questions=questions,
                responses=sum(row['responses'] for row in rows),
                additional_answers=sum(row['additional_answers'] for row in rows),
                additional_tokens=sum(row['additional_tokens'] for row in rows),
                initial_mixed=sum(row['initial_mixed_fraction'] * row['questions'] for row in rows) / questions,
                final_mixed=sum(row['final_mixed_fraction'] * row['questions'] for row in rows) / questions,
                rescued=sum(row['rescued_groups'] for row in rows),
                initial_constant=sum(row['eligible_constant_groups'] for row in rows),
                excluded=sum(row['excluded_groups'] for row in rows),
                peak_gib=max(row['peak_gib'] for row in rows),
                reserved_peak_gib=max(row['reserved_peak_gib'] for row in rows),
                device_used_boundary_gib=max(row['device_used_gib'] for row in rows),
                median_update_s=median(row['step_s'] for row in rows if row['questions'] == 64)
                if any(row['questions'] == 64 for row in rows) else None)


def rollout_snapshot(paths):
    """Compare lengths within the same mixed group so prompt difficulty stays fixed."""
    groups = []
    for path in paths:
        for row in json.loads(path.read_text())['questions']:
            counts = dict(source=row['source'], budget=row['budget'], initial=row['initial_state'],
                          final=row['final_state'], samples=len(row['answers']))
            if row['final_state'] == 'mixed':
                for key in ('reasoning_tokens', 'sql_tokens', 'response_tokens'):
                    correct, incorrect = ([a[key] for a in row['answers'] if a['reward'] == reward
                                           and a[key] is not None] for reward in (1, 0))
                    if correct and incorrect:
                        counts[f'delta_{key}'] = mean(correct) - mean(incorrect)
            groups.append(counts)
    result = {}
    for label, subset in slices(groups):
        states = Counter(row['initial'] for row in subset)
        rescued = [row for row in subset if row['final'] == 'mixed'
                   and row['initial'] in ('all_wrong', 'all_correct')]
        lengths = {}
        for key in ('reasoning_tokens', 'sql_tokens', 'response_tokens'):
            deltas = [row[f'delta_{key}'] for row in subset if f'delta_{key}' in row]
            if deltas:
                lengths[key] = dict(pairs=len(deltas), mean_correct_minus_incorrect=mean(deltas),
                                    median_correct_minus_incorrect=median(deltas))
        result[label] = dict(groups=len(subset), samples=dict(Counter(row['samples'] for row in subset)),
                             initial=dict(states), rescued=dict(Counter(row['initial'] for row in rescued)),
                             rescued_at=dict(Counter(row['samples'] for row in rescued)), within_group_lengths=lengths)
    return result


def validation_chart(snapshots, dest):
    """Plot held-out accuracy and adherence at each measured checkpoint."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           subplot_titles=['Greedy execution accuracy', 'Thinking-budget adherence'])
    steps = [int(name.split('-')[1]) for name in snapshots]
    names = {'overall': 'Overall', 'source/unused_filtered_gretel': 'Gretel', 'source/shop_sql': 'Shop SQL',
             **{f'budget/{budget}': budget.title() for budget in ('zero', 'low', 'medium', 'high')}}
    colors = ('#202c3a', '#007976', '#b74f0a', '#516dc5', '#80338c', '#856000', '#287fea')
    for (key, label), color in zip(names.items(), colors, strict=True):
        for panel, metric in enumerate(('accuracy', 'adherence'), 1):
            values = [snapshot.get(key, {}).get(metric) for snapshot in snapshots.values()]
            figure.add_trace(go.Scatter(x=steps, y=values, name=label, legendgroup=key,
                                        showlegend=panel == 1, line_color=color, mode='lines+markers',
                                        hovertemplate='%{y:.1%}<extra>%{fullData.name}</extra>'), row=panel, col=1)
    figure.update_yaxes(tickformat='.0%', range=[0, 1.02])
    figure.update_xaxes(tickvals=steps, title_text='Optimizer update', row=2, col=1)
    figure.update_layout(template='plotly_white', title='Held-out SQL validation', height=710)
    figure.write_html(dest)


def build_report(folder):
    """Read committed local copies. Missing later snapshots are normal mid-run."""
    result = {}
    history = folder / 'history.jsonl'
    if history.is_file():
        rows = read_updates(history)
        result['training'] = training_snapshot(rows)
        result['passes'] = {index: training_snapshot([row for row in rows if row['pass_index'] == index])
                            for index in sorted({row['pass_index'] for row in rows})}
        updates, curves = build(history, folder / 'dashboard', preferred=(
            'initial_mixed_fraction', 'final_mixed_fraction', 'reference_kl', 'peak_gib'))
        result['dashboard'] = dict(updates=updates, scalar_curves=curves)
    baseline = folder / 'valid-000.json'
    if baseline.is_file():
        initial_rows = json.loads(baseline.read_text())
        result['greedy'] = {path.stem: greedy_snapshot(json.loads(path.read_text()), initial_rows)
                            for path in sorted(folder.glob('valid-*.json'))}
        if len(result['greedy']) > 1:
            validation_chart(result['greedy'], folder / 'validation.html')
    result['sampled'] = {path.stem: sampled_snapshot(json.loads(path.read_text())['records'])
                         for path in sorted(folder.glob('probe-*.json'))}
    rollouts = sorted((folder / 'rollouts').glob('*.json'))
    if rollouts:
        result['rollout_diagnostics'] = rollout_snapshot(rollouts)
        result['rollout_snapshot_files'] = len(rollouts)
    target = folder / 'metrics.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temporary.replace(target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Local directory containing downloaded run artifacts')
    print(build_report(parser.parse_args().folder))
