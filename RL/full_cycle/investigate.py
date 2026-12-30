"""Build a standalone, interactive investigation from saved full-cycle metrics."""

import argparse
from html import escape
import json
from pathlib import Path
from statistics import mean

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from RL.local_training_dashboards.dashboard import read_updates
from .report import sampled_snapshot

LABELS = {
    'overall': 'Overall', 'source/unused_filtered_gretel': 'Gretel', 'source/shop_sql': 'Shop SQL',
    **{f'budget/{value}': value.title() for value in ('zero', 'low', 'medium', 'high')},
}
COLORS = ('#087971', '#b45b1b', '#565bb2', '#aa4267', '#426888')
STYLE = """
*{box-sizing:border-box}html{scroll-padding-top:58px}body{margin:0;background:#eef3f5;color:#192c3b;font:15px/1.55 system-ui,sans-serif}
main,.wrap{max-width:1320px;margin:auto;padding:0 clamp(16px,4vw,54px)}header{background:#102837;color:#fff;padding:48px 0 32px}
h1{font-size:clamp(32px,5vw,54px);letter-spacing:-.048em;line-height:1.06;margin:0 0 12px}h2{font-size:25px;letter-spacing:-.024em;margin:0 0 3px}
h3{font-size:17px;margin:0 0 4px}p{margin:0 0 12px;color:#4a6271}header p{color:#c4dbe4}
nav{position:sticky;top:0;z-index:3;background:#fff;border-bottom:1px solid #d4e0e5;overflow:auto;white-space:nowrap}nav .wrap{display:flex;gap:24px}
nav a{padding:12px 0;color:#143748;font-weight:650;text-decoration:none}nav a:hover,nav a:focus-visible{color:#087971;text-decoration:underline}
section{margin:32px 0 40px}.grid,.stats{display:grid;gap:14px}.grid{grid-template-columns:repeat(auto-fit,minmax(min(100%,430px),1fr))}
.stats{grid-template-columns:repeat(auto-fit,minmax(150px,1fr));margin-top:22px}.stat{background:#1b3a49;border:1px solid #315460;border-radius:12px;padding:13px 15px}
.stat span,.stat small{display:block;color:#c4dbe4}.stat strong{font-size:27px;letter-spacing:-.038em;font-variant-numeric:tabular-nums}
article,.table{background:#fff;border:1px solid #d8e4e8;border-radius:12px;min-width:0;padding:16px}.table{overflow-x:auto;margin:14px 0}
article p,.hint,footer{font-size:13px;color:#4a6271}article p{min-height:40px;margin-bottom:0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{white-space:nowrap;text-align:right;padding:8px;border-bottom:1px solid #e4edf0}
th{color:#315060;font-size:12px}td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#f2f8f8}tbody tr:last-child td{border:0}
a{color:#087971}footer{padding:0 0 20px}details summary{cursor:pointer;font-weight:650}.empty{padding:10px 0}
"""


def pct(value):
    return '—' if value is None else f'{value:.1%}'


def table(title, columns, rows):
    """Render an accessible table from derived numbers and escaped labels."""
    heading = ''.join(f'<th scope="col">{escape(str(value))}</th>' for value in columns)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(str(value))}</td>' for value in row) + '</tr>' for row in rows)
    return f'<div class="table"><h3>{title}</h3><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>'


def figure_card(figure, title, note):
    figure.update_layout(template='plotly_white', height=305, margin=dict(l=56, r=12, t=23, b=85),
                         font=dict(family='system-ui, sans-serif', size=12, color='#233d4e'), hovermode='x unified',
                         legend=dict(orientation='h', y=-.26), paper_bgcolor='#fff', plot_bgcolor='#fff')
    figure.update_yaxes(gridcolor='#e5eef1', zerolinecolor='#d5e2e8')
    chart = figure.to_html(full_html=False, include_plotlyjs=False,
                           config={'displaylogo': False, 'responsive': True})
    return f'<article><h3>{title}</h3><p>{note}</p>{chart}</article>'


def traces(rows, title, note, unit, fields, *, fraction=False, sparse=False):
    """Keep raw updates visible and smooth only full batches within a pass."""
    plot = go.Figure()
    for (field, label), color in zip(fields, COLORS):
        measured = [row for row in rows if field in row]
        for pass_index in sorted({row['pass_index'] for row in measured}):
            window = [row for row in measured if row['pass_index'] == pass_index]
            steps = [row['optimizer_update'] for row in window]
            values = [row[field] for row in window]
            tail = ['diamond' if row['questions'] < 64 else 'circle' for row in window]
            plot.add_scatter(x=steps, y=values, name=label, legendgroup=field,
                             showlegend=pass_index == 1, mode='lines+markers' if sparse else 'markers',
                             marker=dict(symbol=tail, color=color, size=[8 if x == 'diamond' else 4 for x in tail],
                                         opacity=.85 if sparse else .42), line_color=color)
            full = [row for row in window if row['questions'] == 64]
            if len(full) >= 5 and not sparse:
                plot.add_scatter(x=[row['optimizer_update'] for row in full[4:]],
                                 y=[mean(row[field] for row in full[i-4:i+1]) for i in range(4, len(full))],
                                 name=f'{label} · 5 updates', legendgroup=field, showlegend=False,
                                 line=dict(color=color, width=2.4))
    for step in (24, 48, 72):
        plot.add_vline(x=step + .5, line=dict(color='#bbccd3', dash='dot', width=1))
    plot.update_xaxes(title_text='Optimizer update', tickvals=[1, 24, 48, 72, 96])
    plot.update_yaxes(title_text=unit, tickformat='.0%' if fraction else None)
    return figure_card(plot, title, note)


def greedy_charts(snapshots):
    steps = [int(key.split('-')[1]) for key in snapshots]
    for keys, title, note in ((list(LABELS)[:3], 'Greedy accuracy by source', '167 Gretel and 83 Shop SQL questions.'),
                              (list(LABELS)[3:], 'Greedy accuracy by thinking budget', 'Each budget covers the same 250 questions.')):
        chart = go.Figure()
        for key, color in zip(keys, COLORS):
            chart.add_scatter(x=steps, y=[snapshot[key]['accuracy'] for snapshot in snapshots.values()],
                              name=LABELS[key], mode='lines+markers', line=dict(color=color, width=2.5))
        chart.update_xaxes(title_text='Checkpoint update', tickvals=steps)
        chart.update_yaxes(tickformat='.0%', rangemode='tozero')
        yield figure_card(chart, title, note)


def sample_table(samples):
    return [(LABELS[key], str(value['scored']) + ' / ' + str(value['groups']),
             *(pct(value['pass_rates'][k]) for k in ('1', '4', '8')),
             pct(value['mixed'] / value['scored'] if value['scored'] else None),
             value['states'].get('all_correct', 0), value['states'].get('all_wrong', 0))
            for key in LABELS if (value := samples.get(key))]


def matched_samples(folder):
    """Pair validation groups by question and budget, using complete rewards in both arms."""
    def complete(path):
        return {(row['example'], row['budget']): row for row in json.loads(path.read_text())['records']
                if row['final_state'] != 'unresolved'}

    before = complete(folder / 'probe-000.json')
    after = complete(folder / 'probe-096.json')
    common = sorted(before.keys() & after.keys())
    return len(common), sampled_snapshot([before[key] for key in common]), sampled_snapshot([after[key] for key in common])


def stat(label, value, detail):
    return f'<div class="stat"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>'


def build(folder):
    """Use aggregate metrics for display and keep raw completions out of the HTML."""
    metrics = json.loads((folder / 'metrics.json').read_text())
    rows = read_updates(folder / 'history.jsonl')
    greedy = metrics['greedy']
    initial, final = next(iter(greedy.values())), list(greedy.values())[-1]
    full = metrics['sampled'].get('probe-096-full')
    sampled = full['overall']['pass_rates'] if full else {'4': None, '8': None}
    cards = [stat('Greedy accuracy', pct(final['overall']['accuracy']), f"SFT-1 {pct(initial['overall']['accuracy'])}"),
             stat('Validation pass@4', pct(sampled['4']), 'Eight samples per question and budget'),
             stat('Validation pass@8', pct(sampled['8']), 'At least one correct in eight'),
             stat('Peak PyTorch allocation', f"{metrics['training']['peak_gib']:.2f} GiB", 'Single A10')]
    sections = [('validation', 'Validation'), ('reward', 'Reward signal'), ('lengths', 'Answer length'),
                ('policy', 'Policy behavior'), ('runtime', 'Runtime')]
    nav = ''.join(f'<a href="#{key}">{label}</a>' for key, label in sections)
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
            f'<title>SQL GRPO experiment dashboard</title><style>{STYLE}</style><script>{get_plotlyjs()}</script><body>',
            '<header><div class="wrap"><h1>SQL GRPO across four passes</h1><p>Original SFT-1 to update 96 · 1,481 training questions · up to 16 rollouts per group</p>',
            '<div class="stats">' + ''.join(cards) + f'</div></div></header><nav><div class="wrap">{nav}</div></nav><main>',
            '<section id="validation"><h2>Held-out validation</h2><div class="grid">' + ''.join(greedy_charts(greedy)) + '</div>']
    html.append(table('Greedy results on the same question-budget pairs',
                      ('Slice', 'Cases', 'SFT-1 accuracy', 'Final accuracy', 'SFT-1 adherence', 'Final adherence', 'Final parseable', 'Gained', 'Lost'),
                      [(LABELS[key], value['cases'], pct(initial[key]['accuracy']), pct(value['accuracy']),
                        pct(initial[key]['adherence']), pct(value['adherence']), pct(value['parseability']),
                        value['wins'], value['losses']) for key in LABELS if (value := final.get(key))]))
    if full:
        pass_chart = go.Figure()
        for k, color in zip(('4', '8'), COLORS):
            pass_chart.add_bar(x=[LABELS[key] for key in LABELS],
                               y=[full[key]['pass_rates'][k] for key in LABELS], name=f'Pass@{k}', marker_color=color)
        pass_chart.update_layout(barmode='group', bargap=.25)
        pass_chart.update_yaxes(tickformat='.0%', range=[0, 1])
        html.append(figure_card(pass_chart, 'Final pass rates by source and budget',
                                'All 1,000 question-budget pairs have complete verdicts.'))
        html.append(table('Final checkpoint · full sampled validation',
                          ('Slice', 'Scored groups', 'Pass@1', 'Pass@4', 'Pass@8', 'Mixed groups', 'All correct', 'All incorrect'), sample_table(full)))
        html.append('<p class="hint">8,000 rollouts at temperature 1. Pass@4 estimates success with four draws from each eight-answer group. Pass@8 counts groups with at least one correct answer. Groups with unresolved verifier results are excluded from pass rates.</p>')
    else:
        html.append('<p class="empty">Awaiting saved samples from the full validation panel.</p>')
    if (folder / 'probe-096.json').is_file():
        count, before, after = matched_samples(folder)
        html.append(table(f'SFT-1 versus final · {count} matched, fully scored groups',
                          ('Slice', 'Groups', 'SFT-1 pass@4', 'Final pass@4', 'SFT-1 pass@8', 'Final pass@8'),
                          [(LABELS[key], value['scored'], pct(before[key]['pass_rates']['4']), pct(value['pass_rates']['4']),
                            pct(before[key]['pass_rates']['8']), pct(value['pass_rates']['8']))
                           for key in LABELS if (value := after.get(key))]))
    error_labels = {'execution_result_mismatch': 'Result mismatch', 'mysql_error_1054': 'Unknown column',
                    'nondeterministic_or_session_dependent_query': 'Nondeterministic or session-dependent query',
                    'mysql_parse_error': 'MySQL parse error', 'mysql_error_1066': 'Duplicate table alias',
                    'mysql_error_1146': 'Unknown table'}
    html.append('<details><summary>Common final greedy failures</summary>' + table('Execution and syntax errors',
                      ('Source', 'Verifier verdict', 'Cases'),
                      [(LABELS[key], error_labels.get(reason, reason.replace('_', ' ')), count)
                       for key in list(LABELS)[1:3] for reason, count in
                       sorted(final[key]['failures'].items(), key=lambda item: -item[1])[:5]]) + '</details>')
    html.append('</section>')

    panels = {
        'reward': [
            ('Mixed groups before and after top-ups', 'Mixed groups contain both correct and incorrect answers and supply relative reward signal.', 'Group share',
             [('initial_mixed_fraction', 'After eight'), ('final_mixed_fraction', 'After top-ups')], True, False),
            ('Training rewards', 'Correctness is averaged within each prompt. Constant groups can have high reward and zero relative advantage.', 'Group share',
             [('mean_reward', 'Mean reward'), ('all_correct', 'All correct'), ('all_wrong', 'All wrong')], True, False),
        ],
        'lengths': [
            ('Generated answer length', 'Total generated tokens include thinking, SQL and formatting. The upper series tracks long answers.', 'Tokens',
             [('length_mean', 'Mean'), ('length_p95', 'P95')], False, False),
            ('What the model writes', 'Reasoning averages use parsed thinking spans. SQL averages use the extracted SQL.', 'Tokens',
             [('reasoning_tokens_mean', 'Reasoning'), ('sql_tokens_mean', 'SQL')], False, False),
            ('Output quality', 'Budget adherence and SQL parseability are separate from earning the execution reward.', 'Answer share',
             [('adherent', 'Within budget'), ('parseable', 'SQL parses'), ('formatted', 'Format accepted')], True, False),
            ('Truncation at the output cap', 'These answers exhausted the output-token allowance.', 'Answer share',
             [('truncation', 'Truncated')], True, False),
        ],
        'policy': [
            ('Next-token entropy', 'Lower entropy means probability concentrates on fewer next tokens on the sampled prefixes.', 'Nats per token',
             [('entropy_nats', 'Entropy')], False, False),
            ('Distance from SFT-1', 'Reference KL estimates divergence on sampled tokens. The frozen SFT-1 model is the reference.', 'Nats per token',
             [('reference_kl', 'Reference KL')], False, False),
            ('Movement from one optimizer update', 'KL estimated on the same sampled tokens before and after monitored updates.', 'Nats per token',
             [('update_kl', 'Update KL')], False, True),
            ('Gradient norm', 'Gradient norm before clipping. The trainer clips at a norm of 1.', 'L2 norm',
             [('raw_gradient_norm', 'Gradient norm')], False, False),
            ('Sampler and learner agreement', 'Mean native-to-sampler token probability ratio before the optimizer update. The reference level is 1.', 'Probability ratio',
             [('ratio_mean', 'Mean ratio')], False, False),
            ('Large token-ratio differences', 'Share of token ratios outside the five-percent band and the PPO clipping band.', 'Token share',
             [('outside_5pct', 'Outside 0.95–1.05'), ('outside_clip', 'Outside 0.8–1.2')], True, False),
        ],
        'runtime': [
            ('Update timing', 'Total update time includes sampling and training. Top-up generation is part of total generation.', 'Seconds',
             [('step_s', 'Full update'), ('generation_s', 'Generation'), ('topup_generation_s', 'Top-up generation'), ('wait_s', 'Verifier wait')], False, False),
            ('GPU memory', 'Allocator peak is measured within each update. Device use is measured at its boundary.', 'GiB',
             [('peak_gib', 'Allocated peak'), ('reserved_peak_gib', 'Reserved peak'), ('device_used_gib', 'Device used at boundary')], False, False),
        ],
    }
    for key, label in sections[1:]:
        html.append(f'<section id="{key}"><h2>{label}</h2>')
        if key == 'reward':
            html.append('<p class="hint">Dots show raw updates. Solid lines average five full updates within a pass. Diamonds mark the nine-question tail of each pass.</p>')
            passes = [[row for row in rows if row['pass_index'] == index and row['questions'] == 64]
                      for index in sorted({row['pass_index'] for row in rows})]
            html.append(table('Mean over full updates in each pass',
                              ('Pass', 'Group reward', 'Answer tokens', 'Reasoning tokens', 'SQL tokens', 'Entropy, nats/token'),
                              [(window[0]['pass_index'], pct(mean(row['mean_reward'] for row in window)),
                                *(f'{mean(row[field] for row in window):.1f}'
                                  for field in ('length_mean', 'reasoning_tokens_mean', 'sql_tokens_mean')),
                                f"{mean(row['entropy_nats'] for row in window):.3f}") for window in passes if window]))
        html.append('<div class="grid">' + ''.join(traces(rows, *panel[:4], fraction=panel[4], sparse=panel[5])
                                                  for panel in panels[key]) + '</div>')
        if key == 'reward' and (rollouts := metrics.get('rollout_diagnostics')):
            all_groups = rollouts['overall']
            reaches = {int(draws): count for draws, count in all_groups['samples'].items()}
            html.append(table('What each additional pair of rollouts found', ('Rollout limit', 'Additional answers', 'New mixed groups'),
                              [(draws, f'{2 * sum(count for size, count in reaches.items() if size >= draws):,}',
                                all_groups['rescued_at'].get(str(draws), 0)) for draws in (10, 12, 14, 16)]))
        if key == 'lengths' and (rollouts := metrics.get('rollout_diagnostics')):
            html.append(table('Correct minus incorrect lengths within the same mixed group',
                              ('Slice', 'Mixed groups', 'Response tokens', 'Reasoning tokens', 'SQL tokens'),
                              [(LABELS[name], value['within_group_lengths']['response_tokens']['pairs'],
                                *(f"{value['within_group_lengths'][field]['mean_correct_minus_incorrect']:+.1f}"
                                  for field in ('response_tokens', 'reasoning_tokens', 'sql_tokens')))
                               for name, value in rollouts.items()]))
        if key == 'lengths' and full:
            html.append(table('Sampled validation lengths', ('Slice', 'Response median / P95', 'Reasoning median / P95', 'SQL median / P95', 'Truncated'),
                              [(LABELS[name], *(f"{v['median']:g} / {v['p95']:g}" if v['count'] else '—'
                                                 for v in value['lengths'].values()), pct(value['truncation']))
                               for name in LABELS if (value := full.get(name))]))
        html.append('</section>')
    html.append('<footer><a href="metrics.json">Machine-readable metrics</a> · <a href="validation.html">Checkpoint line charts</a></footer></main></body></html>')
    target = folder / 'investigation.html'
    scratch = target.with_suffix('.tmp')
    scratch.write_text('\n'.join(html), encoding='utf-8')
    scratch.replace(target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Directory containing metrics.json and saved validation outputs')
    print(build(parser.parse_args().folder))
