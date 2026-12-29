"""Render offline comparisons from the same traces used for the takeaways."""
from html import escape
from statistics import mean

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

# Each pair is (trial directory, human-readable configuration).
CONTROL = ('eager128', '128 sequences')
VIEWS = [
    ('1B.7 · Warm finalists', 'Which mode finishes 512 answers sooner?',
     'Shuffled questions, 128 sequences. Compare the same three panels after the first full batch.',
     [('final_eager', 'Eager'), ('final_graph', 'CUDA graphs')]),
    ('1B.8 · Ordering', 'Does submitting high budgets first shorten the tail?',
     'Compare the two orders within each execution mode. The final five answers make up the tail.',
     [('final_eager', 'Eager'), ('final_graph', 'CUDA graphs')]),
    ('First full batch', 'How expensive is the first full batch?',
     'Seed 42, after the short warm-up. Engine initialization and warm-up are listed separately below.',
     [('final_eager', 'Eager'), ('final_graph', 'CUDA graphs')]),
    ('1B.1 · Scores', 'How much does returning extra scores cost?',
     'One engine, four batches in alternating pairs. The first top-five batch may include first-use costs.',
     [('scores', 'Scores')]),
    ('1B.2 · Graphs', 'Do graphs help at 64 sequences?',
     'Sampled scores only. Eager was already warm, while graph mode includes its first full batch.',
     [('scores', 'Eager'), ('graphs', 'CUDA graphs')]),
    ('1B.3 · Concurrency', 'How many sequences should run at once?',
     'Eager execution. The 64-sequence control was already warm. Other settings include their first batch.',
     [('scores', '64 sequences'), CONTROL, ('eager256', '256 sequences'), ('eager512', '512 sequences')]),
    ('1B.4 · Token budget', 'Which scheduled token limit works best?',
     '128 sequences. This limit controls tokens scheduled per iteration, not answer length.',
     [('tokens2048', '2,048 tokens'), ('eager128', '4,096 tokens'),
      ('tokens8192', '8,192 tokens'), ('tokens16384', '16,384 tokens')]),
    ('1B.5 · Cache', 'Does allocating more cache improve speed?',
     '128 sequences. Compare peak device memory alongside elapsed time.',
     [('eager128', '4,096 blocks'), ('automatic', 'Automatic')]),
]


MATCHED = ('1A vs 1B', 'Did tuning improve throughput on the same prompts?',
           'Same three shuffled panels. Baseline uses eager execution, 64 sequences and top-five scores. '
           'Tuned uses CUDA graphs, 128 sequences and sampled scores only.',
           [('matched_baseline', 'Baseline'), ('final_graph', 'Tuned')])


def groups(records, view):
    """Select comparable batches. Never include seed 42 in the warm finalists."""
    result = {}
    for trial, label in view[3]:
        for row in records:
            if row['trial'] != trial:
                continue
            if view == MATCHED and (row['seed'] not in (142, 242, 342) or row['long']):
                continue
            name = label
            if trial.startswith('final'):
                if (row['seed'] == 42) != (view == VIEWS[2]):
                    continue
                if view == VIEWS[1]:
                    name += ' · ' + ('high first' if row['long'] else 'shuffled')
                elif row['long']:
                    continue
            if trial == 'scores':
                if view == VIEWS[3]:
                    name = 'Top five' if row['scores'] else 'Sampled only'
                elif row['scores']:
                    continue
            result.setdefault(name, []).append(row)
    return result


def section(view, grouped, index):
    """Compare mean batch latency with the underlying runs and GPU samples."""
    metrics = ['seconds', 'rate', 'tail', 'utilization', 'memory']
    averages = {name: [mean(r[k] for r in rows) for k in metrics]
                for name, rows in grouped.items()}
    ordered = sorted(grouped, key=lambda name: averages[name][0])
    colors = ['#007568', '#4263aa', '#a54d18', '#88569e']
    bars, details = [], []
    fig = go.Figure()
    for name, color in zip(ordered, colors):
        rows = grouped[name]
        cells = ''
        for i, value in enumerate(averages[name]):
            maximum = 100 if i == 3 else max(a[i] for a in averages.values())
            width = 100*value/maximum if maximum else 0
            number = format(value, [',.2f', ',.0f', '.2f', '.1f', '.2f'][i])
            cells += f'<td>{number}<div class="rail"><div style="width:{width}%;background:{color}"></div></div></td>'
        bars.append(f'<tr><th style="color:{color}">{name} ({len(rows)})</th>{cells}</tr>')
        fig.add_scatter(name=name, mode='markers', x=[r['utilization'] for r in rows],
                        y=[r['rate'] for r in rows], marker=dict(size=13, color=color),
                        text=[f"{name} · {r['id']}<br>{r['seconds']:.2f} s · tail {r['tail']:.2f} s" for r in rows],
                        hovertemplate='%{text}<br>%{x:.1f}% GPU active · %{y:,.0f} tokens/s<extra></extra>')
        for r in rows:
            details.append(f"""<tr><th><a href="{escape(r['url'])}">{name} ↗</a></th>
              <td>{r['id']}</td><td>{r['seconds']:.2f}</td><td>{r['rate']:,.0f}</td>
              <td>{r['utilization']:.1f}</td><td>{r['tail']:.2f}</td><td>{r['tokens']:,}</td>
              <td>{r['capped']}</td><td>{r['init']:.1f}</td><td>{r['warm']:.1f}</td></tr>""")
    fig.update_layout(template='plotly_white', height=350, margin=dict(t=12,b=70,l=85,r=22),
                      xaxis=dict(title='Mean GPU active time (%)', range=[max(0, min(r["utilization"] for rows in grouped.values() for r in rows)//10*10-10), 100], dtick=10),
                      yaxis=dict(title='Generated tokens per second', rangemode='tozero'),
                      legend=dict(orientation='h', y=-.28), font=dict(family='Arial', size=13))
    scatter = fig.to_html(full_html=False, include_plotlyjs=False, config=dict(displayModeBar=False))
    best = ordered[0]
    example = ''
    if view == VIEWS[0] and 'CUDA graphs' in grouped:
        panels = {r['seed']: r for r in grouped['CUDA graphs']}
        if 142 in panels and 242 in panels:
            example = '<p><b>CUDA graphs</b> · ' + ' versus '.join(
                f"panel {seed} ({r['utilization']:.1f}% active, {r['rate']:,.0f} tokens/s, {r['tail']:.2f} s tail)"
                for seed, r in [(142, panels[142]), (242, panels[242])]) + '.</p>'
    if view == MATCHED:
        paired = {name: {r['seed']: r for r in rows} for name, rows in grouped.items()}
        lines = []
        for seed in (142, 242, 342):
            a, b = (paired[name][seed] for name in ('Baseline', 'Tuned'))
            lines.append(f"""<tr><th>{seed}</th><td>{a['seconds']:.2f}</td><td>{b['seconds']:.2f}</td>
            <td>{a['rate']:,.0f}</td><td>{b['rate']:,.0f}</td>
            <td>{100*(b['rate']/a['rate']-1):+.1f}%</td></tr>""")
        # Pool tokens and time so a slow batch counts for its full duration.
        totals = []
        for name in ('Baseline', 'Tuned'):
            runs = paired[name].values()
            seconds = sum(r['seconds'] for r in runs)
            rate = sum(r['tokens'] for r in runs) / seconds
            totals.append(f"{name} · {seconds:.2f} s · {rate:,.0f} tokens/s")
        example = f"""<h2>All three batches combined</h2><p>{' &nbsp; / &nbsp; '.join(totals)}</p>
        <p>Combined throughput divides total tokens by total seconds. The table above averages three individual rates equally.</p>
        <h2>Matched prompt sets</h2><div class="scroll"><table><tr>
        <th>Seed</th><th>Baseline s</th><th>Tuned s</th><th>Baseline tokens/s</th>
        <th>Tuned tokens/s</th><th>Rate change</th></tr>{''.join(lines)}</table></div>"""
    return f"""<section id="v{index}"><h1>{view[1]}</h1><p>{view[2]}</p>
    <h2>Lowest mean time · {best} · {averages[best][0]:.2f} s</h2>
    <div class="scroll"><table><tr><th>Configuration (runs)</th><th>Batch (s) ↓</th>
    <th>Tokens/s ↑</th><th>Tail (s) ↓</th><th>GPU active (%)</th><th>Peak GiB</th></tr>
    {''.join(bars)}</table></div>
    <p>Each column uses its own scale from zero. Values are means across runs. Small samples make rankings provisional.</p>
    {example if view == MATCHED else ""}<h2>Does a busier GPU generate more tokens?</h2>
    <p>Each dot is one batch. Higher means faster. Farther right means a GPU kernel was running more often.
    A single long answer can keep the GPU active while producing few tokens per second.</p>{"" if view == MATCHED else example}{scatter}
    <h2>Individual batches</h2><p>Open a configuration to see its timeline. Initialization and warm-up are shared within an engine.</p>
    <div class="scroll"><table><tr><th>Open trace</th><th>Panel / run</th><th>Batch s</th><th>Tokens/s</th>
    <th>GPU %</th><th>Tail s</th><th>Tokens</th><th>Length stops</th><th>Init s</th><th>Warm s</th></tr>
    {''.join(details)}</table></div></section>"""


def dashboard(records):
    """Build one self-contained HTML document with a separate view per question."""
    tabs, sections = [], []
    for view in [MATCHED, *VIEWS]:
        if view == MATCHED and not any(r['trial'] == 'matched_baseline' for r in records):
            continue
        grouped = groups(records, view)
        if grouped:
            index = len(tabs)
            tabs.append(f'<button onclick="selectView({index})">{view[0]}</button>')
            sections.append(section(view, grouped, index))
    return """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>1B · A10 inference</title><style>
    body{font:15px/1.5 system-ui;color:#162e42;max-width:1120px;margin:32px auto;padding:0 4%}
    h1{font-size:clamp(23px,3vw,32px);margin:24px 0 0}h2{font-size:19px;margin:24px 0 8px}
    p{color:#476075;margin:6px 0 14px}button{border:1px solid #c7d5df;border-radius:6px;
    background:white;color:#23415c;padding:9px;margin:3px;cursor:pointer}button.active{background:#153851;color:white}
    table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
    td,th{text-align:right;border-bottom:1px solid #dae3ea;padding:10px;font-size:14px}
    th:first-child{text-align:left}tr:first-child{background:#eef4f7}a{color:#006960}
    .scroll{overflow:auto}.rail{background:#edf2f5;margin-top:5px}.rail div{height:6px;border-radius:3px}
    </style><script>""" + get_plotlyjs() + """</script>
    <strong>SQLGEN &nbsp; / &nbsp; 1B &nbsp; / &nbsp; A10 · 64 questions × 8 answers</strong>
    <p>Rank by seconds to finish all 512 answers. Tail time starts when answer 507 finishes.</p>
    <nav>""" + ''.join(tabs) + '</nav>' + ''.join(sections) + """<script>
    function selectView(i){
      document.querySelectorAll('nav button').forEach((b,j)=>b.classList.toggle('active',j===i));
      document.querySelectorAll('section').forEach((s,j)=>s.hidden=j!==i);
      Plotly.Plots.resize(document.querySelector('#v'+i+' .js-plotly-plot'));
    }
    selectView(0);
    </script>"""
