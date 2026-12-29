"""Rebuild the 1E.3 comparison offline. Never rank the instrumented runs."""
import json
from pathlib import Path
from statistics import mean
import sys

import plotly.graph_objects as go


def summarize(data):
    """Pair each profile with both warm wall times and the identical token workload."""
    rows = []
    for profile in data['runs']:
        if profile['phase'] != 'profile':
            continue
        size, bucket = profile['size'], profile['bucket']
        if [size, bucket] in data['oom']:
            continue
        pair = [r for r in data['runs'] if r['size']==size and r['bucket']==bucket and not r['stages']]
        if [r['phase'] for r in pair] != ['forward', 'reverse']:
            raise ValueError('Incomplete pair')
        for run in [profile, *pair]:
            for key in ('generated_tokens', 'input_tokens', 'mean_reward', 'mixed_fraction'):
                if run['metrics'][key] != data['warm']['metrics'][key]:
                    raise ValueError(f'Workload changed: {key}')
        wall = mean(r['wall'] for r in pair)
        row = dict(size=size, bucket=bucket, label=f"{size} · {'Sorted' if bucket else 'Original'}",
                   times=[r['wall'] for r in pair], wall=wall, stages=profile['stages'],
                   padding=100*profile['metrics']['padding_fraction'],
                   rate=profile['metrics']['input_tokens']/wall, gib=max(r['gib'] for r in pair),
                   cosine=min(r['cosine'] for r in pair), error=max(r['relative_error'] for r in pair),
                   loss_delta=max(abs(r['metrics']['loss']-data['warm']['metrics']['loss']) for r in pair))
        rows.append(row)
    return rows


def chart(fig, x, y, height, first=False):
    """Give every plot units and an explicit scale starting at zero."""
    fig.update_layout(template='plotly_white', height=height, margin=dict(t=15,l=110,r=45,b=85),
                      legend=dict(orientation='h', y=-.2), font=dict(family='Arial',size=14))
    fig.update_xaxes(title=x, rangemode='tozero')
    fig.update_yaxes(title=y)
    return fig.to_html(full_html=False, include_plotlyjs=first, config=dict(displayModeBar=False))


def render(path):
    """Write speed, stage and numerical comparisons next to the saved run JSON."""
    data = json.loads(path.read_text())
    rows = summarize(data)
    baseline = rows[0]
    fastest = min(rows, key=lambda r:r['wall'])
    speed = go.Figure()
    for bucket, color in [(False,'#47659c'),(True,'#007568')]:
        arm = [r for r in rows if r['bucket']==bucket]
        speed.add_bar(name='Sorted by length' if bucket else 'Original order',
                      y=[str(r['size']) for r in arm], x=[r['wall'] for r in arm], orientation='h',
                      marker_color=color, text=[f"{r['wall']:.2f} s" for r in arm],
                      textposition='outside', cliponaxis=False)
    speed.update_yaxes(type='category', autorange='reversed')
    speed.update_xaxes(range=[0,1.15*max(r['wall'] for r in rows)])
    stages = go.Figure()
    palette = ['#7796af','#526ba0','#158478','#bd7c20','#9776b1','#19364a',
               '#b8b6a2','#e39784','#90846b','#bf5573','#8b9e95']
    for key,color in zip(baseline['stages'], palette, strict=True):
        stages.add_bar(name=key, y=[r['label'] for r in rows], orientation='h',
                       x=[r['stages'][key] for r in rows], marker_color=color,
                       hovertemplate='%{y}<br>'+key+' · %{x:.4f} s<extra></extra>')
    stages.update_layout(barmode='stack')
    stages.update_yaxes(autorange='reversed')
    cells = ''.join(f"""<tr><th>{r['label']}</th><td>{r['times'][0]:.3f}</td>
      <td>{r['times'][1]:.3f}</td><td>{r['rate']:,.0f}</td><td>{r['padding']:.2f}%</td>
      <td>{r['gib']:.2f}</td><td>{r['cosine']:.6f}</td><td>{100*r['error']:.2f}%</td>
      <td>{r['loss_delta']:.2g}</td></tr>""" for r in rows)
    html = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>1E.3 · Trainer efficiency</title><style>
    body{{max-width:1080px;margin:36px auto;padding:0 4%;color:#173949;font:16px/1.55 system-ui}}
    h1,h2{{line-height:1.2}}h2{{margin-top:42px}}p{{color:#48616e}}
    strong{{color:#007568}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font:14px system-ui;font-variant-numeric:tabular-nums}}
    td,th{{padding:10px;text-align:right;border-bottom:1px solid #dde6e5}}th:first-child{{text-align:left}}
    tr:first-child{{background:#eef5f3}}</style>
    <strong>SQLGEN / 1E.3 · A10 · 512 answers per optimizer step</strong>
    <h1>Which microbatch finished fastest?</h1>
    <p><strong>{fastest['label']} · {fastest['wall']:.3f} s</strong> compared with {baseline['wall']:.3f} s for the original eight.
    Each bar averages two warm replays without instrumentation. Shorter is faster.
    Sorted means grouping similar prompt + answer lengths after computing advantages.</p>
    {chart(speed,'Mean seconds per optimizer update','Responses per microbatch',475,True)}
    <h2>Where did the time go?</h2>
    <p>One separate instrumented replay per row. Hover for seconds or click a legend entry to hide a stage.
    Post-update scoring measures policy movement. Preparation includes host delays and transfers.</p>
    {chart(stages,'CUDA stream elapsed time (seconds)','Microbatch and order',620)}
    <h2>Did the same work produce similar gradients?</h2>
    <p>Both times are in seconds. Throughput counts unpadded input positions once. Compare accumulated gradients with the warm-up baseline.
    Cosine near 1 indicates similar direction. Relative error also captures changes in magnitude.</p>
    <div style="overflow:auto"><table><tr><th>Batch · order</th><th>Run 1</th><th>Run 2</th><th>Tokens/s</th>
    <th>Padding</th><th>Peak GiB</th><th>Cosine</th><th>Rel. error</th><th>|Δ loss|</th></tr>{cells}</table></div>
    <p>Out of memory · {data['oom'] or 'none'}. All timings exclude generation, verification and checkpoint writes.</p>"""
    path.with_suffix('.html').write_text(html)
    return rows


if __name__ == '__main__':
    for row in render(Path(sys.argv[1])):
        print(row['label'], *(round(row[k],6) for k in ('wall','gib','cosine','error','loss_delta')))
