"""Compare identical finite batches across GPU types, using local traces only."""
import json
import os
from pathlib import Path
from statistics import mean, stdev

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .compare import summarize
from .report import report
from .tuning import settings

# Modal list prices, 2026-12-29. Budget four physical cores even though the
# request allows 2–4. These are estimated compute costs, not billing records.
GPU = {'A10': .000275, 'L4': .000206, 'L40S': .000553}
HOST = 4 * .0000131 + 16 * .00000222


def validate(device, runs, reference):
    """Reject changed prompts, sampling seeds, hardware or configuration."""
    if [r['panel_seed'] for r in runs] != [42, 142, 242, 342]:
        raise ValueError('Expected a first batch and three matched panels')
    expected = settings('matched_128' if device == 'L40S-128' else 'matched_baseline')
    hardware = device.split('-')[0]
    for r, original in zip(runs, reference, strict=True):
        if (r['prompts'] != original['prompts'] or r['config'] != expected
                or r['long_first'] or r['scores'] != 5 or len(r['answers']) != 512):
            raise ValueError('Workload mismatch')
        # The historical A10 trace predates device logging.
        if device != 'A10' and hardware not in r['device'].split():
            raise ValueError(r['device'])


def build(root):
    """Write a local dashboard comparing per-panel performance and warm cost."""
    folder = root/'1c'
    folder.mkdir(parents=True, exist_ok=True)
    missing = []
    reference = None
    summary, details = {}, []
    # Charge both L40S variants at the same rate and keep their traces separate.
    trials = GPU.copy()
    if (folder/'L40S-128').exists():
        trials['L40S-128'] = GPU['L40S']
    for device, price in trials.items():
        source = root/'1b/matched_baseline' if device == 'A10' else folder/device
        paths = sorted(source.glob('*/*.json'))
        if not paths and device != 'A10':
            missing.append(device)
            continue
        runs = [json.loads(p.read_text()) for p in paths]
        if reference is None:
            reference = runs
        validate(device, runs, reference)
        warm = []
        for path, run in zip(paths, runs, strict=True):
            trace = path.with_suffix('.html')
            if device != 'A10' or not trace.exists():
                report(run, trace)
            row = summarize(run)
            if run['panel_seed'] == 42:
                startup = run['init'] + run['warm'] + row['seconds']
                continue
            warm.append(row)
            details.append(f"""<tr><th><a href="{os.path.relpath(trace, folder)}">{device} ↗</a></th>
            <td>{run['panel_seed']}</td><td>{row['seconds']:.2f}</td><td>{row['rate']:,.0f}</td>
            <td>{row['utilization']:.1f}</td><td>{row['tail']:.2f}</td><td>{row['tokens']:,}</td>
            <td>{row['capped']}</td><td>{100*(price+HOST)*row['seconds']:.3f}</td></tr>""")
        times = [r['seconds'] for r in warm]
        total = sum(times)
        summary[device] = dict(seconds=mean(times), sd=stdev(times), startup=startup,
            throughput=sum(r['tokens'] for r in warm)/total,
            activity=mean(r['utilization'] for r in warm), cents=100*mean(times)*(price+HOST),
            measured_cost=(startup+total+sum(r['reset'] for r in runs))*(price+HOST))
    devices = sorted(summary, key=lambda d: summary[d]['cents'])
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=.15)
    for col, (field, title) in enumerate([('cents','Estimated US cents per 512 answers'),
                                          ('seconds','Mean seconds per 512 answers')], 1):
        values = [summary[d][field] for d in devices]
        fig.add_bar(y=devices, x=values, orientation='h', text=[f'{v:.3f}' for v in values],
                    textposition='outside', marker_color=['#007568','#4263aa','#995823','#88569e'], row=1,col=col)
        fig.update_xaxes(title=title, range=[0, max(values)*1.28], row=1,col=col)
        fig.update_yaxes(title='GPU', autorange='reversed', row=1,col=col)
    fig.update_layout(height=300, margin=dict(t=10,b=60), template='plotly_white', showlegend=False)
    aggregate = ''.join(f"""<tr><th>{d}</th><td>{r['seconds']:.2f} ± {r['sd']:.2f}</td>
        <td>{r['throughput']:,.0f}</td><td>{r['activity']:.1f}</td>
        <td>{r['cents']:.3f}</td><td>{r['startup']:.1f}</td></tr>""" for d,r in summary.items())
    notice = 'No measurements available for ' + ', '.join(missing) if missing else ''
    html = f"""<!doctype html><meta charset="utf-8"><title>1C · GPU comparison</title>
    <style>body{{max-width:1060px;margin:36px auto;color:#18344c;font:16px/1.5 system-ui}}
    table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{padding:9px;text-align:right;border-bottom:1px solid #ccdbe4}}
    th:first-child{{text-align:left}}tr:first-child{{background:#edf4f7}}a{{color:#006960}}</style>
    <strong>SQLGEN / 1C · 64 questions × 8 answers · 64 concurrent sequences unless marked L40S-128</strong>
    <p>{notice}</p><h1>Lowest warm cost per batch · {devices[0]}</h1>
    {fig.to_html(full_html=False,config=dict(displayModeBar=False))}
    <table><tr><th>GPU</th><th>Seconds ± SD</th><th>Tokens/s</th><th>GPU active %</th>
    <th>US cents/batch</th><th>Startup s</th></tr>{aggregate}</table>
    <p>Three matched batches. Tokens/s divides total tokens by total time. GPU activity measures how often kernels ran.
    Startup includes initialization, short warm-up and panel 42. Warm cost excludes startup.</p>
    <h2>Matched panels · open any GPU for its trace</h2>
    <table><tr><th>GPU</th><th>Seed</th><th>Seconds</th><th>Tokens/s</th><th>GPU %</th><th>Last five s</th>
    <th>Tokens</th><th>Length stops</th><th>US cents</th></tr>{''.join(details)}</table>
    <p>Estimated from Modal list prices for one GPU, four CPU cores and 16 GiB. Actual billing may differ.</p>"""
    if 'L40S-128' in summary:
        threshold = summary['A10']['cents'] / (100 * (GPU['L40S'] + HOST))
        html = html.replace('<h2>Matched panels', f'<p>L40S needs {threshold:.2f} seconds or less per batch to match A10 cost.</p><h2>Matched panels')
    (folder/'index.html').write_text(html)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    build(Path('artifacts/rl'))
