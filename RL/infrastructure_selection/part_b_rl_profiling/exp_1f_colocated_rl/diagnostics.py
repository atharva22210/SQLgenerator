"""Plot historical response lengths and matched A10 trials from local JSON."""
import json
import math
from pathlib import Path
import statistics
import sys
import plotly.graph_objects as go
from .plan import CAPS


def build(folder):
    """Read one benchmark directory and its sibling lengths.json, then render offline."""
    data = json.loads((folder.parent/'lengths.json').read_text())
    samples = data['samples']
    correct = [a for a in samples if a[2]==1]
    # Historical body lengths exclude EOS. A body equal to the cap lacks room
    # for that token even if the closing SQL tag has already been emitted.
    hits = [a for a in samples if a[1] >= CAPS[a[0]]]
    page = ["""<!doctype html><meta charset=utf-8><title>1F · Length and timing</title>
    <style>body{font:17px/1.55 system-ui;color:#183048;max-width:1050px;margin:40px auto;padding:0 4%}
    th,td{text-align:right;border-bottom:1px solid #d9e3ec;padding:8px 13px}th:first-child,td:first-child{text-align:left}
    h2{margin-top:42px}strong{color:#006f64}</style><h1>How much room do answers need?</h1>"""]
    page.append(f'<p>{len(data["reference"]):,} reference queries · {len(samples):,} sampled answers · {len(correct):,} verified correct · {sum(a[2] is None for a in samples)} unscored</p>')
    page.append('<table><tr><th>Length in tokens</th><th>Median</th><th>P90</th><th>P95</th><th>P99</th><th>Max</th></tr>')
    for label, values in [('Reference SQL',data['reference']),('Correct generated SQL',[a[3] for a in correct]),
                          ('Correct answer including reasoning',[a[1] for a in correct])]:
        page.append('<tr><td>'+label+'</td>'+''.join(f'<td>{sorted(values)[math.ceil(p*len(values))-1]}</td>' for p in (.5,.9,.95,.99,1))+'</tr>')
    page.append('</table><p>Nearest-rank percentiles. Answer lengths omit EOS. The cap includes EOS.</p>')
    fig = go.Figure()
    for label,values in [('Longest known correct answer + EOS',[max(a[1]+1 for a in correct if a[0]==b) for b in CAPS]),
                         ('Proposed total cap', list(CAPS.values()))]:
        fig.add_bar(name=label,x=list(CAPS),y=values,text=values,textposition='auto')
    fig.update_layout(template='plotly_white',xaxis_title='Requested thinking budget',yaxis_title='Total answer tokens',
                      legend=dict(orientation='h',y=1.12),height=400)
    page.append(fig.to_html(full_html=False,include_plotlyjs=True))
    page.append(f'<p><strong>{len(hits)} historical answers would reach these caps.</strong> Of those, {sum(a[2]==1 for a in hits)} were correct and {sum(a[2] is None for a in hits)} unscored. This is a length check, not a prediction of future accuracy.</p>')
    rows = [r for file in ('separate','inprocess') for r in json.loads((folder/(file+'.json')).read_text())]
    names = dict(original='Original batch',resident='Batch + trainer',batch='Same process',stream='Streaming',overlap='Streaming + verifier')
    page.append('<h2>How long did 512 answers take?</h2><p>Two matched sets of 64 prompts × 8 answers. Times exclude warm-up and any remaining verification wait. Hover for token counts and longest answer.</p>')
    fig = go.Figure()
    for panel in (3,4):
        group = [next(r for r in rows if r['mode']==m and r['panel']==panel) for m in names]
        fig.add_bar(name=f'Prompt set {panel}',x=list(names.values()),y=[r['seconds'] for r in group],
                    text=[f"{r['seconds']:.1f}s" for r in group],textposition='auto',
                    customdata=[[r['tokens'],r['longest']] for r in group],
                    hovertemplate='%{x} · %{y:.2f} s<br>%{customdata[0]} tokens · longest %{customdata[1]}<extra>%{fullData.name}</extra>')
    fig.update_layout(template='plotly_white',xaxis_title='Inference setup',yaxis_title='Generation time (seconds)',
                      legend=dict(orientation='h',y=1.12),height=430)
    page.append(fig.to_html(full_html=False,include_plotlyjs=False))
    page.append('<table><tr><th>Setup</th><th>Set 3 (s)</th><th>Set 4 (s)</th><th>Mean (s)</th><th>Sample SD (s)</th><th>Tokens/s</th></tr>')
    for mode,label in names.items():
        group=sorted((r for r in rows if r['mode']==mode),key=lambda r:r['panel'])
        times=[r['seconds'] for r in group]
        page.append(f'<tr><td>{label}</td>'+''.join(f'<td>{x:.2f}</td>' for x in times+[statistics.mean(times),statistics.stdev(times)])+f'<td>{sum(r["tokens"] for r in group)/sum(times):,.0f}</td></tr>')
    page.append('</table><p>The first two setups use a separate vLLM process. The final three share a process with the learner. Different sampled lengths can affect elapsed time. Two sets cannot establish a reliable winner.</p>')
    (folder/'index.html').write_text('\n'.join(page))


if __name__=='__main__':
    build(Path(sys.argv[1]))
