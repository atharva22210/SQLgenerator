"""Build a standalone, offline investigation from three saved one-pass trial JSONs."""
import json
import sys
from pathlib import Path
from statistics import mean

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

COLORS = ['#04776a', '#aa6000', '#ad2857']
RATES = ['1e-5', '3e-5', '1e-4']


def series(history, field, scale=1):
    """Return per-update values and trailing means. Never blend the short batch into a trend."""
    raw = [row[field]*scale for row in history]
    trend = [mean(raw[i-4:i+1]) if 4 <= i < 23 else None for i in range(24)]
    return raw, trend


def chart(runs, field, title, unit, note, scale=1):
    """Draw three matched training series with a separate marker for the last nine prompts."""
    fig = go.Figure()
    for label, color, run in zip(RATES, COLORS, runs, strict=True):
        raw, trend = series(run['history'],field,scale)
        for values, smooth in [(raw,False),(trend,True)]:
            fig.add_scatter(x=list(range(1,25)), y=values, name=label,
                            visible=not smooth, mode='lines+markers',
                            line=dict(color=color,width=2.4),
                            marker=dict(size=[5]*23+[10],symbol=['circle']*23+['diamond']),
                            hovertemplate=label+' · %{y:.3g}<extra></extra>')
    fig.add_vrect(x0=23.5,x1=24.5,fillcolor='#e6ebf0',line_width=0,layer='below')
    fig.update_layout(template='plotly_white',height=335,hovermode='x unified',
                      font=dict(family='Arial',color='#24384c'),margin=dict(l=67,r=15,t=54,b=57),
                      showlegend=False, xaxis=dict(title='Optimizer update',range=[.5,24.5],
                      tickvals=[1,5,10,15,20,24]),yaxis=dict(title=unit,gridcolor='#e3e9ee'),
                      updatemenus=[dict(type='buttons',direction='right',x=0,xanchor='left',y=1.23,
                      buttons=[dict(label=name,method='restyle',args=[{'visible':[i%2==j for i in range(6)]}])
                               for j,name in enumerate(['Each update','5-update average'])])])
    plot = fig.to_html(full_html=False,include_plotlyjs=False,config={'displayModeBar':False,'responsive':True})
    return f'<article><h3>{title}</h3><p>{note}</p>{plot}</article>'


def report(paths):
    """Read LR3, LR4 and LR5 paths in order and save investigation.html beside LR3."""
    runs = [json.loads(p.read_text()) for p in paths]
    if len({r['manifest'] for r in runs})!=1 or [r['lr'] for r in runs]!=list(map(float,RATES)):
        raise ValueError('Expected matched 1e-5, 3e-5 and 1e-4 runs')
    for r in runs:
        h = r['history']
        if (r['beta']!=.01 or [t['optimizer_update'] for t in h]!=list(range(1,25))
                or [t['responses'] for t in h]!=[512]*23+[72]):
            raise ValueError('Expected one complete pass at beta 0.01')
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>What changed during GRPO?</title><style>
    *{box-sizing:border-box}body{background:#f3f6f8;color:#172e42;font:16px/1.5 system-ui;margin:auto;max-width:1320px;padding:0 3% 48px}
    h1{font-size:clamp(26px,4vw,44px);letter-spacing:-.04em;margin:8px 0}h2{margin:34px 0 4px}
    p{color:#456074;margin:6px 0 14px}header{padding-top:30px}small{letter-spacing:.1em;font-weight:bold}
    nav{position:sticky;top:0;background:#fff;z-index:10;padding:12px;border-bottom:1px solid #dce4ea}
    b{margin-right:18px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,475px),1fr));gap:16px}
    article,.table{background:white;padding:16px;border:1px solid #dce4ea;border-radius:12px;min-width:0}
    article h3{margin:0}article p{font-size:14px;min-height:44px}.table{overflow:auto}
    table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
    td,th{text-align:right;padding:9px;border-bottom:1px solid #e0e8ef;white-space:nowrap}
    td:first-child,th:first-child{text-align:left}th{font-size:14px}
    </style><script>""" + get_plotlyjs() + """</script><body>
    <header><small>SQL GRPO &nbsp; / &nbsp; ONE PASS &nbsp; / &nbsp; β = 0.01</small>
    <h1>What changed during GRPO?</h1>
    <p>At 1e-4, answers got shorter and budget adherence rose. SQL accuracy on the fixed validation set barely changed between halfway and the end. These are separate measurements. Only the SQL verdict supplies the binary reward.</p></header>
    <nav>Peak LR &nbsp; """ + ''.join(f'<b style="color:{c}">● {n}</b>' for c,n in zip(COLORS,RATES)) + """</nav>
    <h2>01 &nbsp; Did better adherence mean better SQL?</h2>
    <p>Each row covers the same 250 held-out questions under four budgets, one greedy answer per pair. The last four columns split all 1,000 answers into mutually exclusive outcomes.</p>
    <div class="table"><table><tr><th>Peak LR</th><th>Update</th><th>Correct</th><th>Within budget</th>
    <th>Both</th><th>Within but wrong</th><th>Correct but outside</th><th>Neither</th></tr>"""
    for label,r in zip(RATES,runs):
        for step in ('12','24'):
            v = r['validation'][step]
            if len(v)!=1000 or any(a['correct'] is None for a in v):
                raise ValueError('Require complete validation judgments')
            both,wrong,out,neither = [sum(a['correct']==c and a['adherent']==b for a in v)
                                      for b in (True,False) for c in (1,0)]
            html += (f'<tr><td>{label}</td><td>{step}</td><td>{(both+out)/10:.1f}%</td>'
                     f'<td>{(both+wrong)/10:.1f}%</td><td>{both}</td><td>{wrong}</td>'
                     f'<td>{out}</td><td>{neither}</td></tr>')
    html += """</table></div><h2>02 &nbsp; What signal reached the trainer?</h2>
    <p>Each point describes answers sampled <strong>before</strong> that update. The three runs share questions at each step, but different steps use different questions. Compare rates at the same step. Validation above is measured after the update.</p>
    <p>Updates 1–23 each sampled 64 questions × 8 answers. The shaded diamond at 24 covers only 9 × 8. The average uses five consecutive full updates ending at the indicated step. Hover to compare rates.</p>"""
    sections = [
        ('',[
         ('mean_reward','How many answers earned reward?','Correct answers (%)','Mean binary SQL reward across answers kept for training. Incomplete SQL at the cap earns zero.',100),
         ('mixed_fraction','How often could GRPO compare answers?','Mixed groups (%)','At least one correct and one wrong answer among eight. These groups supply the correctness gradient.',100),
         ('all_wrong','Where did all eight attempts fail?','All wrong (%)','Eight zeros leave no better answer to reinforce within that group.',100),
         ('all_correct','Where did all eight succeed?','All correct (%)','Eight ones increase mean reward but also give zero relative advantage. KL can still affect the update.',100)]),
        ('03 &nbsp; Did the model change how much it writes?',[
         ('length_mean','Average answer length','Tokens per answer','Generated tokens only, including thinking, tags and SQL. Prompt tokens and padding are excluded.',1),
         ('length_p95','Long answers','95th percentile (tokens)','About 5% of answers were longer than this value in each update.',1),
         ('adherent','Thinking-budget adherence','Adherent answers (%)','Checks completion, valid thinking structure and the requested thinking limit. SQL can still be wrong.',100),
         ('truncation','Generation stopped at the limit','Length stops (%)','The total answer limit includes SQL. A complete tagged query at the cap can still earn reward.',100)]),
        ('04 &nbsp; How far did the policy move?',[
         ('reference_kl','Distance from the frozen starting model','KL (nats/token)','Measured on sampled tokens. Larger values mean the token probabilities changed more, regardless of correctness.',1),
         ('entropy_nats','How predictable was the next token?','Entropy (nats/token)','Lower entropy means probability is more concentrated. It does not measure SQL accuracy.',1)])]
    for heading,charts in sections:
        if heading:
            html += f'<h2>{heading}</h2>'
        html += '<div class="grid">'+''.join(chart(runs,*args) for args in charts)+'</div>'
    html += """<p>Reward, group outcomes and lengths exclude groups with unresolved verdicts. Adherence and length stops cover all sampled answers. The logs contain no per-answer training link between length and reward, or separate thinking and SQL lengths. These trends cannot establish why the model changed.</p></body></html>"""
    (paths[0].parent/'investigation.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    report(list(map(Path,sys.argv[1:])))
