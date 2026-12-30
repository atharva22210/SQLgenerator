"""Compare saved trials on identical question-budget pairs, including missing judgments."""
import json
import sys
from pathlib import Path
from statistics import mean


def compare(runs):
    """Return paired counts and percentages keyed by candidate and evaluation step."""
    if len({r['manifest'] for r in runs})!=1:
        raise ValueError('Different prompts or seeds')
    panels = {}
    for r in runs:
        if r['label']!='SFT' and [h['responses'] for h in r['history']]!=[512]*23+[72]:
            raise ValueError('Incomplete pass')
        for step,rows in r['validation'].items():
            panels[r['label'],int(step)] = rows
    base = panels['SFT',0]
    if any([(a['source'],a['budget']) for a in rows]!=[(a['source'],a['budget']) for a in base]
           for rows in panels.values()):
        raise ValueError('Misaligned validation panels')
    common = [i for i in range(len(base)) if all(rows[i]['correct'] is not None for rows in panels.values())]
    summary = []
    for (label,step),rows in panels.items():
        for field,value in [('all','all')]+[(f,v) for f in ('source','budget') for v in sorted({a[f] for a in base})]:
            ids = [i for i in common if field=='all' or base[i][field]==value]
            if not ids:
                raise ValueError('No common judgments')
            delta = [rows[i]['correct']-base[i]['correct'] for i in ids]
            result = dict(label=label,step=step,panel=value,n=len(ids),wins=delta.count(1),losses=delta.count(-1))
            for metric in ('correct','adherent','formatted','truncated'):
                result[metric] = round(100*mean(rows[i][metric] for i in ids),3)
            summary.append(result)
    return summary


def report(paths):
    """Read trial JSON paths and write a comparison table and labeled charts alongside SFT."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    runs = [json.loads(p.read_text()) for p in paths]
    rows = compare(runs)
    dest = paths[0].parent
    (dest/'paired.json').write_text(json.dumps(rows,indent=2))
    fig = make_subplots(rows=2,cols=2,subplot_titles=['SQL execution accuracy','Final budget adherence',
                                                      'Distance from SFT-1','Gradient before clipping'],
                        vertical_spacing=.22)
    base = next(a for a in rows if a['label']=='SFT' and a['panel']=='all')
    # Keep each setting's color stable when adding trials or changing file order.
    colors = dict(SFT='#444444', LR1='#0072B2', LR2='#D55E00', LR3='#009E73',
                  KL1='#CC79A7', KL3='#7342A1', LR4='#A36C00', LR5='#B21B38')
    for r in runs:
        color = colors[r['label']]
        label = r['label']
        # The baseline has optimizer settings only for its disposable smoke update.
        name = 'SFT-1 baseline' if label == 'SFT' else (
            f"LR {r['lr']:.0e} · β {r['beta']:g}".replace('e-0', 'e-')
        )
        data = [a for a in rows if a['label']==label and a['panel']=='all']
        print(data, 'seconds',round(r['gpu_elapsed_s']), 'excluded',sum(h['excluded_groups'] for h in r['history']))
        budgets = [a for a in rows if a['label']==label and a['step'] in (0,24) and a['panel'] in ('zero','low','medium','high')]
        fig.add_trace(go.Bar(name=name,legendgroup=name,marker_color=color,x=[a['panel'] for a in budgets],
                             y=[a['adherent'] for a in budgets]),1,2)
        if label=='SFT':
            fig.add_hline(y=base['correct'],line_dash='dot',row=1,col=1)
            continue
        for col,row,series,x,y in [(1,1,[base]+data,'step','correct'),(1,2,r['history'],'optimizer_update','reference_kl'),
                                   (2,2,r['history'],'optimizer_update','raw_gradient_norm')]:
            fig.add_trace(go.Scatter(name=name,legendgroup=name,showlegend=False,line_color=color,
                                     x=[a[x] for a in series],y=[a[y] for a in series]),row,col)
    for row,col,y in [(1,1,'Correct (%)'),(1,2,'Adherent (%)'),(2,1,'KL (nats/token)'),(2,2,'L2 norm')]:
        fig.update_yaxes(title_text=y,row=row,col=col)
        fig.update_xaxes(title_text='Thinking budget' if (row,col)==(1,2) else 'Optimizer update',row=row,col=col)
    fig.update_xaxes(categoryorder='array',categoryarray=['zero','low','medium','high'],row=1,col=2)
    fig.update_layout(template='plotly_white',height=800,title=f"One pass · {base['n']} common validation answers")
    fig.write_html(dest/'comparison.html')


if __name__=='__main__':
    report(list(map(Path,sys.argv[1:])))
