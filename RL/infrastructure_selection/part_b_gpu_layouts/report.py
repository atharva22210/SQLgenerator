"""Compare completed 1F and 1G runs on a single elapsed-time axis."""
import json
from pathlib import Path
import statistics
import sys

import plotly.graph_objects as go

LABELS = ('Colocated','Synchronous','Asynchronous')
COLORS = ('#11675d','#486aac','#b25014')
# USD/second, Modal list prices. Use the same resource assumptions as 1F.
DEVICE = .000275 + 4*.0000131 + 16*.00000222
JUDGE = 4*.0000131 + 8*.00000222


def summarize(data, mode):
    """Validate schedule and return warm end-to-end timing and full-job cost.

    Start at the second batch submission and stop after the final log write.
    Async submission overlaps update one. Subtracting its completion time
    would drop some of batch two from the comparison.
    """
    rows = data['history']
    if len(rows)!=10 or data.get('mode','colocated')!=mode:
        raise ValueError('Expected ten updates in layout order')
    n = 1 if mode=='colocated' else 2
    for step, row in enumerate(rows,1):
        lag = int(mode=='async' and step>1)
        if (row['optimizer_update'],row['policy_version'],row['tensors'],row['responses']) != (
                step,step-1-lag,123,512):
            raise ValueError('Unexpected rollout identity or weights')
        if n==2:
            if not row['sample_start_s']<=row['sample_end_s']<=row['train_start_s']<=row['learner_end_s']<=row['end_s']:
                raise ValueError('Invalid timing order')
            if step>1 and not lag and row['sample_start_s'] < rows[step-2]['end_s']:
                raise ValueError('Synchronous batches overlapped')
    warm = rows[1:]
    seconds = (sum(r['step_s']+r['logging_s'] for r in warm) if n==1 else
               rows[-1]['end_s']-warm[0]['sample_start_s'])
    cost = n*DEVICE*data['gpu_elapsed_s'] + JUDGE*(data.get('cpu_startup_s',0)+data['gpu_elapsed_s'])
    def avg(key):
        return statistics.mean(r[key] for r in warm)
    return dict(warm_s=seconds/9, gpu_s=n*seconds/9, wall_s=data.get('wall_s'), worker_s=data['gpu_elapsed_s']+data.get('cpu_startup_s',0), cost=cost,
                warm_cost=(n*DEVICE+JUDGE)*seconds/9, tokens_s=sum(r['sampled_tokens'] for r in warm)/seconds,
                generate_s=avg('generation_s'), train_s=avg('train_s'), wait_s=avg('wait_s'),
                refresh_s=avg('refresh_s'), peak_gib=max(r['peak_gib'] for r in rows),
                trained=sum(r['trained_answers'] for r in rows), mean_clip=avg('clip_fraction'),
                mean_outside=avg('outside_clip'), ratio_min=min(r['ratio_mean'] for r in warm),
                ratio_max=max(r['ratio_mean'] for r in warm), final_kl=rows[-1]['reference_kl'],
                max_lag=max(r['optimizer_update']-1-r['policy_version'] for r in rows),
                sampler_gap_s=seconds/9-avg('generation_s'), learner_gap_s=seconds/9-avg('train_s'))


def build(paths):
    """Read three result files in layout order and write local charts beside 1G runs."""
    runs = [json.loads(p.read_text()) for p in paths]
    if len(runs)!=3 or runs[1]['identity']!=runs[2]['identity'] or any(r['caps']!=runs[0]['caps'] for r in runs):
        raise ValueError('Mismatched inputs')
    stats = [summarize(r,m) for r,m in zip(runs,('colocated','sync','async'))]
    out = paths[-1].parent.parent
    (out/'comparison.json').write_text(json.dumps(dict(zip(LABELS,stats)),indent=2))
    html = ["""<!doctype html><meta charset="utf-8"><title>1G · GPU layouts</title>
    <style>body{max-width:1024px;margin:42px auto;padding:0 4%;font:17px/1.5 system-ui;color:#153450}
    th,td{padding:10px;text-align:right;border-bottom:1px solid #cfdae7}h2{margin:40px 0 4px}p{max-width:82ch}</style>
    <h1>Does the second A10 pay for itself?</h1>
    <p>Ten updates per layout. Each sampled 640 questions × eight answers. Colocated used microbatches of 16, both split runs used 32. Warm timing covers the second batch submission through the final log write, including checkpoints.</p>
    <table><tr><th>Layout</th><th>Warm s/update</th><th>Tokens/s</th><th>Warm US¢/update</th><th>Worker time (min)</th><th>Compute (USD)</th></tr>"""]
    for name,s in zip(LABELS,stats):
        html.append(f"<tr><td>{name}</td><td>{s['warm_s']:.2f}</td><td>{s['tokens_s']:,.0f}</td><td>{100*s['warm_cost']:.2f}</td><td>{s['worker_s']/60:.2f}</td><td>{s['cost']:.3f}</td></tr>")
    html.append('</table><p>Estimated compute charges include the CPU verifier. Worker time adds CPU setup to GPU execution including startup. Estimates exclude queues and idle billing. Async client wall time was unavailable.</p>')

    first_chart = True

    def chart(fig,title,note,x,y):
        nonlocal first_chart
        fig.update_layout(template='plotly_white',height=380,xaxis_title=x,yaxis_title=y,
                          margin=dict(t=60,b=65), legend=dict(orientation='h',y=1.16))
        html.append(f'<h2>{title}</h2><p>{note}</p>')
        html.append(fig.to_html(full_html=False,include_plotlyjs=first_chart,config=dict(displayModeBar=False)))

        first_chart = False

    fig = go.Figure()
    for name, color, s in zip(LABELS, COLORS, stats):
        fig.add_scatter(name=name, mode='markers', x=[s['warm_s']], y=[100*s['warm_cost']],
                        marker=dict(color=color,size=17),
                        hovertemplate='%{x:.2f} s · %{y:.2f} US cents<extra>%{fullData.name}</extra>')
    fig.update_yaxes(rangemode='tozero')
    chart(fig,'What does an update cost?', 'Lower costs appear toward the bottom. Faster updates appear farther left. Each point averages nine warm batches.',
          'Elapsed seconds per update','Estimated US cents per update')

    for key,title,unit,note,scale in [
        ('generation_s','Time to generate 512 answers','Generation (seconds)','The first batch can include extra startup work.',1),
        ('train_s','Time on the learner','Training (seconds)','Updates 5 and 10 include a diagnostic forward pass. Saving is measured separately.',1),
        ('outside_clip','How often did probabilities drift?','Tokens outside the range (%)','Before the update, compare the learner probability with the probability recorded during generation. The allowed range is 0.8 to 1.2.',100),
        ('reference_kl','Distance from the frozen policy','Sampled KL (nats/token)','Different training samples can move this estimate. It does not measure validation accuracy.',1)]:
        fig=go.Figure()
        for name,color,run in zip(LABELS,COLORS,runs):
            fig.add_scatter(name=name,x=list(range(1,11)),y=[scale*r[key] for r in run['history']],
                            mode='lines+markers',line_color=color)
        fig.update_xaxes(dtick=1)
        chart(fig,title,note,'Optimizer update',unit)

    fig=go.Figure()
    for name,run in zip(LABELS[1:],runs[1:]):
        origin=run['history'][1]['sample_start_s']
        for key,start,label,color in [('generation_s','sample_start_s','Sampler','#486aac'),('train_s','train_start_s','Learner','#b25014')]:
            rows=run['history'][1:5]
            fig.add_bar(name=name+' '+label,orientation='h',y=[name+' '+label]*4,
                        base=[r[start]-origin for r in rows],x=[r[key] for r in rows],
                        text=[str(r['optimizer_update']) for r in rows],marker_color=color,
                        hovertemplate='Duration %{x:.2f}s · batch %{text}<extra></extra>',showlegend=False)
    fig.update_layout(barmode='overlay')
    chart(fig,'Where did work overlap?','Batches 2–5, aligned at batch 2 submission. Numbers identify batches. Gaps include verification, communication, checkpointing and waiting. These are host timings, not GPU utilization.','Elapsed seconds','Device role')
    (out/'index.html').write_text('\n'.join(html))


if __name__ == '__main__':
    build([Path(p) for p in sys.argv[1:]])
