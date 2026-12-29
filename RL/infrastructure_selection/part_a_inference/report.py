"""Build the four interactive diagnostics offline from one saved benchmark."""
import json
import sys
from collections import Counter
from math import ceil
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def completion(events, total):
    """Return individual finish times and nearest-rank percentiles in seconds.

    Multiple child sequences can finish in the same engine step. Count all
    of them, even when their parent question still has unfinished answers.
    """
    times = [t for t, _, count, *_ in events for _ in range(count)]
    if len(times) != total or not total:
        raise ValueError('Incomplete finish trace')
    return times, {p: times[ceil(total*p/100)-1] for p in (50, 90, 95, 99, 100)}


def report(data, output):
    """Validate token and completion counts and write a standalone HTML report."""
    answers, events = data['answers'], data['events']
    tokens = sum(a['length'] for a in answers)
    if len(answers) != 512 or sum(e[1] for e in events) != tokens:
        raise ValueError('Trace disagrees with returned answers')
    times, ranks = completion(events, len(answers))
    elapsed = data['elapsed']
    print('init, warm, elapsed', data['init'], data['warm'], elapsed)
    print(tokens, tokens/elapsed, len(answers)/elapsed, ranks)
    print(Counter(a['finish'] for a in answers), max(a['length'] for a in answers))
    fig = make_subplots(rows=3, cols=2, specs=[[{}, {}], [{}, {}], [{}, {}]],
                        subplot_titles=['Answer length · tokens', 'Answers completed · %',
                                        'Scheduler · sequences', 'Output tokens/s · 1 s bins',
                                        'GPU utilization · %', 'GPU memory · GiB'])
    for budget in ('zero', 'low', 'medium', 'high'):
        values = [a['length'] for a in answers if a['budget'] == budget]
        print(budget, sum(values)/len(values), max(values))
        fig.add_histogram(x=values, name=budget, xbins=dict(start=0, size=32, end=1568),
                          row=1, col=1)
    fig.add_scatter(x=[0]+times, y=[100*i/512 for i in range(513)], line_shape='hv',
                    mode='lines', showlegend=False, row=1, col=2)
    stats = [e for e in events if e[3] is not None]
    print('scheduler samples', len(stats))
    for i, label in enumerate(('Running', 'Waiting'), 3):
        fig.add_scatter(x=[e[0] for e in stats], y=[e[i] for e in stats],
                        mode='lines', name=label, row=2, col=1)
    bins = Counter()
    for t, count, *_ in events:
        bins[int(t)] += count
    # Exclude the partial final second to keep all rate bins comparable.
    fig.add_bar(x=[i+.5 for i in range(int(elapsed))], width=1, y=[bins[i] for i in range(int(elapsed))],
                showlegend=False, row=2, col=2)
    t, util, mem = zip(*data['gpu'])
    print('GPU samples, mean utilization, peak GiB', len(t), sum(util)/len(t), max(mem))
    for col, values in enumerate((util, mem), 1):
        fig.add_scatter(x=t, y=values, mode='lines', showlegend=False, row=3, col=col)
    fig.update_layout(template='plotly_white', height=1130, margin=dict(t=140), barmode='stack',
                      title=f"{data.get('device', 'A10')} · 512 answers in {elapsed:.2f} s · {tokens/elapsed:,.0f} tokens/s",
                      legend=dict(orientation='h', y=-.12))
    fig.update_xaxes(title_text='Seconds from submission')
    fig.update_xaxes(title_text='Generated tokens', row=1, col=1)
    labels = ['Answers (count)', 'Completed answers (%)', 'Sequences (count)',
              'Generated tokens/s', 'GPU active time (%)', 'Used GPU memory (GiB)']
    for i, label in enumerate(labels):
        row, col = i//2+1, i%2+1
        fig.update_yaxes(title_text=label, rangemode='tozero', automargin=True, row=row, col=col)
        if i in (1, 4):
            fig.update_yaxes(range=[0, 103], row=row, col=col)
        if i:
            fig.update_xaxes(range=[0, elapsed], row=row, col=col)
            fig.add_vrect(x0=ranks[99], x1=ranks[100], fillcolor='#e6a23b', opacity=.16,
                          layer='below', line_width=0, row=row, col=col)
    config = data.get('config', {})
    mode = 'Eager' if config.get('eager', True) else 'CUDA graphs'
    order = 'high first' if data.get('long_first') else 'shuffled'
    fig.update_layout(title_subtitle_text=(
        f"{mode} · {config.get('seqs', 64)} sequences · panel {data.get('panel_seed', 42)} · {order}"
        f"<br>Amber = final five answers ({ranks[100]-ranks[99]:.2f} s). GPU active time measures kernel activity."
        "<br>Throughput bars show complete seconds only."))
    fig.write_html(output)


if __name__ == '__main__':
    path = Path(sys.argv[1])
    report(json.loads(path.read_text()), path.with_suffix('.html'))
