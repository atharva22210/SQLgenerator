"""Plot measured verifier service times and a separate overlap simulation."""
import json
from pathlib import Path
import sys

from plotly.subplots import make_subplots


def remaining(times, size, durations):
    """Estimate wait after the final answer for one serial client.

    Each submission waits for both its last answer and the prior batch.
    This excludes transport and assumes the archived service times transfer.
    """
    if len(times) != size * len(durations):
        raise ValueError('Completion and service traces have different lengths')
    end = 0
    for ready, duration in zip(times[size-1::size], durations, strict=True):
        end = max(end, ready) + duration
    return end - times[-1]


def build(path):
    """Write a standalone HTML report beside a 1D JSON file using local A10 traces."""
    data = json.loads(path.read_text())
    runs = data['runs']
    if any(len(r['rewards']) != 512 or r['rewards'] != runs[0]['rewards'] or r['mismatches']
           for r in runs):
        raise ValueError('Investigate reward drift before comparing speed')
    labels = [f"{r['size']} · run {i}" for i, r in enumerate(runs, 1)]
    fig = make_subplots(rows=2, cols=1, vertical_spacing=.22, subplot_titles=[
        'Measured · score all 512 answers', 'Estimated · wait after generation with overlapping verification'])
    fig.add_bar(x=labels, y=[r['elapsed'] for r in runs], showlegend=False,
                text=[f"{r['elapsed']:.2f} s" for r in runs], marker_color='#007568', row=1, col=1)
    traces = sorted((path.parent.parent/'1b/matched_baseline').glob('*/*.json'))
    if len(traces) != 4:
        raise ValueError('Expected one A10 baseline trial with four traces')
    for trace in traces[1:]:
        panel = json.loads(trace.read_text())
        times = [t for t, _, count, *_ in panel['events'] for _ in range(count)]
        values = [remaining(times, r['size'], r['batches']) for r in runs]
        print(panel['panel_seed'], [round(x, 3) for x in values])
        fig.add_bar(x=labels, y=values, name=f"Panel {panel['panel_seed']}", row=2, col=1)
    fig.update_xaxes(title_text='Answers per submission · replay order')
    fig.update_yaxes(title_text='Elapsed seconds', rangemode='tozero')
    fig.update_layout(template='plotly_white', height=850, title='1D · Four CPU workers · local MySQL',
                      legend=dict(orientation='h', y=-.15))
    fig.write_html(path.with_suffix('.html'))


if __name__ == '__main__':
    build(Path(sys.argv[1]))
