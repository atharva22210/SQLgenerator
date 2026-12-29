"""Validate one-update history against TensorBoard and a readable scalar report."""
import json
from math import isclose
from pathlib import Path
import sys

from RL.local_training_dashboards.dashboard import build, read_updates, series


def render(folder):
    """Rebuild the local report and verify every event's step, tag and value."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    history = folder/'history.jsonl'
    rows = read_updates(history)
    if len(rows) != 1 or rows[0]['optimizer_update'] != 1:
        raise ValueError('Expected one completed update')
    curves = series(rows)
    if len(curves) != len(rows[0])-1:
        raise ValueError('Expected finite scalar metrics')
    build(history, folder)
    events = EventAccumulator(str(folder/'tensorboard')).Reload()
    if set(events.Tags()['scalars']) != set(curves):
        raise ValueError('TensorBoard tag mismatch')
    for key, values in curves.items():
        point, = events.Scalars(key)
        if point.step != 1 or not isclose(point.value, values[0], rel_tol=1e-6):
            raise ValueError(key)
    page = folder/'dashboard.html'
    html = page.read_text()
    # Check actual serialized traces rather than inferring them from configuration.
    _, fragment = html.rsplit('Plotly.newPlot(', 1)
    data, _ = json.JSONDecoder().raw_decode(fragment[fragment.index('['):])
    if len(data) != 4 or any(t['x'] != [1] or t['y'] != curves[t['name']] for t in data):
        raise ValueError('Plotly data disagrees with history')
    batch = folder/'batch.json'
    if batch.exists():
        from .snapshot import write_snapshot
        write_snapshot(rows[0], json.loads(batch.read_text())['groups'], page)
    else:
        # Synthetic checks and older downloads may have only scalar history.
        cells = ''.join(f'<tr><td>{key.replace("_"," ")}</td><td>{v[0]:.7g}</td></tr>'
                        for key,v in sorted(curves.items()))
        page.write_text(html.replace('</style>', '</style><table>'+cells+'</table>', 1))
    print('Validated scalar count', len(curves), page)


if __name__ == '__main__':
    render(Path(sys.argv[1]))
