"""Submit the sequential reference and compute study to a detached Modal app."""
import time

import modal

from .compute_allocation import launch as allocation
from .reference_lr import launch as reference
from .recipe import IMAGE

app = modal.App('sqlgen-sequential-scaling')
app.include(reference.app)
app.include(allocation.app)


@app.function(image=IMAGE, timeout=86400, max_containers=1)
def study(entity: str, prior_cost: float):
    """Run one worker at a time. prior_cost reserves dollars for earlier attempts."""
    start = time.monotonic()

    def affordable(seconds):
        elapsed = time.monotonic() - start
        return prior_cost + 0.00040 * (elapsed + 1.25 * seconds) <= 15

    def budget(seconds):
        if not affordable(seconds):
            raise RuntimeError('Reached estimated $15 study spending gate')

    def trial(peak):
        budget(1100)
        return reference.train.remote(peak, False, entity)['final']['val/sql_loss']

    peak = 0.02 * (6 / 13)**0.5
    loss = trial(0.007)
    if loss < 0.771876 - 0.002:
        peak = 0.007
        if trial(0.0035) < loss - 0.002:
            peak = 0.0035
    grid = allocation.preview.remote(peak)['grid']
    speeds = {}
    outcomes = []

    def endpoint(row):
        shape, rung = row['shape'], row['rung']
        if shape not in speeds:
            budget(360)
            smoke = allocation.train.remote(shape, rung, peak, True, entity)
            speeds[shape] = smoke['final']['perf/effective_non_pad_tokens_per_sec']
        budget(240 + row['tokens'] / speeds[shape])
        result = allocation.train.remote(shape, rung, peak, False, entity)
        allocation.refresh_charts.remote(peak, entity)
        outcomes.append(result)
        return result['final']['val/sql_loss']

    extended = False
    for rung in ('c1', 'c2', 'c3'):
        rows = [row for row in grid if row['rung'] == rung]
        losses = [endpoint(row) for row in rows if not row['optional']]
        best = losses.index(min(losses))
        if extended or best == 1 or sorted(losses)[1] - losses[best] <= 0.002:
            continue
        edge = [row for row in rows if row['optional']][int(best == 2)]
        # Reserve the remaining scheduled columns and two middle-rung batch trials.
        reserve = 2200 + sum(240 + r['tokens'] / speeds.get(r['shape'], 35000)
                             for r in grid if r['rung'] > rung and not r['optional'])
        if affordable(reserve + 600 + edge['tokens'] / speeds.get(edge['shape'], 35000)):
            endpoint(edge)
            extended = True
    return outcomes


if __name__ == '__main__':
    # spawn returns a call ID once Modal accepts the input. All later decisions
    # execute inside study, so closing the submitting shell cannot strand a rung.
    with modal.enable_output(), app.run(detach=True):
        call = study.spawn('dkbsingh7-iit-delhi', 0.55)
        print('Coordinator call:', call.object_id, flush=True)
