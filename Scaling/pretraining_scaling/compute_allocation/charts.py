"""W&B scatter panels built from completed, verified cooldown endpoints."""
import json
import math
import time

import wandb

from .budgets import COMPUTE, EDGES, GRID, candidates
from .compare import compare


def scatter_panels(records):
    """Return point-only charts. Each budget has its own pair of panels.

    Horizontal coordinates are total trainable parameters or cumulative input
    tokens, including the shared prefix. The vertical coordinate is the raw
    SQL cross-entropy at the end of cooldown. Partial grids can add measured
    points immediately; a best-loss point requires all scheduled shapes.
    """
    decisions = compare(records)['columns']
    charts = {}
    winners = []
    loss = 'SQL loss (nats/target)'
    size, tokens = 'Parameters (millions)', 'Input tokens (millions)'
    for rung, budget in COMPUTE.items():
        rows = sorted((r for r in records if r['rung'] == rung), key=lambda r: r['parameters'])
        if not rows:
            continue
        table = wandb.Table(columns=['Shape', size, tokens, loss, 'Estimated FLOPs', 'Run'])
        for row in rows:
            final_loss = row['final']['val/sql_loss']
            if not math.isfinite(final_loss):
                raise ValueError('Endpoint SQL loss must be finite')
            table.add_data(row['shape'], row['parameters'] / 1e6, row['tokens'] / 1e6,
                           final_loss, row['estimated_flops'], row['wandb_url'])
        for key, axis in (('parameters', size), ('tokens', tokens)):
            charts[f'{rung}/loss_vs_{key}'] = wandb.plot.scatter(
                table, axis, loss, title=f'{rung.upper()} ({budget:.1e} FLOPs) · SQL loss vs {axis}')
        decision = decisions[rung]
        if 'best_measured' in decision:
            winners.append([budget, decision['loss'], decision['best_measured'],
                            decision['decision'], ', '.join(decision['within_margin'])])
    if winners:
        table = wandb.Table(columns=['Target FLOPs', loss, 'Best observed shape', 'Decision',
                                     'Shapes within tie margin'], data=winners)
        charts['allocation/best_loss_vs_compute'] = wandb.plot.scatter(
            table, 'Target FLOPs', loss, title='Best measured SQL loss at each completed budget')
    return charts


def publish(root, reference_lr, entity):
    """Refresh a single study run from durable results for this exact recipe."""
    records = []
    for rung, shapes in GRID.items():
        for shape in candidates(rung):
            path = root / f'{shape}-lr-{reference_lr}' / rung / 'verified.json'
            if path.exists():
                row = json.loads(path.read_text())
                if (row['rung'], row['shape'], row['reference_lr']) != (rung, shape, reference_lr):
                    raise ValueError(f'Endpoint identity differs from directory: {path}')
                records.append(row)
    charts = scatter_panels(records)
    # A fixed ID lets a retry rebuild the same summary from the volume.
    with wandb.init(entity=entity, project='sqlgen-pretraining-scaling',
                    id=f'alloc-v1-{reference_lr}', name=f'Compute allocation · LR {reference_lr}',
                    group='compute-allocation', job_type='analysis', resume='allow') as run:
        run.log(charts)
        run_path, url = run.path, run.url
    expected = {key + '_table': len(chart.table.data) for key, chart in charts.items()}
    for delay in (0, 2, 4, 8, 16, 30):
        time.sleep(delay)
        summary = wandb.Api(timeout=30).run(run_path).summary
        if all((summary.get(key) or {}).get('nrows') == n for key, n in expected.items()):
            return dict(wandb_url=url, endpoints=len(records), verified_chart_rows=expected)
    raise RuntimeError(f'Incomplete uploaded comparison tables at {url}')
