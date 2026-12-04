"""Compare verified equal-compute endpoints after each tranche."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .budgets import COMPUTE, EDGES, GRID, candidates
from .loss_surface import surface_report


def compare(records):
    """Group full endpoint summaries by budget; report measured winners and local slopes.

    Each input is one verified.json from the same reference-LR and packing audit.
    Require the scheduled sizes before interpreting a column. Interpolate only
    between the immediate neighbors of a unique, bracketed winner.
    """
    if not records:
        raise ValueError('Supply at least one endpoint')
    columns = {}
    for row in records:
        if (row['smoke'] or not row['scalar_history_verified'] or not row['chart_tables_verified']
                or row['reference_lr'] != records[0]['reference_lr'] or row['sample'] != records[0]['sample']):
            raise ValueError('Use verified full runs with the same recipe and packing sample')
        rung, shape = row['rung'], row['shape']
        column = columns.setdefault(rung, {})
        if shape in column or shape not in candidates(rung):
            raise ValueError(f'Duplicate or unexpected endpoint: {rung} {shape}')
        column[shape] = row

    summaries, bracketed = {}, []
    for rung, column in columns.items():
        missing = sorted(set(GRID[rung]) - column.keys())
        if missing:
            summaries[rung] = {'missing_shapes': missing}
            continue
        rows = sorted(column.values(), key=lambda r: r['parameters'])
        loss = np.array([r['final']['val/sql_loss'] for r in rows])
        if not np.isfinite(loss).all():
            raise ValueError('Compare finite endpoint losses')
        i = int(loss.argmin())
        best = rows[i]
        tied = [r['shape'] for r, value in zip(rows, loss) if value <= loss[i] + 0.002]
        summary = dict(best_measured=best['shape'], parameters=best['parameters'],
                       tokens=best['tokens'], loss=float(loss[i]), within_margin=tied)
        summaries[rung] = summary
        if len(tied) > 1:
            summary['decision'] = 'practical tie'
        elif i in (0, len(rows) - 1):
            summary['decision'] = 'open edge'
            if len(rows) == 3:
                summary['candidate_if_budgeted'] = EDGES[rung][int(i > 0)]
        else:
            summary['decision'] = 'bracketed'
            bracketed.append((COMPUTE[rung], best['parameters'], best['tokens']))
            x = np.log([r['parameters'] for r in rows[i-1:i+2]])
            a, b, _ = np.polyfit(x - x[1], loss[i-1:i+2], 2)
            if a > 0:
                vertex = x[1] - b / (2 * a)
                if x[0] < vertex < x[-1]:
                    summary['interpolated_parameters'] = round(math.exp(vertex))
    report = {'columns': summaries}
    if len(bracketed) >= 2:
        compute, sizes, tokens = np.log(bracketed).T
        report['measured_winner_slopes'] = dict(
            parameters=float(np.polyfit(compute, sizes, 1)[0]),
            tokens=float(np.polyfit(compute, tokens, 1)[0]),
            bracketed_columns=len(bracketed))
    if all(set(shapes).issubset(columns.get(k, {})) for k, shapes in GRID.items()):
        report['exploratory_loss_surface'] = surface_report(records)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summaries', type=Path, nargs='+')
    records = [json.loads(p.read_text()) for p in parser.parse_args().summaries]
    print(json.dumps(compare(records), indent=2))
