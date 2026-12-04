"""Rebuild the study figures from verified endpoints in ../measurements.csv."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE.parent / 'measurements.csv').open() as stream:
    rows = list(csv.DictReader(stream))
budgets = ['c1', 'c2', 'c3']
colors = ['#28688d', '#ac542e', '#207960']
shapes = ['4x128', '6x192', '9x256']
allocated = [r for r in rows if r['stage'] == 'allocation']


def values(records, key):
    """Read numeric coordinates from endpoint records in their given order."""
    return np.array([float(r[key]) for r in records])


def save(fig, name):
    for ax in fig.axes:
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(HERE / name, dpi=180, bbox_inches='tight')
    plt.close(fig)


def ticks(ax, axis, positions):
    setter = ax.set_xticks if axis == 'x' else ax.set_yticks
    setter(positions)
    tick_axis = ax.xaxis if axis == 'x' else ax.yaxis
    tick_axis.set_major_formatter(ScalarFormatter())
    tick_axis.set_minor_formatter(NullFormatter())


fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
winners, tuned = [], []
for k, shape, color in zip(budgets, shapes, colors):
    group = [r for r in allocated if r['budget'] == k]
    winners.append(min(group, key=lambda r: float(r['sql_loss'])))
    tuned.append(min([r for r in rows if r['stage'] == 'lr' and r['shape'] == shape],
                     key=lambda r: float(r['sql_loss'])))
    for ax, x, y in zip(axes, ['parameters', 'tokens', 'parameters'],
                        ['sql_loss', 'sql_loss', 'english_loss']):
        ax.scatter(values(group, x)/1e6, values(group, y), color=color, label=k.upper())
        ax.set_xscale('log')
        ax.set_xlabel('Parameters (millions)' if x == 'parameters' else 'Input tokens (millions)')
        ax.set_ylabel(('SQL' if y == 'sql_loss' else 'English') + ' loss (nats/target)')
        ticks(ax, 'x', [5, 10, 20, 40] if x == 'parameters' else [10, 30, 100, 400])
axes[0].legend()
save(fig, 'endpoints.png')

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
compute = np.array([2, 6, 18])
for ax, key, scale, label in zip(axes, ['parameters', 'tokens', 'sql_loss'], [1e6, 1e6, 1],
                                ['Parameters (millions)', 'Input tokens (millions)', 'SQL loss (nats/target)']):
    series = [(winners, colors[0], 'Original recipe')]
    if key == 'sql_loss':
        series.append((tuned, colors[1], 'After LR tuning'))
    for records, color, title in series:
        y = values(records, key) / scale
        exponent, intercept = np.polyfit(np.log(compute), np.log(y), 1)
        x = np.geomspace(2, 18)
        ax.plot(x, np.exp(intercept)*x**exponent, color=color, linestyle='--')
        ax.scatter(compute, y, color=color, label=title, zorder=3)
    ax.set(xscale='log', yscale='log', xlabel='Training compute (10¹⁵ FLOPs)', ylabel=label)
    ticks(ax, 'x', compute)
    ticks(ax, 'y', {'parameters':[5, 9, 15], 'tokens':[50, 80, 140], 'sql_loss':[.6,.7,.8,.9]}[key])
axes[-1].legend()
save(fig, 'scaling_fits.png')

fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout='constrained')
for shape, color, control, best in zip(shapes, colors, winners, tuned):
    lr = [control] + [r for r in rows if r['stage'] == 'lr' and r['shape'] == shape]
    batches = [r for r in rows if r['stage'] == 'batch' and r['shape'] == shape]
    for ax, records, key, unit in [(axes[0], lr, 'muon_peak', 1),
                                   (axes[1], batches + [best] if batches else [], 'batch', 1024)]:
        if records:
            ax.scatter(values(records, key)/unit, values(records,'sql_loss')-float(best['sql_loss']),
                       color=color, label=shape.replace('x','×'))
for ax in axes:
    ax.set_xscale('log')
    ax.set_ylabel('SQL loss above shape’s best (nats/target)')
    ax.axhspan(0,.002,color='#aaa',alpha=.22)
    ax.legend()
axes[0].set_xlabel('Peak Muon learning rate')
ticks(axes[0], 'x', [.005,.01,.02,.04])
axes[1].set_xlabel('Batch (1,024 input tokens)')
ticks(axes[1], 'x', [16,32,64])
save(fig, 'lr_and_batch.png')

# Fit only the winner and its adjacent sizes. Drawing within their span shows
# exactly which observations support each interpolated minimum.
fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout='constrained')
for ax, k, color in zip(axes, budgets, colors):
    group = sorted((r for r in allocated if r['budget'] == k), key=lambda r: int(r['parameters']))
    n, loss = values(group, 'parameters') / 1e6, values(group, 'sql_loss')
    i = loss.argmin()
    neighbors = slice(i-1, i+2)
    x = np.log(n[neighbors])
    a, b, intercept = np.polyfit(x, loss[neighbors], 2)
    grid = np.linspace(x[0], x[-1], 100)
    vertex = -b / (2*a)
    ax.plot(np.exp(grid), np.polyval([a,b,intercept], grid), '--', color=color)
    ax.scatter(n, loss, color=color, label='Measured', zorder=3)
    ax.scatter(np.exp(vertex), np.polyval([a,b,intercept], vertex), marker='D',
               facecolors='white', edgecolors=color, label='Fitted minimum', zorder=4)
    ax.set(xscale='log', xlabel='Parameters (millions)', ylabel='SQL loss (nats/target)',
           title=f'{k.upper()} · vertex at {np.exp(vertex):.2f}M')
    ticks(ax, 'x', [5,10,20,40])
axes[0].legend()
save(fig, 'quadratic_minima.png')
