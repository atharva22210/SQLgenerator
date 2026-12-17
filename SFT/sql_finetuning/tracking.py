"""Publish saved SFT metrics and verify their W&B chart data on the token axis."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import tempfile
import time

import wandb

from training.tracking import define_metrics

TOKENS = 'non_padding_tokens'
PROJECT = 'sqlgen-sql-finetuning'
BASE_URL = 'https://api.forge.coreweave.com'
ENTITY = 'dkbsingh7-iit-delhi'


def evaluation_metrics(rows):
    """Aggregate evaluator rows by task and requested budget.

    All scored completions count toward adherence. Only fixture-judged SQL
    contributes to accuracy, including judged queries that failed to execute.
    """
    groups = defaultdict(list)
    for row in rows:
        prefix = f"val/{row['kind']}/{row['budget']}"
        groups[prefix + '/length_adherence'].append(row['length_adherent'])
        if row['kind'] == 'sql' and 'correct' in row:
            groups[prefix + '/mysql_accuracy'].append(row['correct'])
    for values in groups.values():
        if any(type(value) is not bool for value in values):
            raise ValueError('Expected boolean evaluator verdicts')
    return {key: sum(values) / len(values) for key, values in groups.items()}


def series_from_history(history):
    """Convert ordered per-update dictionaries to sparse (token, value) curves."""
    curves = defaultdict(list)
    previous = 0
    for row in history:
        tokens = row[TOKENS]
        if type(tokens) is not int or tokens <= previous:
            raise ValueError('Expected increasing cumulative non-padding tokens')
        previous = tokens
        for key, value in row.items():
            if key.startswith(('train/', 'val/', 'mixture/')):
                if not math.isfinite(value):
                    raise ValueError(f'Nonfinite metric {key}')
                curves[key].append([tokens, value])
    if not all(key in curves for key in ('train/loss', 'train/lr', 'val/loss')):
        raise ValueError('Expected training loss, learning rate and held-out loss')
    return curves


def verify(run, curves, *, step_metric=TOKENS):
    """Read server history and the actual table JSON referenced by each chart.

    step_metric names the x-axis column: default integer input tokens, or a
    fractional model coefficient for weight comparisons. Integer axes remain
    exact; fractional axes allow only floating-point serialization tolerance.
    """
    history = list(run.scan_history(use_cache=False))
    files = list(run.files())
    with tempfile.TemporaryDirectory() as directory:
        for key, expected in curves.items():
            actual = [[row[step_metric], row[key]] for row in history if row.get(key) is not None]
            table_key = 'charts/' + key.replace('/', '_') + '_table'
            prefix = 'media/table/' + table_key + '_'
            matches = [file for file in files if file.name.startswith(prefix)
                       and file.name.endswith('.table.json')]
            if len(matches) != 1:
                raise RuntimeError(f'Expected one uploaded chart table for {key}')
            file = matches[0].download(root=directory, replace=True)
            with file:
                table = json.load(file)
            if table['columns'] != [step_metric, key]:
                raise RuntimeError(f'Unexpected chart axes for {key}')
            for points in (actual, table['data']):
                if len(points) != len(expected) or any(
                    (x != t if isinstance(t,int) else not math.isclose(x,t,rel_tol=1e-6,abs_tol=1e-10))
                    or not math.isclose(y, v, rel_tol=1e-6, abs_tol=1e-10)
                    for (x, y), (t, v) in zip(points, expected)
                ):
                    raise RuntimeError(f'Uploaded points differ for {key}: {points[:3]} vs {expected[:3]}')


def publish(history, name, *, group=None, config=None):
    """Publish one run from saved training/evaluation history and verify its URL."""
    curves = series_from_history(history)
    with wandb.init(project=PROJECT, entity=ENTITY, name=name, group=group, config=config,
                    settings=wandb.Settings(base_url=BASE_URL)) as run:
        define_metrics(run, TOKENS)
        for row in history:
            run.log(row)
        for key, points in curves.items():
            table = wandb.Table(columns=[TOKENS, key], data=points)
            run.log({'charts/' + key.replace('/', '_'):
                     wandb.plot.line(table, TOKENS, key, title=key)})
        path, url = run.path, run.url
    for delay in (0, 2, 5, 10, 20, 40, 60):
        time.sleep(delay)
        try:
            remote = wandb.Api(overrides={'base_url': BASE_URL}).run(path)
            if group and remote.group != group:
                raise RuntimeError(f'Expected W&B group {group}')
            verify(remote, curves)
            return url
        except (RuntimeError, wandb.errors.Error):
            if delay == 60:
                raise


def main():
    """Read update JSONL and optional evaluator scores at exact token milestones."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('history', type=Path)
    parser.add_argument('--name', required=True)
    parser.add_argument('--group', required=True, choices=(
        'hyperparameter-search', 'data-mixture-and-size', 'catastrophic-forgetting'))
    parser.add_argument('--scores', nargs=2, action='append', default=[],
                        metavar=('TOKENS', 'SCORES_JSON'))
    args = parser.parse_args()
    history = [json.loads(line) for line in args.history.read_text().splitlines() if line.strip()]
    by_tokens = {row[TOKENS]: row for row in history}
    for tokens, filename in args.scores:
        metrics = evaluation_metrics(json.loads(Path(filename).read_text())['rows'])
        row = by_tokens[int(tokens)]
        if row.keys() & metrics.keys():
            raise ValueError('Duplicate evaluation metrics at this milestone')
        row.update(metrics)
    print(publish(history, args.name, group=args.group))


if __name__ == '__main__':
    main()
