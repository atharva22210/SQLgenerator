"""Summarize measured trainer results without inventing unfinished outcomes."""
import argparse
import json
import math
from pathlib import Path

from training.config import result_config_matches
from .plan import TOKEN_BUDGET, experiment_plan


def summarize_run(result: dict) -> dict:
    """Read one trainer result and return losses plus realized input-token mix.

    ``result`` is the JSON object written by ``run_training``. Each history
    row's mixture is weighted by its increment in ``tokens_seen``; averaging
    percentages equally would be wrong if updates consumed different amounts.
    Partial smoke results are rejected as evidence for final model selection.
    """
    history = result['history']
    if not result['completed'] or not history or history[-1]['tokens_seen'] != TOKEN_BUDGET:
        raise ValueError('Analysis requires a completed fixed-token run')
    if [row['optimizer_update'] for row in history] != list(range(1, 1001)):
        raise ValueError('Analysis requires every update exactly once')
    previous = 0
    sql_tokens = 0.0
    for row in history:
        increment = row['tokens_seen'] - previous
        fraction = row['data/observed_sql_token_fraction']
        if increment <= 0 or not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError('Invalid token history')
        sql_tokens += increment * fraction
        previous = row['tokens_seen']
    final = history[-1]
    hold = next(row for row in history if row['optimizer_update'] == 800)
    losses = {f'{phase}_{corpus}_loss': row[f'val/{corpus}_loss']
              for phase, row in (('hold', hold), ('final', final))
              for corpus in ('sql', 'english')}
    if any(not math.isfinite(value) for value in losses.values()):
        raise ValueError('Nonfinite validation loss')
    return dict(run=result['run'], **losses, sql_tokens=round(sql_tokens),
                english_tokens=round(previous - sql_tokens),
                final_ema_sql_loss=final['val/ema_sql_loss'],
                final_ema_english_loss=final['val/ema_english_loss'],
                realized_sql_token_fraction=sql_tokens / previous,
                checkpoint=result['checkpoint'], wandb_url=result['wandb_url'])


def compare_runs(results: list[dict]) -> list[dict]:
    """Validate the three controlled cases and add raw-loss deltas versus 50%.

    Negative deltas mean lower loss. Reject mismatched datasets, partial runs,
    duplicate cases, or changed controls rather than ranking incomparable runs.
    """
    planned = {case['name']: case['train'] for case in experiment_plan()}
    if len(results) != 3 or {r['run'] for r in results} != set(planned):
        raise ValueError('Comparison requires exactly the three planned cases')
    for result in results:
        if not result_config_matches(result['config'], planned[result['run']]):
            raise ValueError('Run settings differ from the experiment plan')
        if result['dataset_identity'] != results[0]['dataset_identity']:
            raise ValueError('Cannot compare different dataset identities')
    rows = [summarize_run(result) for result in results]
    reference = next(row for row in rows if row['run'] == 'sql-doc-50')
    for row in rows:
        for corpus in ('sql', 'english'):
            key = f'final_{corpus}_loss'
            row[f'{corpus}_loss_delta_vs_50'] = row[key] - reference[key]
    return sorted(rows, key=lambda row: row['final_sql_loss'])


def main() -> None:
    """Print measured summaries from local result.json files, lowest SQL loss first."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='+', type=Path)
    args = parser.parse_args()
    results = [json.loads(path.read_text()) for path in args.results]
    print(json.dumps(compare_runs(results), indent=2))


if __name__ == '__main__':
    main()
