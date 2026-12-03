"""Summarize complete fixed-budget calibration histories, without predicted results."""
import argparse
import csv
import json
import math
from pathlib import Path

from training.config import TrainConfig, result_config_matches
from .plan import TOKEN_BUDGET, calibration_config, decay_only_retention, experiment_plan


def summarize_run(result: dict) -> dict:
    """Return measured losses, weighted exposure, and aggregate training throughput.

    ``result`` is the shared trainer's result.json. Reject partial histories;
    timing is reconstructed from token increments/rates and excludes validation,
    probe measurement, checkpoint IO, and tracking. It is not provider billing.
    """
    cfg = TrainConfig(**result['config'])
    if cfg != calibration_config(cfg.peak_lr):
        raise ValueError('Calibration controls differ from the plan')
    history = result['history']
    if (not result.get('completed') or len(history) != 1000
            or [r['optimizer_update'] for r in history] != list(range(1, 1001))
            or history[-1]['tokens_seen'] != TOKEN_BUDGET):
        raise ValueError('A complete 1000-update fixed-budget history is required')
    previous, sql_tokens, seconds = 0, 0., 0.
    for row in history:
        tokens = row['tokens_seen'] - previous
        share, rate = row['data/observed_sql_token_fraction'], row['perf/effective_non_pad_tokens_per_sec']
        if (tokens != 32768 or not math.isfinite(share) or not 0 <= share <= 1
                or not math.isfinite(rate) or rate <= 0):
            raise ValueError('Invalid exposure or throughput history')
        previous = row['tokens_seen']
        sql_tokens += tokens * share
        seconds += tokens / rate
    final, hold = history[-1], history[799]
    losses = {f'{phase}_{prefix}{corpus}_loss': row[f'val/{prefix}{corpus}_loss']
              for phase, row in (('hold', hold), ('final', final))
              for prefix in ('', 'ema_') for corpus in ('sql', 'english')}
    if any(not math.isfinite(value) for value in losses.values()):
        raise ValueError('Validation losses must be finite')
    return dict(name=result['run'], peak_lr=cfg.peak_lr, weight_decay=cfg.weight_decay,
                **losses, sql_tokens=round(sql_tokens), english_tokens=round(previous - sql_tokens),
                realized_sql_token_fraction=sql_tokens / previous,
                training_seconds=seconds, training_tokens_per_second=previous / seconds,
                peak_reserved_gib=max(r['perf/peak_reserved_gib'] for r in history),
                clipped_fraction=sum(r['train/grad_norm'] > cfg.grad_clip for r in history) / len(history),
                muon_decay_only_retention=decay_only_retention(cfg),
                checkpoint=result['checkpoint'], wandb_url=result['wandb_url'])


def compare_runs(results: list[dict]) -> dict:
    """Validate exactly the three planned configs and rank final raw SQL loss.

    This compares LR at fixed decay; it does not isolate LR from the decay
    strength it induces. Single-seed differences remain provisional.
    """
    planned = {case['name']: case['train'] for case in experiment_plan()}
    if len(results) != 3 or {r['run'] for r in results} != set(planned):
        raise ValueError('Expected the three distinct calibration cases')
    for result in results:
        if not result_config_matches(result['config'], planned[result['run']]):
            raise ValueError('Run config differs from its labeled case')
        if result['dataset_identity'] != results[0]['dataset_identity']:
            raise ValueError('Dataset identity differs across cases')
    rows = sorted((summarize_run(r) for r in results), key=lambda r: r['final_sql_loss'])
    center = next(row for row in rows if row['peak_lr'] == .01)
    for row in rows:
        row['sql_delta_vs_center'] = row['final_sql_loss'] - center['final_sql_loss']
        row['english_delta_vs_center'] = row['final_english_loss'] - center['final_english_loss']
    return dict(selection='lowest final raw SQL validation loss', seeds=[1],
                winner=rows[0], rows=rows, uncertainty='One seed; no variance estimate')


def write_report(directory: Path, results: list[dict], decision: dict) -> None:
    """Persist validation observations and an analytical report beside the run code/artifacts.

    Only completed results enter this report. Predictions remain labeled as
    predictions, and a one-seed comparison never reports an invented deviation.
    """
    directory.mkdir(parents=True, exist_ok=True)
    fields = ['run', 'update', 'tokens_seen', 'val/sql_loss', 'val/english_loss',
              'val/ema_sql_loss', 'val/ema_english_loss']
    with (directory / 'validation_results.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for result in results:
            for row in result['history']:
                if 'val/sql_loss' in row:
                    writer.writerow(dict(run=result['run'], update=row['optimizer_update'],
                                         **{key: row[key] for key in fields[2:]}))
    lines = [
        '# 6x512 initialization and LR calibration at SQL40', '',
        '## Question', '',
        'Which of Muon peak LRs 0.005, 0.01, and 0.02 gives the lowest final raw SQL loss with the depth-scaled initialization?', '',
        '## Prediction', '',
        'Before training: 0.01 should remain competitive; 0.005 may learn more slowly; 0.02 may benefit from the new initialization or be less stable. These were qualitative predictions.', '',
        '## Controlled settings', '',
        'Fresh identical seed-1 weights, 6 layers x width 512, SQL document probability 0.4, context 4096, masked packing, 32,768 tokens/update, 1,000 updates, QK on, fixed decay 0.1, companion AdamW peak 0.0006. WSD: 100/700/200; validation seed 12345, 128 documents/corpus. Dataset identity and initialization hashes are saved with the run artifacts.', '',
        '## Measured results', '',
        '| Muon peak | Raw SQL | Raw English | EMA SQL | EMA English | Training tokens/sec | Source |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in sorted(decision['rows'], key=lambda r: r['peak_lr']):
        lines.append(f"| {row['peak_lr']:g} | {row['final_sql_loss']:.6f} | {row['final_english_loss']:.6f} | {row['final_ema_sql_loss']:.6f} | {row['final_ema_english_loss']:.6f} | {row['training_tokens_per_second']:.0f} | [W&B]({row['wandb_url']}) |")
    winner = decision['winner']
    lines += ['', '## Explanation', '',
              f"The lowest measured final raw SQL loss was {winner['final_sql_loss']:.6f} at Muon peak LR {winner['peak_lr']:g}. Retain its checkpoint as the provisional reference: `{winner['checkpoint']}`.", '',
              'This ranks the fixed-decay training recipes. Compare the saved gradient, residual RMS, and update-to-weight curves before assigning a mechanism. Configured decay is fixed, but its cumulative shrinkage differs with LR.', '',
              '## Limitations', '',
              'One seed per LR; no seed standard deviation or significance claim is available. Token loss is not SQL execution accuracy. Training tokens/sec excludes evaluation, probe measurement, checkpoint IO, and tracking. Actual billed cost is unmeasured. This compares LRs under the new initialization; it is not an isolated test of initialization versus the historical model.', '',
              '## Next experiment', '',
              'Reuse the calibration winner as the new-initialization 6x512 reference for the separate depth/width comparison. Check matched additional seeds if the LR losses are close. No other shapes or target-size runs were automatically launched.', '']
    (directory / 'takeaways.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs=3, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_runs([json.loads(path.read_text()) for path in args.results]), indent=2))
