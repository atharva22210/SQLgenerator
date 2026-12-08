"""Launch three sequential document-mixture runs with verified W&B tracking."""
import json
import math
from pathlib import Path
import uuid

import modal

from training.config import TrainConfig, image, volume, wandb_secret
from training.trainer import run_training
from training.tracking import curve_payload, verify_uploaded_result
from .analysis import compare_runs, summarize_run
from .plan import MILESTONES, WINNER_DIRECTORY, baseline_config, experiment_plan

app = modal.App('sqlgen-data-mixture')
PROJECT = 'sqlgen-data-mixture'
ROOT = Path('/vol/checkpoints/pretraining_experiments/data_mixture')


def verify_mixture_history(result: dict) -> None:
    """Check that actual uploaded SQL token fractions match every local update.

    The shared verifier checks losses, LR, and chart tables. This extra check
    prevents an apparently healthy chart from hiding missing mixture telemetry.
    """
    import wandb
    received = {int(row['optimizer_update']): row['data/observed_sql_token_fraction']
                for row in wandb.Api().run(result['wandb_path']).scan_history(use_cache=False)
                if row.get('optimizer_update') is not None
                and row.get('data/observed_sql_token_fraction') is not None}
    expected = {row['optimizer_update']: row['data/observed_sql_token_fraction']
                for row in result['history']}
    if received.keys() != expected.keys() or any(
            not math.isfinite(received[step]) or abs(received[step] - fraction) > 1e-6
            for step, fraction in expected.items()):
        raise RuntimeError('Uploaded mixture history is incomplete or differs from local data')


@app.function(image=image, gpu='A10', cpu=4, memory=16384, timeout=7200,
              max_containers=1, scaledown_window=2,
              volumes={'/vol': volume}, secrets=[wandb_secret])
def train(entity: str, suite: str, case: dict, dataset: dict):
    """Train one full case and retain the planned resumable checkpoints."""
    config = TrainConfig(**case['train'])
    directory = ROOT / suite / case['name']
    kwargs = dict(output_dir=directory, group=suite, expected_dataset=dataset,
                  milestone_updates=MILESTONES, x_axis='tokens_seen')
    result = run_training(config, entity, PROJECT, case['name'], **kwargs)
    for step in MILESTONES:
        if not (directory / f'step-{step:06d}.pt').is_file():
            raise RuntimeError(f'Missing retained checkpoint at update {step}')
    return result


@app.function(image=image, timeout=24000, volumes={'/vol': volume}, secrets=[wandb_secret])
def suite_run(entity: str, suite: str):
    """Pin the winner's dataset, verify each run, and persist measured comparisons.

    Start directly with full runs as requested. Verify uploaded metrics after
    each case. No trained winner weights initialize the new models.
    """
    import wandb
    volume.reload()
    settings = json.loads((Path(WINNER_DIRECTORY) / 'settings.json').read_text())
    saved = TrainConfig(**{k: v for k, v in settings.items()
                          if k in TrainConfig.__dataclass_fields__})
    if saved != baseline_config():
        raise ValueError('Saved winner settings differ from the documented controls; inspect before launch')
    dataset = settings['dataset_identity']
    cases = experiment_plan()
    directory = ROOT / suite
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'plan.json').write_text(json.dumps(dict(
        cases=cases, dataset_identity=dataset, winner_directory=WINNER_DIRECTORY), indent=2))
    volume.commit()
    results, rows = [], []
    for case in cases:
        result = train.remote(entity, suite, case, dataset)
        volume.reload()
        verified = verify_uploaded_result(result)
        verify_mixture_history(result)
        results.append(result)
        row = dict(name=case['name'], sql_document_probability=case['train']['sql_fraction'],
                   peak_reserved_gib=result['history'][-1]['perf/peak_reserved_gib'], **verified)
        row.update(summarize_run(result))
        rows.append(row)
        (directory / 'comparison.json').write_text(json.dumps(rows, indent=2))
        volume.commit()
    # SQL loss is the prespecified ranking. English loss remains visible;
    # a single seed cannot establish that a small difference is repeatable.
    summaries = {row['run']: row for row in compare_runs(results)}
    for row in rows:
        row.update(summaries[row['name']])
    (directory / 'comparison.json').write_text(json.dumps(rows, indent=2))
    winner = min(rows, key=lambda row: row['final_sql_loss'])
    decision = dict(selection='final raw SQL loss', provisional_winner=winner,
                    rows=rows, seeds=[1])
    (directory / 'decision.json').write_text(json.dumps(decision, indent=2))
    with wandb.init(entity=entity, project=PROJECT, group=suite,
                    name=f'{suite}-comparison', job_type='comparison') as run:
        run.log(curve_payload(wandb, [r['history'] for r in results],
                             [r['run'] for r in results], x_key='tokens_seen'))
        columns = ['name', 'sql_document_probability', 'realized_sql_token_fraction',
                   'hold_sql_loss', 'hold_english_loss', 'final_sql_loss',
                   'final_english_loss', 'sql_loss_delta_vs_50',
                   'english_loss_delta_vs_50', 'peak_reserved_gib', 'wandb_url']
        run.log({'comparison': wandb.Table(columns=columns,
                   data=[[row[key] for key in columns] for row in rows])})
    volume.commit()
    return rows


@app.local_entrypoint()
def main(entity: str, launch: bool = False):
    """Submit the full three-run comparison directly; no smoke prerequisite."""
    if not launch:
        raise ValueError('Pass --launch to submit the three full training runs')
    if not entity.strip():
        raise ValueError('Pass a nonempty W&B --entity')
    suite = 'sweep-' + uuid.uuid4().hex[:12]
    print(suite, suite_run.spawn(entity, suite).object_id)
