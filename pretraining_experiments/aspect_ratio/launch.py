"""Submit only the three 6x512, SQL40 calibration runs, sequentially on one A10."""
import json
import math
from pathlib import Path
import time
import uuid

import modal

from training.config import TrainConfig, image, volume, wandb_secret
from training.trainer import run_training
from training.tracking import curve_payload, verify_uploaded_result
from .analysis import compare_runs, summarize_run, write_report
from .plan import MILESTONES, REFERENCE_DIRECTORY, experiment_plan, reference_config
from .probe import CalibrationProbe

app = modal.App('sqlgen-aspect-ratio-calibration')
PROJECT = 'sqlgen-aspect-ratio-calibration'
ROOT = Path('/vol/checkpoints/pretraining_experiments/aspect_ratio')


def verify_diagnostics(result: dict) -> None:
    """Verify uploaded non-sampled telemetry, with CPU-only indexing retries.

    The shared verifier checks loss/LR histories and their chart tables. Here
    compare the companion LR, realized mixture, residual RMS, and actual update
    ratios to their local numeric observations, including every sampled update.
    """
    import wandb
    expected = {(row['optimizer_update'], key): value for row in result['history']
                for key, value in row.items()
                if key.startswith('probe/') or key in
                ('train/companion_lr', 'data/observed_sql_token_fraction')}
    for delay in (0, 2, 4, 8, 16):
        if delay:
            time.sleep(delay)
        rows = wandb.Api(timeout=30).run(result['wandb_path']).scan_history(use_cache=False)
        received = {(int(row['optimizer_update']), key): value
                    for row in rows if row.get('optimizer_update') is not None
                    for key, value in row.items() if value is not None
                    and (int(row['optimizer_update']), key) in expected}
        if received.keys() == expected.keys() and all(
                math.isfinite(received[k]) and abs(received[k] - v) <= 1e-5 * max(1, abs(v))
                for k, v in expected.items()):
            return
    raise RuntimeError('Uploaded calibration diagnostics differ from the local history')


@app.function(image=image, gpu='A10', cpu=4, memory=16384, timeout=7200,
              max_containers=1, scaledown_window=2, volumes={'/vol': volume},
              secrets=[wandb_secret])
def train(entity: str, suite: str, case: dict, dataset: dict):
    """Run one full fresh trajectory, or resume its existing strict checkpoint."""
    directory = ROOT / suite / case['name']
    started = time.perf_counter()
    result = run_training(TrainConfig(**case['train']), entity, PROJECT, case['name'],
                          output_dir=directory, group=suite, expected_dataset=dataset,
                          milestone_updates=MILESTONES, x_axis='tokens_seen',
                          probe_factory=CalibrationProbe)
    # Includes the loop's setup/evaluation/IO; excludes container cold start and
    # the CPU coordinator's W&B verification. This is still not billed cost.
    result['worker_call_seconds'] = time.perf_counter() - started
    for update in MILESTONES:
        if not (directory / f'step-{update:06d}.pt').is_file():
            raise RuntimeError(f'Missing retained checkpoint at update {update}')
    result['initialization_audit'] = json.loads(
        (directory / 'calibration_probe/initialization.json').read_text())
    (directory / 'result.json').write_text(json.dumps(result, indent=2))
    volume.commit()
    return result


def publish_comparison(entity, suite, results, rows):
    """Overlay completed curves after each case, so the first result is reviewable."""
    import wandb
    with wandb.init(entity=entity, project=PROJECT, group=suite,
                    name=f'{suite}-comparison-{len(results)}', job_type='comparison') as run:
        run.log(curve_payload(wandb, [r['history'] for r in results],
                             [r['run'] for r in results], x_key='tokens_seen'))
        columns = ['name', 'peak_lr', 'weight_decay', 'muon_decay_only_retention',
                   'final_sql_loss', 'final_english_loss', 'training_tokens_per_second',
                   'peak_reserved_gib', 'worker_call_seconds', 'wandb_url']
        run.log({'comparison': wandb.Table(columns=columns,
                   data=[[row[key] for key in columns] for row in rows])})
        return run.url


@app.function(image=image, timeout=24000, volumes={'/vol': volume}, secrets=[wandb_secret])
def suite_run(entity: str, suite: str):
    """Pin historical SQL40 data, run three cases, and retain the selected reference.

    No trained historical weights are loaded. All three start from the same
    new initialization; its hash is checked across cases after each completes.
    A failure stops dependent runs rather than silently retrying GPU work.
    """
    volume.reload()
    reference = Path(REFERENCE_DIRECTORY)
    settings = json.loads((reference / 'settings.json').read_text())
    cfg = TrainConfig(**{k: v for k, v in settings.items() if k in TrainConfig.__dataclass_fields__})
    if cfg != reference_config():
        raise ValueError('Historical SQL40 reference controls differ from the planned baseline')
    dataset = settings['dataset_identity']
    cases = experiment_plan()
    directory = ROOT / suite
    directory.mkdir(parents=True, exist_ok=True)
    plan = dict(cases=cases, dataset_identity=dataset, reference_directory=REFERENCE_DIRECTORY,
                weight_decay_policy='fixed lambda 0.1; LR*lambda varies',
                scope='calibration only; no other shapes or target-size training')
    (directory / 'plan.json').write_text(json.dumps(plan, indent=2))
    volume.commit()
    results, rows = [], []
    for case in cases:
        result = train.remote(entity, suite, case, dataset)
        volume.reload()
        verified = verify_uploaded_result(result)
        verify_diagnostics(result)
        audit = result['initialization_audit']
        if audit['parameter_count'] != 34_479_360 or audit['model_config']['initialization'] != 'depth_scaled':
            raise ValueError('Unexpected model configuration or parameter count')
        if results and audit['sha256'] != results[0]['initialization_audit']['sha256']:
            raise ValueError('Initial weights differ across calibration cases')
        results.append(result)
        rows.append(dict(**summarize_run(result), **{k: v for k, v in verified.items()
                         if k != 'wandb_url'}, worker_call_seconds=result['worker_call_seconds']))
        (directory / 'comparison.json').write_text(json.dumps(rows, indent=2))
        # Persist successful measurements before optional chart publication.
        volume.commit()
        chart_url = publish_comparison(entity, suite, results, rows)
        (directory / 'comparison_url.json').write_text(json.dumps({'url': chart_url}))
        volume.commit()
    decision = compare_runs(results)
    decision['reference_directory'] = REFERENCE_DIRECTORY
    (directory / 'decision.json').write_text(json.dumps(decision, indent=2))
    write_report(directory, results, decision)
    volume.commit()
    return decision


@app.local_entrypoint()
def main(entity: str, launch: bool = False):
    """Launch exactly three full calibration runs; preview locally with plan.py."""
    if not launch or not entity.strip():
        raise ValueError('Pass --entity ENTITY --launch to submit calibration')
    suite = 'calibration-' + uuid.uuid4().hex[:12]
    call = suite_run.spawn(entity, suite)
    print(suite, call.object_id)
