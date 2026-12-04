"""Audit a corpus on CPU or train one equal-compute endpoint on an A10."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import uuid

import modal

from Scaling.pretraining_scaling.recipe import IMAGE, OUTPUT, reference_dataset
from training.config import DATA_DIR, _load_data_and_tokenizer, volume, wandb_secret
from training.dataset import dataset_identity
from training.tracking import verify_uploaded_result
from training.trainer import run_training
from .budgets import BATCH, COMPUTE, GRID, candidates, allocation, decay_config, sample_packing

app = modal.App('sqlgen-compute-allocation')


def audit():
    """Pin the corpus before drawing a deterministic sample, shared by all shapes."""
    volume.reload()
    identity = reference_dataset()
    sql_dir = Path(identity['sql_dir'])
    if dataset_identity(DATA_DIR, sql_dir) != identity:
        raise ValueError('Scaling study requires the reference SQL40 corpus')
    tokenizer, train, _ = _load_data_and_tokenizer(sql_dir, reload_volume=False)
    return sample_packing(train, tokenizer.pad_token_id)


@app.function(image=IMAGE, volumes={'/vol': volume})
def preview(reference_lr: float):
    sample = audit()
    rows = []
    for rung, shapes in GRID.items():
        for shape in candidates(rung):
            config, count, terms, updates = allocation(shape, reference_lr, sample)
            tokens = updates[rung] * BATCH
            rows.append(dict(rung=rung, shape=shape, optional=shape not in shapes,
                             parameters=count, peak=config.peak_lr, flops_per_token=terms,
                             tokens=tokens, estimated_flops=tokens * sum(terms.values())))
    return dict(sample=asdict(sample), grid=rows)


def seed_decay(source, destination, stable, endpoint, fork):
    """Copy stable state once; a retried cooldown resumes its own latest checkpoint."""
    import torch
    if destination.exists():
        return
    state = torch.load(source, map_location='cpu', weights_only=False)
    if state['config'] != asdict(stable) or state['update'] != fork:
        raise ValueError('Checkpoint does not match the planned stable prefix')
    # RNG, EMA, optimizer moments and elapsed tokens remain on the global clock.
    # A fresh W&B run owns only the suffix rows, so uploads can be verified.
    state.update(config=asdict(endpoint), wandb_id=uuid.uuid4().hex, history=[])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(destination)


@app.function(image=IMAGE, gpu='A10', cpu=4, memory=16384, timeout=86400,
              max_containers=1, volumes={'/vol': volume}, secrets=[wandb_secret])
def train(shape: str, rung: str, reference_lr: float, smoke: bool, entity: str):
    """Advance a reusable stable trajectory to the fork, then cool a separate copy."""
    if rung not in GRID or shape not in candidates(rung):
        raise ValueError('Choose a scheduled or listed edge shape for this compute column')
    sample = audit()
    config, count, terms, updates = allocation(shape, reference_lr, sample)
    if smoke:
        # Shorten both phases to exercise restore, decay, validation and upload.
        config = replace(config, val_batches=2, eval_every=100)
        updates = {k: 26 + i * 4 for i, k in enumerate(COMPUTE)}
    plans = {k: decay_config(config, u) for k, u in updates.items()}
    stable, _ = plans['c3']  # Longest schedule stays at peak through every fork.
    endpoint, fork = plans[rung]
    name = f'{shape}-lr-{reference_lr}' + ('-smoke' if smoke else '')
    root = OUTPUT / 'compute_allocation' / name
    prefix = root / 'stable'
    snapshot = prefix / f'step-{fork:06d}.pt'
    common = dict(wandb_entity=entity, wandb_project='sqlgen-pretraining-scaling',
                  expected_dataset=reference_dataset(), x_axis='tokens_seen', group=name)
    # If training committed its checkpoint before W&B verification was interrupted,
    # retry verification from the durable result before spending on the cooldown.
    verified = prefix / 'verified.json'
    verified_through = json.loads(verified.read_text())['updates'] if verified.exists() else 0
    if not snapshot.exists() or verified_through < fork:
        saved = prefix / 'result.json'
        result = json.loads(saved.read_text()) if snapshot.exists() and saved.exists() else None
        if result is None or result['updates'] < fork:
            result = run_training(stable, run_name=name + '-stable', output_dir=prefix,
                                  milestone_updates=tuple(f for _, f in plans.values()),
                                  stop_after_update=fork, **common)
        verification = verify_uploaded_result(result)
        verified.write_text(json.dumps(dict(updates=result['updates'], **verification)))
        volume.commit()
    target = root / rung
    seed_decay(snapshot, target / 'latest.pt', stable, endpoint, fork)
    volume.commit()
    result = run_training(endpoint, run_name=f'{name}-{rung}', output_dir=target, **common)
    final = result['history'][-1]
    tokens = endpoint.max_steps * BATCH
    if final['tokens_seen'] != tokens or count != result['parameter_count']:
        raise ValueError('Endpoint differs from planned architecture or token exposure')
    summary = dict(shape=shape, rung=rung, smoke=smoke, reference_lr=reference_lr,
                   parameters=count, tokens=tokens, sample=asdict(sample), fork=fork,
                   estimated_flops=tokens * sum(terms.values()), final=final,
                   checkpoint=result['checkpoint'], **verify_uploaded_result(result))
    (target / 'verified.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    volume.commit()
    return summary


@app.function(image=IMAGE, max_containers=1, volumes={'/vol': volume}, secrets=[wandb_secret])
def refresh_charts(reference_lr: float, entity: str):
    """Rebuild verified endpoint panels on CPU without allocating a training GPU."""
    from .charts import publish
    volume.reload()
    return publish(OUTPUT / 'compute_allocation', reference_lr, entity)


@app.function(image=IMAGE, timeout=21600)
def midpoint_trial():
    """Verify the separate smoke before launching the one approved C2 endpoint."""
    args = ('6x192', 'c2', 0.013587324409735148)
    entity = 'dkbsingh7-iit-delhi'
    train.remote(*args, True, entity)
    result = train.remote(*args, False, entity)
    refresh_charts.remote(args[2], entity)
    return result


@app.local_entrypoint()
def main(reference_lr: float, shape: str = '', rung: str = 'c1', smoke: bool = False,
         entity: str = 'dkbsingh7-iit-delhi', charts_only: bool = False):
    """Omit shape for CPU-only planning. Supplying a shape submits one endpoint."""
    if charts_only:
        print(json.dumps(refresh_charts.remote(reference_lr, entity), indent=2))
        return
    result = (train.remote(shape, rung, reference_lr, smoke, entity) if shape
              else preview.remote(reference_lr))
    print(json.dumps(result, indent=2))
    if shape and not smoke:
        print(json.dumps(refresh_charts.remote(reference_lr, entity), indent=2))
