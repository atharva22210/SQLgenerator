"""Run a full-pool AdamW LR candidate through the first equal-token screen."""
import hashlib
import math
import os
from pathlib import Path
import random
import time

import modal

from SFT.sql_finetuning.initial_sft.training_smoke import INIT, ROOT, volume
from training.config import image, wandb_secret

app = modal.App('sqlgen-sft-lr-search')
TOTAL = 32_768_000
SCREEN = TOTAL // 4
BATCH = 16_384


def rate(tokens, peak):
    """Use cumulative non-padding tokens for 3% linear warmup and cosine decay."""
    warm = TOTAL * .03
    if tokens <= warm:
        return peak * tokens / warm
    progress = min(1., (tokens - warm) / (TOTAL - warm))
    return peak * (1 + math.cos(math.pi * progress)) / 2


def pools():
    """Index training rows by question; each trace has a matching direct answer."""
    from training.sft_dataset import iter_examples

    buckets = {}
    for kind in ('sql', 'abstention'):
        budgets = ['zero', 'low', 'medium'] + (['high'] if kind == 'sql' else [])
        for budget in budgets:
            rows = iter_examples(ROOT, f'{kind}/train/{budget}')
            buckets[kind, budget] = {row['source_id']: row for row in rows}
    traces = {}
    for budget in ('low', 'medium', 'high'):
        traces.update(buckets['sql', budget])
    questions = sorted(traces)
    anchors = sorted(set(questions).intersection(buckets['abstention', 'zero']))
    if len(questions) != 39749 or len(anchors) != 2999:
        raise ValueError('Unexpected eligible question pool')
    return buckets, traces, questions, anchors


def validation_loss(model, rows):
    """Mean assistant-token loss across a fixed SQL validation slice in eval mode."""
    import torch
    from training.sft_dataset import collate_examples

    model.eval()
    total = 0.
    targets = 0
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for start in range(0, len(rows), 4):
                batch = collate_examples(rows[start:start + 4], 1)
                count = batch['valid_target_count']
                _, loss = model(batch['input_ids'].cuda(), batch['labels'].cuda(),
                                loss_chunk_size=64, valid_target_count=count)
                total += loss.item() * count
                targets += count
    finally:
        model.train()
    return total / targets


@app.function(image=image, gpu='A10', max_containers=1, memory=16384, timeout=14400,
              volumes={'/vol': volume}, secrets=[wandb_secret])
def screen(peak: float, attempt: str, target: int, optimizer_name: str = "adamw", batch_tokens: int = BATCH, weight_decay: float = .01):
    """Train from raw weights, preserving exact sample order on checkpoint resume.

    attempt identifies a single writer's checkpoint directory; target is the
    screen or full-run budget. Checkpoints keep optimizer, RNG and shuffled
    question order so the winning candidate can continue its original schedule.
    """
    import torch
    import wandb
    from model.transformer_35m import Transformer, TransformerConfig
    from training.sft_dataset import collate_examples
    from training.tracking import define_metrics
    from SFT.sql_finetuning.tracking import BASE_URL, ENTITY, PROJECT, TOKENS

    from itertools import islice
    from training.sft_dataset import iter_examples

    # Reuse the already exposed smoke validation slice, keeping other held-out
    # groups available for the frozen generation panel. This is low-SQL loss.
    validation = list(islice(iter_examples(ROOT, 'sql/val/low'), 8))
    buckets, traces, questions, anchors = pools()
    torch.manual_seed(42)
    rng = random.Random(42)
    directory = Path('/vol/sft/runs') / attempt
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'latest.pt'
    state = torch.load(path if path.exists() else INIT, map_location='cpu',
                       weights_only=True, mmap=True)
    model = Transformer(TransformerConfig(**state['model_config']))
    model.load_state_dict(state['model'])
    model.cuda().train()
    companion_peak = 3e-4 * math.sqrt(batch_tokens / BATCH) if optimizer_name == 'muon' else None
    if optimizer_name == 'muon':
        from types import SimpleNamespace
        from training.optimizers import build_optimizer
        optimizer = build_optimizer(model, SimpleNamespace(
            optimizer='muon', peak_lr=peak, companion_peak_lr=companion_peak, weight_decay=.01))
        # Only the hidden-matrix decay varies; the companion keeps its baseline groups.
        for group in optimizer.muon.param_groups:
            group['weight_decay'] = weight_decay
    elif optimizer_name == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=weight_decay, fused=True)
    else:
        raise ValueError('Unknown optimizer')
    processed = update = cursor = 0
    run_id = None
    if 'search_peak' in state:
        if (state['search_peak'] != peak or state.get('optimizer_name', 'adamw') != optimizer_name
                or state.get('batch_tokens', BATCH) != batch_tokens
                or state.get('weight_decay', .01) != weight_decay
                or state.get('companion_peak') != companion_peak):
            raise ValueError('Resume requires the original peak LR')
        optimizer.load_state_dict(state['optimizer'])
        rng.setstate(state['rng'])
        questions, cursor = state['questions'], state['cursor']
        processed, update, run_id = state['tokens'], state['update'], state['run_id']
    else:
        rng.shuffle(questions)
    del state
    with wandb.init(project=PROJECT, entity=ENTITY, group='hyperparameter-search',
                    name=attempt, id=run_id, resume='must' if run_id else None,
                    settings=wandb.Settings(base_url=BASE_URL),
                    config=dict(weight_decay=weight_decay, peak_lr=peak, optimizer=optimizer_name, companion_peak=companion_peak, seed=42, gpu='A10',
                                batch_tokens=batch_tokens, schedule_tokens=TOTAL, sql_probability=.95,
                                manifest_sha256=hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest())) as run:
        define_metrics(run, TOKENS)
        print(f'Training {run.url}', flush=True)
        while processed < target:
            update_start = time.perf_counter()
            rows = []
            tokens = 0
            while tokens < min(batch_tokens, target - processed):
                if rng.random() < .05:
                    anchor = rng.choice(anchors)
                    row = buckets['abstention', rng.choice(('zero', 'low', 'medium'))][anchor]
                else:
                    if cursor == len(questions):
                        rng.shuffle(questions)
                        cursor = 0
                    question = questions[cursor]
                    cursor += 1
                    row = buckets['sql', 'zero'][question] if rng.random() < .25 else traces[question]
                rows.append(row)
                tokens += row['sequence_length']
            supervised = sum(row['supervised_tokens'] for row in rows)
            lr = rate(processed + tokens, peak)
            for group in optimizer.param_groups:
                group['lr'] = lr * group.get('lr_scale', 1.0)
            optimizer.zero_grad(set_to_none=True)
            mean = torch.zeros((), device='cuda')
            for start in range(0, len(rows), 4):
                batch = collate_examples(rows[start:start + 4], 1)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    _, loss = model(batch['input_ids'].cuda(), batch['labels'].cuda(),
                                    loss_chunk_size=64, valid_target_count=batch['valid_target_count'])
                weighted = loss * (batch['valid_target_count'] / supervised)
                weighted.backward()
                mean += weighted.detach()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            processed += tokens
            update += 1
            metrics = {TOKENS: processed, 'optimizer_update': update, 'train/loss': mean.item(),
                       'train/lr': lr, 'train/grad_norm': norm.item(), 'data/supervised_tokens': supervised}
            metrics['perf/input_tokens_per_second'] = tokens / (time.perf_counter() - update_start)
            if companion_peak is not None:
                metrics['train/companion_lr'] = optimizer.adamw.param_groups[0]['lr']
            checkpoint_due = update == 1 or update % 50 == 0 or processed >= target
            if checkpoint_due:
                metrics['val/loss'] = validation_loss(model, validation)
            run.log(metrics)
            if checkpoint_due:
                from dataclasses import asdict
                temporary = directory / 'writing.pt'
                torch.save(dict(model=model.state_dict(), model_config=asdict(model.config),
                                optimizer=optimizer.state_dict(), tokens=processed, update=update,
                                search_peak=peak, weight_decay=weight_decay, batch_tokens=batch_tokens, optimizer_name=optimizer_name, companion_peak=companion_peak,
                                questions=questions, cursor=cursor, rng=rng.getstate(),
                                run_id=run.id), temporary)
                os.replace(temporary, path)
                volume.commit()
                print(f'Checkpoint {update=} {processed=} loss={mean.item():.4f}', flush=True)
        return run.url


@app.local_entrypoint()
def main(peak: float = 2e-5, attempt: str = '', full: bool = False):
    """Launch an independent candidate or resume a named completed attempt."""
    from uuid import uuid4
    if not attempt:
        attempt = f'adamw-{peak:g}-{uuid4().hex[:8]}'
    if Path(attempt).name != attempt or attempt in ('.', '..') or peak <= 0:
        raise ValueError('Expected a run directory name and positive learning rate')
    print(screen.remote(peak, attempt, TOTAL if full else SCREEN))


@app.function(image=image, gpu='A10', max_containers=1, memory=16384, timeout=14400,
              volumes={'/vol': volume}, secrets=[wandb_secret])
def adamw_remaining(series: str, first_attempt: str):
    """Run H2 through H4 sequentially inside one detached A10 worker."""
    from itertools import islice
    import torch
    import wandb
    from model.transformer_35m import Transformer, TransformerConfig
    from SFT.sql_finetuning.tracking import BASE_URL, ENTITY, PROJECT, TOKENS
    from training.sft_dataset import iter_examples

    first = torch.load(Path('/vol/sft/runs') / first_attempt / 'latest.pt',
                       map_location='cpu', weights_only=True, mmap=True)
    if first['tokens'] < SCREEN:
        raise ValueError('First candidate must finish before proceeding')
    model = Transformer(TransformerConfig(**first['model_config']))
    model.load_state_dict(first['model'])
    model.cuda()
    rows = list(islice(iter_examples(ROOT, 'sql/val/low'), 8))
    loss = validation_loss(model, rows)
    with wandb.init(project=PROJECT, entity=ENTITY, id=first['run_id'], resume='must',
                    settings=wandb.Settings(base_url=BASE_URL)) as run:
        run.log({TOKENS: first['tokens'], 'optimizer_update': first['update'], 'val/loss': loss})
    print(f'H1 final validation loss {loss:.6f}', flush=True)
    del first, model
    torch.cuda.empty_cache()
    for label, peak in [('h2', 5e-5), ('h3', 1e-4), ('h4', 3e-4)]:
        print(screen.local(peak, f'{series}-{label}', SCREEN), flush=True)


@app.function(image=image, gpu='A10', max_containers=1, memory=16384, timeout=14400,
              volumes={'/vol': volume}, secrets=[wandb_secret])
def muon_sweep(series: str):
    """Screen three Muon peaks in order on one GPU, sharing the companion peak."""
    for label, peak in [('h5', 3e-4), ('h6', 1e-3), ('h7', 3e-3)]:
        print(screen.local(peak, f'{series}-{label}', SCREEN, 'muon'), flush=True)


@app.function(image=image, gpu='A10', max_containers=1, memory=16384, timeout=14400,
              volumes={'/vol': volume}, secrets=[wandb_secret])
def batch_sweep(series: str):
    """Compare batch/LR recipes at the same screening budget as H4 and H7.

    Scale both Muon and companion AdamW rates by the same square-root factor
    so their ratio stays fixed. Each candidate starts at the raw checkpoint.
    """
    for optimizer, baseline_peak in [('adamw', 3e-4), ('muon', 3e-3)]:
        for batch_tokens in (8192, 32768):
            peak = baseline_peak * math.sqrt(batch_tokens / BATCH)
            name = f'{series}-{optimizer}-{batch_tokens}'
            print(screen.local(peak, name, SCREEN, optimizer, batch_tokens), flush=True)


@app.function(image=image, gpu='A10', max_containers=1, memory=16384, timeout=14400,
              volumes={'/vol': volume}, secrets=[wandb_secret])
def decay_sweep(series: str):
    """Compare against the saved 32K trials, changing only primary optimizer decay."""
    for optimizer, baseline_peak in [('adamw', 3e-4), ('muon', 3e-3)]:
        batch_tokens = 32768
        peak = baseline_peak * math.sqrt(batch_tokens / BATCH)
        name = f'{series}-{optimizer}-32768-wd0'
        print(screen.local(peak, name, SCREEN, optimizer, batch_tokens, 0.0), flush=True)
