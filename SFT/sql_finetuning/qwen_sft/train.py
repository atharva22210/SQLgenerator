"""Train matched Qwen SQL mixtures on a fixed eight-million-token schedule."""
import hashlib
import math
import json
import os
from pathlib import Path
import random
import time

import modal

from training.config import image as training_image, wandb_secret

image = training_image.add_local_python_source("SFT.sql_finetuning.qwen_sft", "SFT.sequential_behavioral_forgetting", "SFT.catastrophic_forgetting_mitigation")

volume = modal.Volume.from_name("sqlgen-sft-data")
ROOT = Path("/vol/sft/sft-prep-20261206-v1/tokenized")
INIT = Path("/vol/pretrained/final-1fa2fb849cc2/raw_init.pt")

app = modal.App('sqlgen-qwen-zero-8m')
SQL = ROOT.parent / 'qwen_teacher/qwen-coder7b-full-c200-plus-zero-v2/tokenized'
TOTAL = 8_000_000
BATCH = 16_384


def rate(tokens, peak):
    """Use cumulative non-padding tokens for 3% linear warmup and cosine decay."""
    warm = TOTAL * .03
    if tokens <= warm:
        return peak * tokens / warm
    progress = min(1., (tokens - warm) / (TOTAL - warm))
    return peak * (1 + math.cos(math.pi * progress)) / 2


def pools():
    """Load Qwen traces and separately index the three abstention variants by anchor."""
    from training.sft_dataset import iter_examples
    volume.reload()

    buckets = {}
    for budget in ('zero', 'low', 'medium'):
        buckets['abstention', budget] = {row['source_id']: row for row in
            iter_examples(ROOT, f'abstention/train/{budget}')}
    traces = {}
    for budget in ('low', 'medium', 'high'):
        for row in iter_examples(SQL, f'sql/train/{budget}'):
            traces[row['example_id']] = row
    questions = sorted(traces)
    anchors = sorted(buckets['abstention', 'zero'])
    if len(questions) != 39659 or len(anchors) != 3000:
        raise ValueError('Unexpected Qwen or abstention pool size')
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


def chat_pool(directory):
    """Freeze 5,000 uniform chat/train row positions without loading the full pool."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from bisect import bisect_left
    from pretraining_experiments.sft_data_analysis.tokenize import validate_encoded
    from pretraining_experiments.sft_data_analysis.chat import digest
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    bucket = manifest['buckets']['chat/train']
    positions = sorted(random.Random(42).sample(range(bucket['rows']), 5000))
    rows = []
    offset = 0
    for name in bucket['files']:
        shard = ROOT / name
        if digest(shard) != manifest['files'][name]['sha256']:
            raise ValueError('Chat shard checksum mismatch')
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=256):
            end = offset + batch.num_rows
            picks = positions[bisect_left(positions, offset):bisect_left(positions, end)]
            if picks:
                rows.extend(batch.take(pa.array([i-offset for i in picks])).to_pylist())
            offset = end
    assert len(rows) == 5000 and offset == bucket['rows']
    for row in rows:
        validate_encoded(row, manifest['eos_token_id'])
    (directory/'chat-pool.json').write_text(json.dumps([r['example_id'] for r in rows]))
    return rows


@app.function(image=image, gpu='A10', max_containers=2, memory=16384, timeout=14400,
              volumes={'/vol': volume}, secrets=[wandb_secret], scaledown_window=2)
def screen(peak: float, attempt: str, target: int, optimizer_name: str = "adamw", batch_tokens: int = BATCH, weight_decay: float = .01, mixture: str = "B", curriculum_stage: str = "", initial_checkpoint: str = "", wandb_entity: str = "", wandb_mode: str = "online", mitigation: dict | None = None):
    """Train from raw weights, preserving exact sample order on checkpoint resume.

    attempt identifies a single writer's checkpoint directory; target is the
    screen or full-run budget. Checkpoints keep optimizer, RNG and shuffled
    question order so the winning candidate can continue its original schedule.
    """
    import torch
    from model.transformer_35m import Transformer, TransformerConfig
    from training.sft_dataset import collate_examples
    TOKENS = 'non_padding_tokens'

    from itertools import islice
    from training.sft_dataset import iter_examples
    if curriculum_stage not in ('', 'stage1_no_and_low_thinking', 'stage2_high_thinking'):
        raise ValueError('Unknown curriculum stage')
    if wandb_mode not in ('online', 'offline', 'disabled'):
        raise ValueError('Unknown tracking mode')
    if not 0 < target <= TOTAL:
        raise ValueError('Target must lie within the fixed eight-million-token schedule')
    if curriculum_stage:
        from SFT.sequential_behavioral_forgetting.protocol import stage_probabilities

    # Reuse the already exposed smoke validation slice, keeping other held-out
    # groups available for the frozen generation panel. This is low-SQL loss.
    validation = list(islice(iter_examples(SQL, 'sql/val/low'), 8))
    buckets, traces, questions, anchors = pools()
    all_traces = list(traces.values())
    if curriculum_stage:
        budget = 'low' if curriculum_stage.startswith('stage1') else 'high'
        traces = {key: row for key, row in traces.items() if row['budget'] == budget}
        questions = sorted(traces)
        if not questions:
            raise ValueError('Empty curriculum SQL pool')
    direct = {row['source_id']: row for row in iter_examples(SQL, 'sql/train/zero')}
    assert len(direct) == 39754
    direct_ids = sorted(direct)
    torch.manual_seed(42)
    rng = random.Random(42)
    directory = Path('/vol/sft/runs') / attempt
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'latest.pt'
    initializer = Path(initial_checkpoint) if initial_checkpoint else INIT
    state = torch.load(path if path.exists() else initializer, map_location='cpu',
                       weights_only=True, mmap=True)
    model = Transformer(TransformerConfig(**state['model_config']))
    is_adapter = mitigation is not None and mitigation['family']=='adapter'
    if is_adapter:
        from SFT.catastrophic_forgetting_mitigation import adapters
        # Saved `model` is a merged inference export. Resume factors onto the
        # ORIGINAL Stage 1 backbone, otherwise BA would be applied twice.
        base = torch.load(initializer, map_location='cpu', weights_only=True, mmap=True)
        model.load_state_dict(base['model'])
        del base
        adapters.attach(model, mitigation)
        if path.exists():
            adapters.restore_adapters(model, state['adapter_state'])
    else:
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
    elif optimizer_name == 'lora_adamw' and is_adapter:
        optimizer = adapters.optimizer(model, peak, mitigation['b_lr_ratio'])
    else:
        raise ValueError('Unknown optimizer')
    processed = update = cursor = 0
    sampler = None
    if mitigation is not None:
        from SFT.catastrophic_forgetting_mitigation.sampling import ReplaySampler
        sampler = ReplaySampler(mitigation, [r for r in all_traces if r['budget']=='high'],
                                [r for r in all_traces if r['budget']=='low'], direct, buckets,
                                mitigation.get('pretrain_path'))
    # A new stage inherits weights only. Only this directory's checkpoint may
    # restore momentum/RNG/token counters; otherwise stage 2 would skip training.
    if path.exists() and 'search_peak' in state:
        if state.get('curriculum_stage', '') != curriculum_stage:
            raise ValueError('Cannot resume a different curriculum stage')
        if state.get('mitigation') != mitigation:
            raise ValueError('Cannot resume with changed mitigation settings')
        if (state['search_peak'] != peak or state.get('optimizer_name', 'adamw') != optimizer_name
                or state.get('batch_tokens', BATCH) != batch_tokens
                or state.get('weight_decay', .01) != weight_decay
                or state.get('companion_peak') != companion_peak):
            raise ValueError('Resume requires the original peak LR')
        optimizer.load_state_dict(state['optimizer'])
        rng.setstate(state['rng'])
        questions, cursor = state['questions'], state['cursor']
        processed, update = state['tokens'], state['update']
        if sampler is not None:
            sampler.load_state_dict(state['sampler'])
    else:
        rng.shuffle(questions)
    del state
    probabilities = {'A': (1., 0., 0.), 'B': (.95, .05, 0.), 'C': (.8075, .0425, .15)}
    sql_probability, abstention_probability, chat_probability = probabilities[mixture]
    direct_probability = .25
    if curriculum_stage:
        sql_probability, abstention_probability, direct_probability = stage_probabilities(curriculum_stage)
        chat_probability = 0.
    chat = chat_pool(directory) if chat_probability else []
    history = directory / 'history.jsonl'
    if path.exists():
        saved = [line for line in history.read_text().splitlines() if json.loads(line)['optimizer_update'] <= update]
        history.write_text(''.join(line+'\n' for line in saved))
    config = dict(mixture=mixture, seed=42, budget=TOTAL, sql_probability=sql_probability, abstention_probability=abstention_probability,
                  chat_probability=chat_probability, direct_sql_probability=direct_probability, peak_lr=peak, companion_peak=companion_peak,
                  batch_tokens=batch_tokens, hidden_decay=weight_decay, init=str(initializer), curriculum_stage=curriculum_stage,
                  sql_manifest=hashlib.sha256((SQL/'manifest.json').read_bytes()).hexdigest(),
                  other_manifest=hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest())
    if mitigation is not None:
        config['mitigation'] = mitigation
        config['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        config['total_parameters_including_adapters'] = sum(p.numel() for p in model.parameters())
    config_path = directory/'config.json'
    if curriculum_stage and path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Resume configuration or dataset identity differs')
    config_path.write_text(json.dumps(config))
    tracker = None
    if wandb_entity and wandb_mode != 'disabled':
        import wandb
        tracker = wandb.init(entity=wandb_entity, project='sqlgen-sequential-behavioral-forgetting',
                             name=attempt, id=hashlib.sha256(attempt.encode()).hexdigest()[:24],
                             resume='allow' if wandb_mode == 'online' else None,
                             mode=wandb_mode, dir=str(directory), config=config)
        tracker.define_metric('non_padding_tokens')
        tracker.define_metric('*', step_metric='non_padding_tokens')
        (directory/'wandb.json').write_text(json.dumps(dict(mode=wandb_mode,
            url=tracker.url if wandb_mode=='online' else None, path=tracker.path, directory=tracker.dir)))
        volume.commit()
        print(f'Tracking: {wandb_mode}, files={tracker.dir}', flush=True)
    with history.open('a' if path.exists() else 'w') as log:
        while processed < target:
            update_start = time.perf_counter()
            rows = []
            tokens = 0
            next_stop = min([s for s in (2_000_000,4_000_000,8_000_000) if s>processed],default=target) if mitigation else target
            batch_target = min(batch_tokens, target-processed, next_stop-processed)
            while tokens < batch_target:
                if sampler is not None:
                    row = sampler.next()
                    rows.append(row)
                    tokens += row['sequence_length']
                    continue
                draw = rng.random()
                if draw < chat_probability:
                    row = rng.choice(chat)
                elif draw < chat_probability + abstention_probability:
                    anchor = rng.choice(anchors)
                    variants = ('zero', 'low') if curriculum_stage else ('zero', 'low', 'medium')
                    row = buckets['abstention', rng.choice(variants)][anchor]
                elif rng.random() < direct_probability:
                    # Sample the direct variant pool independently so zero-only IDs are eligible.
                    row = direct[rng.choice(direct_ids)]
                else:
                    if cursor == len(questions):
                        rng.shuffle(questions)
                        cursor = 0
                    question = questions[cursor]
                    cursor += 1
                    row = traces[question]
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
            for kind in ('sql', 'abstention','chat'):
                selected = [row for row in rows if row['kind'] == kind]
                metrics[f'data/{kind}_examples'] = len(selected)
                metrics[f'data/{kind}_tokens'] = sum(row['sequence_length'] for row in selected)
            direct_rows = [row for row in rows if row['kind'] == 'sql' and row['budget'] == 'zero']
            metrics['data/sql_zero_examples'] = len(direct_rows)
            metrics['data/sql_zero_tokens'] = sum(row['sequence_length'] for row in direct_rows)
            metrics['perf/input_tokens_per_second'] = tokens / (time.perf_counter() - update_start)
            if companion_peak is not None:
                metrics['train/companion_lr'] = optimizer.adamw.param_groups[0]['lr']
            snapshot_stops = [stop for stop in (2_000_000,4_000_000,8_000_000)
                              if processed-tokens < stop <= processed] if mitigation else []
            checkpoint_due = update == 1 or update % 50 == 0 or processed >= target or bool(snapshot_stops)
            if checkpoint_due:
                metrics['val/loss'] = validation_loss(model, validation)
            if curriculum_stage:
                for budget in ('zero', 'low', 'medium', 'high'):
                    metrics[f'data/{budget}_examples'] = sum(r['budget'] == budget for r in rows)
            if sampler is not None:
                metrics['train/clipped'] = int(norm.item()>1.)
                for source in ('high','old','pretrain'):
                    chosen = [r for r in rows if r['replay_source']==source]
                    metrics[f'data/{source}_input_tokens'] = sum(r['sequence_length'] for r in chosen)
                    metrics[f'data/{source}_supervised_tokens'] = sum(r['supervised_tokens'] for r in chosen)
                    metrics[f'data/{source}_cumulative_tokens'] = sampler.tokens[source]
                metrics['perf/peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            log.write(json.dumps(metrics)+'\n')
            log.flush()
            if tracker is not None:
                tracker.log(metrics)
            if checkpoint_due:
                from dataclasses import asdict
                temporary = directory / 'writing.pt'
                saved = dict(model=adapters.dense_state(model) if is_adapter else model.state_dict(), model_config=asdict(model.config),
                                optimizer=optimizer.state_dict(), tokens=processed, update=update,
                                search_peak=peak, weight_decay=weight_decay, batch_tokens=batch_tokens, optimizer_name=optimizer_name, companion_peak=companion_peak,
                                questions=questions, cursor=cursor, rng=rng.getstate(),
                                run_id=attempt, curriculum_stage=curriculum_stage)
                if mitigation is not None:
                    saved.update(mitigation=mitigation, sampler=sampler.state_dict())
                if is_adapter:
                    saved.update(adapter_state=adapters.adapter_state(model), base_checkpoint=str(initializer))
                torch.save(saved, temporary)
                os.replace(temporary, path)
                if snapshot_stops:
                    import shutil
                    (directory/'snapshots').mkdir(exist_ok=True)
                    for stop in snapshot_stops:
                        shutil.copyfile(path, directory/'snapshots'/f'tokens-{stop}.pt')
                volume.commit()
                print(f'Checkpoint {update=} {processed=} loss={mean.item():.4f}', flush=True)
        if tracker is not None:
            tracker.finish()
            volume.commit()
        return str(path)
