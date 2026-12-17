"""Bounded AdamW smoke check on the exported model and prepared SFT examples."""
from itertools import islice
from pathlib import Path
import random

import modal

from training.config import image, wandb_secret

app = modal.App('sqlgen-sft-training-smoke')
volume = modal.Volume.from_name('sqlgen-sft-data')
ROOT = Path('/vol/sft/sft-prep-20261206-v1/tokenized')
INIT = Path('/vol/pretrained/final-1fa2fb849cc2/raw_init.pt')


@app.function(image=image, gpu='A10', volumes={'/vol': volume}, timeout=900)
def train():
    """Return measured rows for two updates. Limit bucket reads for this smoke."""
    import torch
    from model.transformer_35m import Transformer, TransformerConfig
    from training.sft_dataset import collate_examples, iter_examples

    rng = random.Random(42)
    torch.manual_seed(42)
    state = torch.load(INIT, weights_only=True, mmap=True, map_location='cpu')
    model = Transformer(TransformerConfig(**state['model_config']))
    model.load_state_dict(state['model'])
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    buckets = {}
    for kind, budgets in [('sql', ['zero', 'low', 'medium', 'high']),
                          ('abstention', ['zero', 'low', 'medium'])]:
        for budget in budgets:
            buckets[kind, budget] = list(islice(iter_examples(ROOT, f'{kind}/train/{budget}'), 64))
    validation = list(islice(iter_examples(ROOT, 'sql/val/low'), 8))
    history = []
    processed = 0
    for update in (1, 2):
        rows = []
        tokens = 0
        while tokens < 16384:
            if rng.random() < 0.05:
                key = ('abstention', rng.choice(['zero', 'low', 'medium']))
            else:
                key = ('sql', rng.choices(['zero', 'low', 'medium', 'high'],
                                           weights=[25, 27, 21, 27])[0])
            row = rng.choice(buckets[key])
            rows.append(row)
            tokens += len(row['input_ids'])
        supervised = sum(sum(label != -100 for label in row['labels'][1:]) for row in rows)
        optimizer.zero_grad()
        model.train()
        weighted_loss = 0.
        for start in range(0, len(rows), 4):
            batch = collate_examples(rows[start:start + 4], 1)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _, loss = model(batch['input_ids'].cuda(), batch['labels'].cuda(), loss_chunk_size=64)
            # Weight each microbatch by its share of all assistant targets in this update.
            loss = loss * (batch['valid_target_count'] / supervised)
            loss.backward()
            weighted_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        processed += tokens
        model.eval()
        batch = collate_examples(validation, 1)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            _, val = model(batch['input_ids'].cuda(), batch['labels'].cuda(), loss_chunk_size=64)
        history.append({'non_padding_tokens': processed, 'optimizer_update': update,
                        'train/loss': weighted_loss, 'train/lr': 2e-5, 'val/loss': val.item()})
    return history


@app.function(image=image, secrets=[wandb_secret], timeout=600)
def report(history):
    """Publish on CPU so server-side chart verification uses no GPU time."""
    from SFT.sql_finetuning.tracking import publish
    return publish(history, 'adamw-2e-5-training-smoke', group='hyperparameter-search',
                   config=dict(smoke=True, seed=42, optimizer='AdamW', batch_token_target=16384,
                               validation='first eight low-budget SQL validation examples'))


@app.local_entrypoint()
def main():
    history = train.remote()
    print(history, flush=True)
    print(report.remote(history))
