"""One bounded A10 update. Never overwrite SFT-1 or resume on stale rollouts."""
import json
from pathlib import Path
import time

import modal

from RL.baseline_goldilocks.common import CHECKPOINT, digest, volume
from RL.external_source_profile.settings import EXPECTED_CHECKPOINT_SHA
from training.config import image

app = modal.App('sqlgen-1e2-trainer')
OUT = Path('/vol/rl_experiments/1e2-sft1-v1')


@app.function(image=image.add_local_python_source('RL'), volumes={'/vol': volume},
              gpu='A10', memory=16384, cpu=(2, 4), timeout=300, scaledown_window=2, retries=0)
def train():
    """Restore SFT-1 twice, train only the policy, and check the saved update."""
    import copy
    import random
    import torch
    from model.transformer_35m import Transformer, TransformerConfig
    from training.checkpointing import save_checkpoint, restore_checkpoint
    from .trainer import GRPOConfig, update

    volume.reload()
    path = OUT/'batch.json'
    batch = json.loads(path.read_text())
    if digest(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA or batch['checkpoint'] != EXPECTED_CHECKPOINT_SHA:
        raise ValueError('Policy version mismatch')
    state = torch.load(CHECKPOINT, weights_only=True, map_location='cpu', mmap=True)
    c = TransformerConfig(**state['model_config'])
    config = GRPOConfig(seq_len=c.max_seq_len, d_model=c.d_model, n_heads=c.n_heads,
                        n_layers=c.n_layers, n_kv_heads=c.n_kv_heads, ffn_dim=c.ffn_dim,
                        use_qk_norm=c.use_qk_norm, readout_base_width=c.readout_base_width)
    torch.manual_seed(config.seed)
    model = Transformer(c)
    model.load_state_dict(state['model'])
    model.cuda()
    ref = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.peak_lr, weight_decay=config.weight_decay)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    groups = batch['groups']
    metrics = update(model, ref, optimizer, groups, config, 1)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    answers = [a for g in groups for a in g['answers']]
    metrics.update(update_seconds=elapsed, input_tokens_per_second=metrics['input_tokens']/elapsed,
                   peak_gib=torch.cuda.max_memory_allocated()/2**30, responses=len(answers),
                   microbatches=config.grad_accum_steps, beta=config.beta, clip_epsilon=config.epsilon,
                   truncation=sum(a['finish']=='length' for a in answers)/len(answers),
                   budget_adherence=sum(a['adherent'] for a in answers)/len(answers),
                   format_compliance=sum(a['format_adherent'] for a in answers)/len(answers),
                   sql_parseable=sum(a['parseable'] for a in answers)/len(answers),
                   corrected_1525=sum(a['reason']=='mysql_unavailable_1525' for a in answers))
    for budget in ('zero','low','medium','high'):
        rewards = [a['reward'] for g in groups if g['budget']==budget for a in g['answers']]
        metrics['reward_'+budget] = sum(rewards)/len(rewards)
    if metrics['generated_tokens'] != sum(len(a['ids']) for a in answers):
        raise ValueError('Token count mismatch')
    if any(not torch.equal(p.cpu(), state['model'][k]) for k,p in ref.named_parameters()):
        raise ValueError('Reference drift')
    delta = sum((p.detach()-q).square().sum() for p,q in zip(model.parameters(),ref.parameters(),strict=True))
    metrics['parameter_delta_l2'] = float(delta.sqrt())
    if not 0 < metrics['parameter_delta_l2'] < float('inf'):
        raise ValueError('No finite parameter movement')
    target = OUT/f'update-{time.time_ns()}'
    checkpoint = target/'step1.pt'
    history = target/'history.jsonl'
    identity = dict(rollouts=digest(path), source=batch['checkpoint'])
    save_checkpoint(checkpoint, model, optimizer, config, 1, random.Random(config.seed),
                    metrics['input_tokens'], '', OUT, history=[metrics], dataset=identity)
    history.write_text(json.dumps(metrics, allow_nan=False)+'\n')
    restored = torch.load(checkpoint, map_location='cpu', weights_only=True)
    clone = Transformer(c)
    loaded = torch.optim.AdamW(clone.parameters())
    restore_checkpoint(restored, clone, loaded, config, random.Random())
    if restored['history'] != [metrics] or restored['dataset_identity'] != identity:
        raise ValueError('Checkpoint history or dataset mismatch')
    for p,q in zip(model.parameters(),clone.parameters(), strict=True):
        torch.testing.assert_close(p.cpu(), q, rtol=0, atol=0)
        for name in ('step', 'exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(optimizer.state[p][name].cpu(), loaded.state[q][name], rtol=0, atol=0)
    volume.commit()
    return str(target), history.read_text()


@app.local_entrypoint()
def main():
    """Copy only scalar history to the laptop, then validate both local formats."""
    target, history = train.remote()
    print(target, history)
    folder = Path('artifacts/rl/1e2') / Path(target).name
    folder.mkdir(parents=True)
    (folder/'history.jsonl').write_text(history)
    from .report import render
    render(folder)
