"""One host with vLLM on cuda:0 and a GRPO worker on cuda:1."""
import json
import random
import time
from pathlib import Path
import modal
from ..part_b_rl_profiling.exp_1f_colocated_rl.gpu import (
    runtime, volume, initialize, refresh, digest, POOL, MODEL, write_json, EXPECTED_CHECKPOINT_SHA)
from ..part_b_rl_profiling.exp_1f_colocated_rl.plan import CAPS, panels, verified_groups
from ..part_b_rl_profiling.exp_1f_colocated_rl.stream import generate
from .schedule import run_steps

app = modal.App('sqlgen-1g-gpu')
OUT = Path('/vol/rl_experiments/1g-layouts')


@app.function(image=runtime, gpu='A10:2', cpu=8, memory=32768, volumes={'/vol':volume},
              timeout=900, retries=0, scaledown_window=2)
def profile(score, run_id, asynchronous):
    """Run one ten-step comparison arm. Only scalar summaries leave the volume."""
    import copy
    import torch
    from training.checkpointing import save_checkpoint, restore_checkpoint
    from ..part_b_rl_profiling.exp_1e2_grpo_correctness.trainer import GRPOConfig, update

    start = time.monotonic()
    dest = OUT/run_id
    if torch.cuda.device_count()!=2:
        raise RuntimeError('Expected two visible devices')
    torch.cuda.set_device(0)
    llm, mirror = initialize()
    # The mirror is the sampler's staging buffer. Mutating the learner while
    # generating cannot affect a single token until publish copies its state.
    model = copy.deepcopy(mirror).to('cuda:1')
    ref = copy.deepcopy(model).requires_grad_(False)
    c = model.config
    cfg = GRPOConfig(micro_batch_size=32, grad_accum_steps=16, bucket=True,
                     seq_len=c.max_seq_len, d_model=c.d_model, n_heads=c.n_heads,
                     n_layers=c.n_layers, n_kv_heads=c.n_kv_heads, ffn_dim=c.ffn_dim,
                     use_qk_norm=c.use_qk_norm, readout_base_width=c.readout_base_width)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.peak_lr, weight_decay=0.)
    rng = random.Random(cfg.seed)
    identity = dict(pool=digest(POOL), checkpoint=EXPECTED_CHECKPOINT_SHA)
    if identity['pool'] != json.loads((MODEL.parent/'audit.json').read_text())['pool']:
        raise ValueError('Unexpected training pool')
    batches = panels([json.loads(line) for line in POOL.read_text().splitlines()])
    learner_history = []

    installed = -1

    def publish():
        nonlocal installed
        mirror.load_state_dict(model.state_dict())
        count = refresh(llm, mirror)
        installed = len(learner_history)
        return count

    if publish()!=123 or next(model.parameters()).device.index!=1:
        raise ValueError('Failed initial GPU handoff')
    warm = time.monotonic()
    generate(llm, copy.deepcopy(batches[-1][:4]), -1, None, limit=64)
    if llm.llm_engine.reset_prefix_cache() is False:
        raise ValueError('Warm-up cache reset failed')
    warmup_s = time.monotonic()-warm
    print('Warm-up seconds', warmup_s, flush=True)

    def sample(batch, step, version):
        # Use a unique request key even for the two batches from version zero.
        if installed != version:
            raise ValueError('Sampler weights do not match requested version')
        row = generate(llm, batch, step-1, score, limit=CAPS)
        row['policy_version'] = installed
        answers = [a for g in batch for a in g['answers']]
        if len(answers)!=512 or len({a['key'] for a in answers})!=512:
            raise ValueError('Lost or repeated response')
        row.update(responses=len(answers), sampled_tokens=sum(len(a['ids']) for a in answers),
                   verification_retry_count=sum(bool(a['retry']) for a in answers),
                   unresolved_error_count=sum(a['reward'] is None for a in answers),
                   length_stops=sum(a['finish']=='length' for a in answers),
                   adherent=sum(a['adherent'] for a in answers)/len(answers))
        return row

    def learn(batch, step):
        nonlocal model, opt
        with torch.cuda.device(1):
            torch.cuda.reset_peak_memory_stats()
            groups = verified_groups(batch)
            if len(groups)<61:
                raise ValueError('Too many unavailable groups')
            t = time.monotonic()
            metrics = update(model, ref, opt, groups, cfg, step, monitor=step%5==0,
                             excluded_groups=64-len(groups))
            torch.cuda.synchronize()
            if metrics['generated_tokens']!=sum(len(a['ids']) for g in groups for a in g['answers']):
                raise ValueError('Missing training tokens')
            metrics.update(train_s=time.monotonic()-t, trained_answers=8*len(groups),
                           peak_gib=torch.cuda.max_memory_allocated()/2**30)
            learner_history.append(metrics.copy())
            t = time.monotonic()
            if step%5==0:
                path = dest/f'step-{step}.pt'
                save_checkpoint(path,model,opt,cfg,step,rng,sum(r['input_tokens'] for r in learner_history),
                                '',OUT,history=learner_history,dataset=identity)
                volume.commit()
                if step==5:
                    saved = torch.load(path, map_location='cpu', weights_only=True)
                    restored = copy.deepcopy(ref).requires_grad_(True)
                    resumed = torch.optim.AdamW(restored.parameters())
                    restore_checkpoint(saved,restored,resumed,cfg,rng)
                    for p,q in zip(model.parameters(),restored.parameters(),strict=True):
                        torch.testing.assert_close(p,q,atol=0,rtol=0)
                        for key in ('step','exp_avg','exp_avg_sq'):
                            torch.testing.assert_close(opt.state[p][key],resumed.state[q][key],atol=0,rtol=0)
                    model, opt = restored, resumed
            metrics['checkpoint_s'] = time.monotonic()-t
            return metrics

    def record(history):
        row = history[-1]
        step = row['optimizer_update']
        events = [dict(example=g['example'], key=a['key'], reason=a['reason'], sql=a['diagnostic_sql'])
                  for g in batches[step-1] for a in g['answers'] if 'diagnostic_sql' in a]
        write_json(dest/f'events-{step}.json', events)
        write_json(dest/'history.json', history)
        volume.commit()
        print('Update', step, 'lag', row['lag'], 'gen/train/transfer/peak',
              *(round(row[k],3) for k in ('generation_s','train_s','refresh_s','peak_gib')),
              'ratio',row['ratio_mean'],flush=True)

    startup = time.monotonic()-start
    history = run_steps(batches, asynchronous, sample, learn, publish, record)
    result = dict(history=history, startup_s=startup, warmup_s=warmup_s, gpu_elapsed_s=time.monotonic()-start,
                  mode='async' if asynchronous else 'sync', devices=[torch.cuda.get_device_name(i) for i in (0,1)],
                  identity=identity, microbatch=32, caps=CAPS)
    write_json(dest/'result.json', result)
    volume.commit()
    return result
