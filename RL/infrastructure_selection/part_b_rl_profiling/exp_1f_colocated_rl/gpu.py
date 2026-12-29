"""One local vLLM engine and a dense PyTorch learner on a single A10."""
import json
import time
from pathlib import Path
import modal

from RL.baseline_goldilocks.common import CHECKPOINT, digest, volume, write_json
from RL.external_source_profile.settings import EXPECTED_CHECKPOINT_SHA
from RL.infrastructure_selection.part_a_inference.baseline import MODEL, POOL, image
from .plan import panels, CAPS, verified_groups

app = modal.App('sqlgen-1f-gpu')
runtime = image.add_local_python_source('RL', 'model', 'training', 'SFT.sql_finetuning.qwen_sft')
OUT = Path('/vol/rl_experiments/1f-colocated')


def refresh(llm, model):
    """Load the scaled HF export, verify fused BF16 tensors and clear stale KV blocks."""
    import torch
    from SFT.sql_finetuning.qwen_sft.export import native_hf_weights
    _, weights = native_hf_weights(model.config, model.state_dict())

    def install(decoder):
        # In-process V1 lets the worker consume device tensors without an RPC copy.
        with torch.inference_mode():
            decoder.load_weights(weights.items())
            checks = []
            for name, param in decoder.named_parameters():
                if 'qkv_proj' in name:
                    expected = torch.cat([weights[name.replace('qkv_proj', k+'_proj')] for k in 'qkv'])
                elif 'gate_up_proj' in name:
                    expected = torch.cat([weights[name.replace('gate_up_proj', k+'_proj')] for k in ('gate','up')])
                else:
                    expected = weights[name]
                checks.append((param == expected.to(param.dtype)).all())
            if not torch.stack(checks).all():
                raise ValueError('Sampler refresh failed')
            return len(checks)
    count, = llm.apply_model(install)
    if not count or llm.llm_engine.reset_prefix_cache() is False:
        raise ValueError('Incomplete cache reset')
    torch.cuda.synchronize()
    return count


def initialize(*, separate=False):
    """Verify checkpoint identity before creating the engine and FP32 learner."""
    import torch
    import os
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING='1' if separate else '0', VLLM_ATTENTION_BACKEND='FLEX_ATTENTION')
    from vllm import LLM
    from model.transformer_35m import Transformer, TransformerConfig

    if digest(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA:
        raise ValueError('Unexpected checkpoint')
    state = torch.load(CHECKPOINT, weights_only=True, map_location='cpu', mmap=True)
    c = TransformerConfig(**state['model_config'])
    llm = LLM(model=str(MODEL), skip_tokenizer_init=True, dtype='bfloat16',
              max_model_len=c.max_seq_len, max_num_seqs=64, enforce_eager=True,
              block_size=16, num_gpu_blocks_override=4096, max_num_batched_tokens=4096,
              gpu_memory_utilization=.5, enable_prefix_caching=True,
              seed=42, generation_config='vllm')
    if separate:
        return llm, None
    return llm, load_policy(state, c)


def load_policy(state, c):
    """Materialize only the native FP32 actor, leaving vLLM weights unchanged."""
    from model.transformer_35m import Transformer
    model = Transformer(c).float()
    model.load_state_dict(state['model'])
    model.cuda().eval()
    return model


@app.function(image=runtime, gpu='A10', volumes={'/vol': volume}, timeout=210,
              cpu=(2,4), memory=16384, retries=0, scaledown_window=2)
def probe():
    """Check in-place weight loading and streaming on two short prompts."""
    from .stream import generate
    llm, model = initialize()
    print("Verified sampler tensors", refresh(llm, model), flush=True)
    batch = panels([json.loads(line) for line in POOL.read_text().splitlines()])[0][:2]
    return generate(llm, batch, 0, None, limit=8)


@app.function(image=runtime, gpu='A10', volumes={'/vol': volume}, timeout=900,
              cpu=(2,4), memory=16384, retries=0, scaledown_window=2)
def profile(score, run_id):
    """Train on ten fresh panels. Persist history after each completed refresh."""
    import copy
    import random
    import torch
    from training.checkpointing import save_checkpoint, restore_checkpoint
    from ..exp_1e2_grpo_correctness.trainer import GRPOConfig, update
    from .stream import generate

    start = time.monotonic()
    dest = OUT/run_id
    llm, model = initialize()
    print("Verified sampler tensors", refresh(llm, model), flush=True)
    ref = copy.deepcopy(model).requires_grad_(False)
    c = model.config
    cfg = GRPOConfig(micro_batch_size=16, grad_accum_steps=32, bucket=True,
                     seq_len=c.max_seq_len, d_model=c.d_model, n_heads=c.n_heads,
                     n_layers=c.n_layers, n_kv_heads=c.n_kv_heads, ffn_dim=c.ffn_dim,
                     use_qk_norm=c.use_qk_norm, readout_base_width=c.readout_base_width)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.peak_lr, weight_decay=0.)
    batches = panels([json.loads(line) for line in POOL.read_text().splitlines()])
    identity = dict(pool=digest(POOL), checkpoint=EXPECTED_CHECKPOINT_SHA)
    if identity['pool'] != json.loads((MODEL.parent/'audit.json').read_text())['pool']:
        raise ValueError('Training pool changed')
    rng = random.Random(cfg.seed)
    history = []
    # Preemptions restart the same Modal input. Continue only when both the
    # saved state and the measurements identify the same completed update.
    target = dest/'step-5.pt'
    if target.exists() and (dest/'resume.json').exists():
        saved = torch.load(target, map_location='cpu', weights_only=True)
        prior = json.loads((dest/'resume.json').read_text())[:5]
        if len(prior)==5 and saved['dataset_identity']==identity and saved['update']==5:
            for i, record in enumerate(saved['history']):
                if any(prior[i][k] != v for k,v in record.items()):
                    raise ValueError('History differs from committed checkpoint')
            restore_checkpoint(saved, model, opt, cfg, rng)
            refresh(llm, model)
            history = prior
            print('Recovered five completed updates', flush=True)
        del saved
    resumed_steps = len(history)
    # Match the original 1A four-prompt warm-up. Charge its wall time to
    # startup, discard all answers and clear prefixes before timing training.
    warm_start = time.monotonic()
    generate(llm, copy.deepcopy(batches[-1][:4]), -1, None, limit=64)
    if llm.llm_engine.reset_prefix_cache() is False:
        raise ValueError('Warm-up left stale prefixes')
    warmup_s = time.monotonic()-warm_start
    print('Warm-up seconds', warmup_s, flush=True)
    startup = time.monotonic()-start
    for step, groups in enumerate(batches[resumed_steps:], resumed_steps+1):
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        row = generate(llm, groups, step-1, score, limit=CAPS)
        answers = [a for g in groups for a in g['answers']]
        events = []
        for g in groups:
            for a in g['answers']:
                if 'diagnostic_sql' in a:
                    events.append(dict(example=g['example'], key=a['key'], sql=a.pop('diagnostic_sql'),
                                       reason=a['reason'], retry=a['retry'], reward=a['reward'],
                                       finish=a['finish']))
        if all(any(a['reward'] is None for a in g['answers']) for g in groups):
            write_json(dest/f'blocked-{step}.json', events)
            volume.commit()
        kept = verified_groups(groups)
        excluded = len(groups)-len(kept)
        if excluded > 3:
            write_json(dest/f'blocked-{step}.json', events)
            volume.commit()
            raise ValueError('More than 3 unscored groups, check verifier health')
        t1 = time.monotonic()
        row.update(update(model, ref, opt, kept, cfg, step, monitor=step%5==0,
                          excluded_groups=excluded))
        torch.cuda.synchronize()
        t2 = time.monotonic()
        tensors = refresh(llm, model)
        t3 = time.monotonic()
        if row['generated_tokens'] != sum(len(a['ids']) for g in kept for a in g['answers']):
            raise ValueError('Lost training targets')
        if abs(row['ratio_mean']-1) > .02 or row['outside_clip'] > .05:
            raise ValueError('Investigate fresh-policy disagreement before proceeding')
        row.update(train_s=t2-t1, refresh_s=t3-t2, tensors=tensors,
                   peak_gib=torch.cuda.max_memory_allocated()/2**30, responses=len(answers),
                   truncation=sum(a['finish']=='length' for a in answers)/512,
                   corrected_1327=sum(a['reason']=='mysql_error_1327' for a in answers),
                   corrected_1525=sum(a['reason']=='mysql_error_1525' for a in answers),
                   invalid_sql_count=sum(a['status'] in ('invalid','unsafe') for a in answers),
                   parser_replayed_answers=sum(a['parser_replay'] for a in answers),
                   verification_retry_count=sum(bool(a['retry']) for a in answers),
                   retry_success_count=sum(bool(a['retry']) and a['reward'] is not None for a in answers),
                   unresolved_error_count=sum(a['reward'] is None for a in answers),
                   excluded_group_count=excluded, trained_answers=8*len(kept),
                   sampled_tokens=sum(len(a['ids']) for a in answers),
                   length_stops=sum(a['finish']=='length' for a in answers),
                   incomplete_at_cap=sum(a['reason']=='incomplete_at_cap' for a in answers),
                   complete_at_cap=sum(a['finish']=='length' and a['reward']==1 for a in answers))
        for budget in CAPS:
            members = [a for g in groups if g['budget']==budget for a in g['answers']]
            row['cap_hits_'+budget] = sum(a['finish']=='length' for a in members)
        for a in answers:
            if (a['reason'] or '').startswith('mysql_error_'):
                row[a['reason']] = row.get(a['reason'],0)+1
        for field in ('adherent', 'formatted', 'parseable'):
            row[field] = sum(a[field] for a in answers)/512
        for budget in ('zero','low','medium','high'):
            rewards = [a['reward'] for g in kept if g['budget']==budget for a in g['answers']]
            row['reward_'+budget] = sum(rewards)/len(rewards)
        history.append(row)
        if step%5==0:
            target = dest/f'step-{step}.pt'
            save_checkpoint(target, model, opt, cfg, step, rng, sum(r['input_tokens'] for r in history),
                            '', OUT, history=history, dataset=identity)
            volume.commit()
            if step == 5:
                # Restore into a new optimizer and policy, then use the restored
                # state for step six. The reference stays frozen throughout.
                saved = torch.load(target, map_location='cpu', weights_only=True)
                if saved['dataset_identity'] != identity or saved['history'] != history:
                    raise ValueError('Inconsistent resume cursor')
                restored = copy.deepcopy(ref).requires_grad_(True)
                resumed = torch.optim.AdamW(restored.parameters())
                restore_checkpoint(saved, restored, resumed, cfg, rng)
                for p,q in zip(model.parameters(),restored.parameters(), strict=True):
                    torch.testing.assert_close(p,q,atol=0,rtol=0)
                    for k in ('step','exp_avg','exp_avg_sq'):
                        torch.testing.assert_close(opt.state[p][k], resumed.state[q][k], atol=0,rtol=0)
                model, opt = restored, resumed
                del saved
                refresh(llm, model)
        row['checkpoint_s'] = time.monotonic()-t3
        row['step_s'] = time.monotonic()-t0
        write_json(dest/f'events-{step}.json', events)
        write_json(dest/'history.json', history)
        volume.commit()
        row['logging_s'] = time.monotonic()-t0-row['step_s']
        if step == 5:
            # Only publish a recovery marker once the checkpoint and the exact
            # timing history are durable. An interrupted write cannot mix runs.
            write_json(dest/'resume.json', history)
            volume.commit()
        print('Update',step,'seconds',round(row['step_s'],2),'reward',row['mean_reward'],
              'ratio',row['ratio_mean'],'peak GiB',round(row['peak_gib'],2),flush=True)
    result = dict(history=history, caps=CAPS, warmup_s=warmup_s, resumed_steps=resumed_steps, startup_s=startup, gpu_elapsed_s=time.monotonic()-start,
                  device=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
    write_json(dest/'result.json',result)
    volume.commit()
    return result
