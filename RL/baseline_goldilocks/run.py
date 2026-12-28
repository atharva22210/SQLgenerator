"""Two independent vLLM replicas sharing the deployed native MySQL verifier.

No optimizer or training API is used. Every output goes in a new experiment
directory; source checkpoint, frozen records, token bins and manifests are read-only.
"""
import hashlib
import json
from pathlib import Path
import time
import modal
from SFT.sql_finetuning.qwen_sft import export

from .common import DATA, RUN, CHECKPOINT, TOKENIZER, volume, verifier, write_json, digest
from .generation import generate, app as inference_app

app = modal.App('sqlgen-rl1-baseline-goldilocks')
app.include(inference_app)
cpu_image = export.image.add_local_python_source('RL')
@app.function(image=cpu_image, volumes={'/vol': volume}, cpu=4, memory=8192,
              timeout=1800, scaledown_window=2)
def prepare():
    """Snapshot eligibility and prompts, export the unchanged native checkpoint.

    Native four-token references in FP32 and BF16 check the existing vLLM
    conversion before stochastic sampling. Full SQL answers never enter prompts.
    """
    import torch
    from safetensors.torch import save_file
    from model.transformer_35m import Transformer, TransformerConfig
    from .metrics import sample_panel
    volume.reload(); torch.set_num_threads(4)
    if (RUN/'preparation.json').exists():
        meta = json.loads((RUN/'preparation.json').read_text())
        if meta['checkpoint_sha256'] != digest(CHECKPOINT):
            raise ValueError('Starting checkpoint changed')
        return meta
    service = verifier(); coverage = service.coverage.remote()
    availability = {s: service.availability.remote(s) for s in ('train', 'validation')}
    rows = {s: [json.loads(line) for line in (DATA/(s+'.jsonl')).read_text().splitlines()]
            for s in ('train', 'validation')}
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True, mmap=True)
    if state['run_id'] != CHECKPOINT.parent.name or state['tokens'] != 8_000_025:
        raise ValueError('Expected original unchanged token-share SFT checkpoint')
    config = TransformerConfig(**state['model_config'])
    # Final records already specify the unchanged zero-thinking prompt variant.
    eligible = {s: {r['example_id'] for r in availability[s] if r['available']}
                for s in rows}
    for s in rows:
        eligible[s] &= {r['example_id'] for r in rows[s] if r.get('context_eligible', True)
                       and 0 < len(r['prompt_ids']) < config.max_seq_len-4}
    plan = json.loads((DATA/'sampling_plan.json').read_text())
    train = sample_panel(rows['train'], eligible['train'], plan['target_mix'])
    validation = [r for r in rows['validation'] if r['example_id'] in eligible['validation']]
    panel = []
    for split, records in [('train', train), ('validation', validation)]:
        for i, row in enumerate(records):
            panel.append(dict(group_id=f'{split}-{i:04d}', split=split, example_id=row['example_id'],
                difficulty=row['difficulty'], source=row['source'], prompt_ids=row['prompt_ids'],
                budget='zero', max_new_tokens=min(1536, config.max_seq_len-len(row['prompt_ids']))))
    model_dir = RUN/'model'; model_dir.mkdir(parents=True, exist_ok=True)
    hf_config, weights = export.native_hf_weights(config, state['model'])
    write_json(model_dir/'config.json', hf_config)
    save_file(weights, str(model_dir/'model.safetensors'))
    indices = [0, len(panel)//2, len(panel)-1]
    model = Transformer(config).eval(); model.load_state_dict(state['model'])
    references = {}
    for precision in ('fp32', 'bf16'):
        if precision == 'bf16':
            for parameter in model.parameters():
                parameter.data = parameter.data.bfloat16()
        expected = []
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=precision == 'bf16'):
            for i in indices:
                ids = torch.tensor([panel[i]['prompt_ids']]); tokens = []
                for _ in range(4):
                    logits, _ = model(ids); token = int(logits[0, -1].argmax())
                    tokens.append(token); ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
                expected.append(tokens)
        references[precision] = expected
    write_json(RUN/'parity.json', dict(indices=indices, references=references))
    write_json(RUN/'panel.json', panel)
    write_json(RUN/'eligibility.json', availability)
    meta = dict(checkpoint=str(CHECKPOINT), checkpoint_sha256=digest(CHECKPOINT),
        checkpoint_tokens=state['tokens'], dataset=str(DATA),
        dataset_sha256={s: digest(DATA/(s+'.jsonl')) for s in rows}, sampling_plan=plan,
        eligible_counts={s: len(eligible[s]) for s in rows}, verifier_coverage=coverage,
        groups={s: sum(r['split'] == s for r in panel) for s in rows},
        settings=dict(n=8, temperature=1., top_p=1., top_k=-1, max_new_tokens=1536,
                      eos_token_id=0, seed=42, gpu='A10', replicas=2,
                      prefix_caching=True, chunked_prefill=True, max_num_seqs=64, kv_cache_token_slots=65536,
                      train_sampling='stratified largest-remainder target; uniform within bin with replacement'))
    write_json(RUN/'preparation.json', meta); volume.commit()
    print(json.dumps(meta), flush=True); return meta


@app.function(image=cpu_image, volumes={'/vol': volume}, cpu=2, memory=4096, timeout=600, scaledown_window=2)
def report():
    """Aggregate saved samples only; no generation, filtering or weight changes."""
    from .metrics import summarize, describe
    volume.reload(); batches = [json.loads(p.read_text()) for p in sorted(RUN.glob('shard-*/batch-*.json'))]
    groups = [g for b in batches for g in b['groups']]
    panel = json.loads((RUN/'panel.json').read_text())
    if len(groups) != len(panel) or {g['group_id'] for g in groups} != {g['group_id'] for g in panel}:
        raise ValueError('Evaluation panel is incomplete')
    groups.sort(key=lambda g: g['group_id'])
    # Match the existing SFT judge: EOS is a generation control, not SQL text.
    # Keep raw responses and token IDs for audit; never strip structural tags.
    # Rescoring saved samples needs CPU only and does not regenerate any output.
    from tokenizers import Tokenizer
    raw = Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    service = verifier(); rescore_calls = []
    for offset in range(0, len(groups), 16):
        chunk = groups[offset:offset+16]
        for group in chunk:
            for rollout in group['rollouts']:
                rollout['response_with_eos'] = rollout['response']
                ids = rollout['token_ids']
                rollout['response'] = raw.decode(ids[:-1] if ids and ids[-1] == 0 else ids,
                                                 skip_special_tokens=False)
        for split in ('train', 'validation'):
            pending = [(g, r) for g in chunk if g['split'] == split for r in g['rollouts']]
            if not pending:
                continue
            items = [dict(example_id=g['example_id'], rollout_id=r['rollout_id'], response=r['response']) for g, r in pending]
            before = time.perf_counter(); results = service.verify_batch.remote(items, split=split)
            rescore_calls.append(dict(count=len(items), seconds=time.perf_counter()-before))
            for (_, rollout), item, result in zip(pending, items, results, strict=True):
                if result['rollout_id'] != item['rollout_id']:
                    raise ValueError('Rescore changed rollout ordering')
                rollout.update(result)
    metrics = summarize(groups)
    generation_seconds = sum(b['generation_seconds'] for b in batches)
    generated_tokens = sum(b['generated_tokens'] for b in batches)
    shards = [json.loads(p.read_text()) for p in RUN.glob('shard-*/summary.json')]
    makespan = max(s['finished_at'] for s in shards)-min(s['started_at'] for s in shards)
    metrics['runtime'] = dict(generated_tokens=generated_tokens, summed_gpu_generation_seconds=generation_seconds,
        tokens_per_gpu_active_second=generated_tokens/generation_seconds,
        two_gpu_wall_seconds=makespan, end_to_end_tokens_per_second=generated_tokens/makespan,
        verifier_batch_remote_seconds=describe([c['remote_seconds'] for b in batches for c in b['verifier_calls']]),
        final_rescore_batch_seconds=describe([c['seconds'] for c in rescore_calls]),
        verifier_query_seconds=describe([r['execution_latency_seconds'] for g in groups for r in g['rollouts']]))
    metrics['preparation'] = json.loads((RUN/'preparation.json').read_text())
    write_json(RUN/'metrics.json', metrics)
    (RUN/'rollouts.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in groups))
    volume.commit(); print(json.dumps(metrics, indent=2), flush=True); return metrics


@app.local_entrypoint()
def main():
    prepare.remote()
    # Independent replicas are cheaper than tensor-parallelizing this tiny model.
    list(generate.map([0, 1]))
    report.remote()
