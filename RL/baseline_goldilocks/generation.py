"""Two vLLM replicas with paged KV and automatic prompt-prefix caching."""
import json
import time
import modal
from SFT.sequential_behavioral_forgetting.inference import image as inference_image
from .common import RUN, TOKENIZER, volume, verifier, write_json

app = modal.App('sqlgen-rl1-goldilocks-inference')
gpu_image = inference_image.add_local_python_source('RL')


@app.function(image=gpu_image, gpu='A10', volumes={'/vol': volume}, cpu=4, memory=16384,
              timeout=7200, max_containers=2, scaledown_window=2)
def generate(shard):
    """One GPU replica samples half the panel; batches share the CPU verifier.

    n=8 makes independent draws, allowing naturally identical outputs. We never
    force diversity, discard failures or treat unavailable execution as zero.
    Save each 16-prompt block before continuing so partial work is recoverable.
    """
    import logging
    import os
    from transformers import PreTrainedTokenizerFast
    from vllm import LLM, SamplingParams
    from SFT.sequential_behavioral_forgetting.parity import matched_reference
    logging.getLogger('vllm.inputs.preprocess').setLevel(logging.ERROR)
    volume.reload(); start = time.time(); out = RUN/f'shard-{shard}'
    out.mkdir(parents=True, exist_ok=True)
    # A resumed shard retains its first parity timestamp, so throughput cannot
    # become artificially high by dividing all saved tokens by only retry time.
    if (out/'parity.json').exists():
        start = min(start, (out/'parity.json').stat().st_mtime)
    if (out/'summary.json').exists():
        return json.loads((out/'summary.json').read_text())
    config = json.loads((RUN/'model/config.json').read_text())
    if config['head_dim'] not in (32, 64, 96, 128, 160, 192, 224, 256):
        os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    engine = LLM(model=str(RUN/'model'), skip_tokenizer_init=True, dtype='bfloat16',
        max_model_len=config['max_position_embeddings'], max_num_seqs=64,
        block_size=16, num_gpu_blocks_override=4096, max_num_batched_tokens=4096,
        gpu_memory_utilization=.5, enforce_eager=True, enable_prefix_caching=True, enable_chunked_prefill=True,
        seed=42+shard, generation_config='vllm')
    panel = json.loads((RUN/'panel.json').read_text())
    parity = json.loads((RUN/'parity.json').read_text())
    actual = engine.generate([dict(prompt_token_ids=panel[i]['prompt_ids']) for i in parity['indices']],
        SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, detokenize=False), use_tqdm=False)
    reference = matched_reference([list(r.outputs[0].token_ids) for r in actual],
        parity['references']['fp32'], parity['references']['bf16'])
    # Repeat identical prefixes after filling the cache. Cache reuse must retain
    # exact native greedy predictions before we trust stochastic measurements.
    cached = engine.generate([dict(prompt_token_ids=panel[i]['prompt_ids']) for i in parity['indices']],
        SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, detokenize=False), use_tqdm=False)
    matched_reference([list(r.outputs[0].token_ids) for r in cached],
        parity['references']['fp32'], parity['references']['bf16'])
    write_json(out/'parity.json', dict(passed=True, cached_parity_passed=True,
        matched_reference=reference, cached_prompt_tokens=[getattr(r, 'num_cached_tokens', None) for r in cached]))
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(TOKENIZER), local_files_only=True)
    if tokenizer.eos_token_id != 0:
        raise ValueError('Unexpected custom tokenizer EOS')
    selected = panel[shard::2]; service = verifier()
    for offset in range(0, len(selected), 16):
        path = out/f'batch-{offset:04d}.json'
        if path.exists():
            continue
        records = selected[offset:offset+16]
        options = [SamplingParams(n=8, temperature=1., top_p=1., top_k=-1,
            seed=42+int(r['group_id'].split('-')[-1])+(10000 if r['split'] == 'validation' else 0),
            max_tokens=r['max_new_tokens'], stop_token_ids=[0], detokenize=False) for r in records]
        before = time.perf_counter()
        generated = engine.generate([dict(prompt_token_ids=r['prompt_ids']) for r in records], options, use_tqdm=False)
        generation_seconds = time.perf_counter()-before; groups = []
        for row, output in zip(records, generated, strict=True):
            if len(output.outputs) != 8:
                raise ValueError('Expected exactly eight independent samples')
            rollouts = []
            for i, sample in enumerate(output.outputs):
                ids = list(sample.token_ids)
                text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                # Measure open thoughts too: a missing closing tag is not zero reasoning.
                reasoning = text.split('<think>', 1)[1].split('</think>', 1)[0] if '<think>' in text else ''
                rollouts.append(dict(rollout_id=row['group_id']+f'-{i}', token_ids=ids, response=text,
                    reasoning_tokens=len(tokenizer.encode(reasoning.strip(), add_special_tokens=False)),
                    finish_reason=sample.finish_reason, stop_reason=sample.stop_reason,
                    truncated=sample.finish_reason == 'length'))
            groups.append(dict(row, rollouts=rollouts))
        # Split train/validation calls: identifiers alone must not cross cache namespaces.
        calls = []; before = time.perf_counter()
        for split in ('train', 'validation'):
            pending = [(g, r) for g in groups if g['split'] == split for r in g['rollouts']]
            if not pending:
                continue
            items = [dict(example_id=g['example_id'], rollout_id=r['rollout_id'], response=r['response']) for g, r in pending]
            t = time.perf_counter(); judgments = service.verify_batch.remote(items, split=split)
            elapsed = time.perf_counter()-t
            for (_, rollout), item, result in zip(pending, items, judgments, strict=True):
                if (result['example_id'], result['rollout_id']) != (item['example_id'], item['rollout_id']):
                    raise ValueError('Verifier changed rollout ordering')
                rollout.update(result)
            calls.append(dict(split=split, count=len(items), remote_seconds=elapsed))
        write_json(path, dict(groups=groups, generation_seconds=generation_seconds,
            cached_prompt_tokens=[getattr(r, 'num_cached_tokens', None) for r in generated],
            verifier_wall_seconds=time.perf_counter()-before, verifier_calls=calls,
            generated_tokens=sum(len(r['token_ids']) for g in groups for r in g['rollouts'])))
        volume.commit(); print(f'Shard {shard}: {min(offset+16,len(selected))}/{len(selected)} groups', flush=True)
    result = dict(shard=shard, groups=len(selected), started_at=start, finished_at=time.time())
    write_json(out/'summary.json', result); volume.commit(); return result
