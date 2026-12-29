"""Isolate the Python 3.12 vLLM image from trainer dependencies."""
import json
from pathlib import Path

import modal
from RL.baseline_goldilocks.common import volume, write_json
from SFT.sequential_behavioral_forgetting.inference import image as sampler

app = modal.App('sqlgen-rollout-sampler')
OUT = Path('/vol/rl_experiments/vllm-rollout-correctness-v1')
MODEL = OUT / 'model'


@app.function(image=sampler.add_local_python_source('RL'),
              volumes={'/vol': volume}, gpu='A10', timeout=600, memory=16384, scaledown_window=2)
def generate():
    """Keep the chosen log probability and ranked top five for each sampled ID."""
    import os
    import time
    from vllm import LLM, SamplingParams

    volume.reload()
    path = OUT/'rollouts.json'
    if path.exists():
        return len(json.loads(path.read_text()))
    start = time.monotonic()
    panel = json.loads((OUT/'panel.json').read_text())
    config = json.loads((MODEL/'config.json').read_text())
    limit = config['max_position_embeddings']
    if config['head_dim'] not in (32, 64, 96, 128, 160, 192, 224, 256):
        os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    engine = LLM(model=str(MODEL), skip_tokenizer_init=True, dtype='bfloat16',
                 max_model_len=limit, max_num_seqs=64, enforce_eager=True,
                 block_size=16, num_gpu_blocks_override=4096, max_num_batched_tokens=4096,
                 gpu_memory_utilization=.5, enable_prefix_caching=True,
                 seed=42, generation_config='vllm')
    prompts = [dict(prompt_token_ids=r['ids']) for r in panel]
    options = [SamplingParams(n=4, seed=42+i, temperature=1., top_p=1., top_k=-1,
               max_tokens=min(1536, limit-len(r['ids'])), stop_token_ids=[0],
               logprobs=5, detokenize=False) for i, r in enumerate(panel)]
    records = []
    for i, result in enumerate(engine.generate(prompts, options, use_tqdm=False)):
        if list(result.prompt_token_ids) != panel[i]['ids'] or len(result.outputs) != 4:
            raise ValueError('Unexpected request or group size')
        for answer in result.outputs:
            ids = list(answer.token_ids)
            # The chosen token can be outside the top five. Never rely on
            # dictionary insertion order to identify the greedy candidate.
            top = [sorted(step, key=lambda k: step[k].rank)[:5] for step in answer.logprobs]
            lp = [step[t].logprob for t, step in zip(ids, answer.logprobs, strict=True)]
            records.append(dict(prompt=i, ids=ids, top=top, lp=lp, finish=answer.finish_reason))
    if len(records) != 64:
        raise ValueError('Incomplete sample')
    write_json(path, records)
    write_json(OUT/'generation.json', dict(seconds=time.monotonic()-start))
    volume.commit()
    return len(records)
