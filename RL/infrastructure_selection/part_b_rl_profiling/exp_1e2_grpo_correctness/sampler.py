"""Freeze one version-zero SFT-1 batch for trainer correctness and later replay."""
import json
from pathlib import Path

import modal
from RL.baseline_goldilocks.common import volume, write_json, digest
from RL.infrastructure_selection.part_a_inference.baseline import MODEL, POOL, panel, image


app = modal.App('sqlgen-1e2-sampler')
OUT = Path('/vol/rl_experiments/1e2-sft1-v1')


@app.function(image=image.add_local_python_source('RL'), volumes={'/vol': volume},
              gpu='A10', cpu=(2, 4), memory=16384, timeout=300, retries=0, scaledown_window=2)
def sample():
    """Save 64 ordered groups with sampled IDs and scores, never synthetic EOS."""
    import os
    os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    from vllm import LLM, SamplingParams
    audit = json.loads((MODEL.parent/'audit.json').read_text())
    if digest(POOL) != audit['pool']:
        raise ValueError('Training pool changed')
    prompts, _ = panel([json.loads(line) for line in POOL.read_text().splitlines()])
    limit = json.loads((MODEL/'config.json').read_text())['max_position_embeddings']
    engine = LLM(model=str(MODEL), skip_tokenizer_init=True, dtype='bfloat16',
                 max_model_len=limit, max_num_seqs=64, enforce_eager=True,
                 block_size=16, num_gpu_blocks_override=4096, max_num_batched_tokens=4096,
                 gpu_memory_utilization=.5, enable_prefix_caching=True,
                 seed=42, generation_config='vllm')
    options = [SamplingParams(n=8, seed=p['seed'], temperature=1., top_p=1., top_k=-1,
                              max_tokens=min(1536, limit-len(p['ids'])), stop_token_ids=[0],
                              logprobs=5, detokenize=False) for p in prompts]
    results = engine.generate([dict(prompt_token_ids=p['ids']) for p in prompts],
                              options, use_tqdm=False)
    for p, result in zip(prompts, results, strict=True):
        if list(result.prompt_token_ids) != p['ids'] or len(result.outputs) != 8:
            raise ValueError('Incomplete or reordered group')
        p['answers'] = []
        for answer in result.outputs:
            ids = list(answer.token_ids)
            lp = [step[t].logprob for t, step in zip(ids, answer.logprobs, strict=True)]
            p['answers'].append(dict(ids=ids, old=lp, finish=answer.finish_reason))
    write_json(OUT/'sample.json', dict(checkpoint=audit['checkpoint'], groups=prompts))
    volume.commit()
