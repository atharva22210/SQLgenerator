"""Bounded cache/decoding control; preserves the completed baseline artifacts."""
import json
import os
import modal
from SFT.sequential_behavioral_forgetting.inference import image
from .common import RUN, volume, write_json

app = modal.App('sqlgen-rl1-sql-failure-inference-check')
image = image.add_local_python_source('RL')
OUT = RUN/'diagnostics/cause-v1'


@app.function(image=image, gpu='A10', cpu=4, memory=16384, volumes={'/vol': volume},
              max_containers=2, timeout=1800, scaledown_window=2)
def compare(prefix_cache):
    """Hold weights, prompts and seeds fixed; vary prefix-cache use only.

    A separate GPU replica per setting avoids cache state leaking between the
    controls. Cached greedy repetition checks longer complete responses too.
    """
    from vllm import LLM, SamplingParams
    from tokenizers import Tokenizer
    volume.reload()
    config = json.loads((RUN/'model/config.json').read_text())
    panel = json.loads((OUT/'panel.json').read_text())
    from .common import TOKENIZER
    tokenizer = Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    if config['head_dim'] not in (32, 64, 96, 128, 160, 192, 224, 256):
        os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    engine = LLM(model=str(RUN/'model'), skip_tokenizer_init=True, dtype='bfloat16',
        max_model_len=config['max_position_embeddings'], max_num_seqs=64,
        block_size=16, num_gpu_blocks_override=4096, max_num_batched_tokens=4096,
        gpu_memory_utilization=.5, enforce_eager=True, enable_prefix_caching=prefix_cache,
        enable_chunked_prefill=True, seed=42, generation_config='vllm')
    outputs = []
    for mode, temperature, top_p, n in [('greedy', 0., 1., 1), ('previous_sampling', .8, .95, 8), ('baseline_sampling', 1., 1., 8)]:
        options = [SamplingParams(n=n, temperature=temperature, top_p=top_p, top_k=-1,
            max_tokens=min(1536, config['max_position_embeddings']-len(r['prompt_ids'])),
            seed=42+i, stop_token_ids=[0], detokenize=False) for i, r in enumerate(panel)]
        generated = engine.generate([dict(prompt_token_ids=r['prompt_ids']) for r in panel], options, use_tqdm=False)
        for row, result in zip(panel, generated, strict=True):
            for sample in result.outputs:
                ids = list(sample.token_ids)
                outputs.append(dict(id=row['id'], origin=row['origin'], mode=mode,
                    prefix_cache=prefix_cache, token_ids=ids,
                    text=tokenizer.decode(ids[:-1] if ids and ids[-1] == 0 else ids, skip_special_tokens=False),
                    finish_reason=sample.finish_reason, cached_prompt_tokens=getattr(result, 'num_cached_tokens', None)))
        if mode == 'greedy':
            repeated = engine.generate([dict(prompt_token_ids=r['prompt_ids']) for r in panel], options, use_tqdm=False)
            for row, first, second in zip(panel, generated, repeated, strict=True):
                actual = list(first.outputs[0].token_ids)
                print(json.dumps(dict(id=row['id'], cache=prefix_cache,
                    full_greedy_repeat_equal=actual == list(second.outputs[0].token_ids))), flush=True)
    write_json(OUT/f'cache-{int(prefix_cache)}.json', outputs); volume.commit()
    return outputs
