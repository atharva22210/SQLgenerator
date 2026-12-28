"""Identical greedy inference for the two prompt views; no model updates."""
import json
import os
import modal
from SFT.sequential_behavioral_forgetting.inference import image
from RL.baseline_goldilocks.common import RUN, TOKENIZER, volume, write_json
from .shared import OUT

app = modal.App('sqlgen-sft-serialization-paired-inference')
image = image.add_local_python_source('RL')


@app.function(image=image, gpu='A10', cpu=4, memory=16384, timeout=420,
              volumes={'/vol': volume}, max_containers=2, scaledown_window=2)
def generate(arm):
    """One replica per arm, same checkpoint, greedy settings and row order."""
    from vllm import LLM, SamplingParams
    from tokenizers import Tokenizer
    volume.reload(); destination = OUT/(arm+'-generations.json')
    if destination.exists():
        return json.loads(destination.read_text())
    panel = json.loads((OUT/'panel.json').read_text())
    config = json.loads((RUN/'model/config.json').read_text())
    if config['head_dim'] not in (32,64,96,128,160,192,224,256):
        os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    engine = LLM(model=str(RUN/'model'), skip_tokenizer_init=True, dtype='bfloat16',
        max_model_len=config['max_position_embeddings'], max_num_seqs=64,
        block_size=16, num_gpu_blocks_override=4096, max_num_batched_tokens=4096,
        gpu_memory_utilization=.5, enforce_eager=True, enable_prefix_caching=False,
        enable_chunked_prefill=True, seed=42, generation_config='vllm')
    tokenizer = Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    prompts = [r[arm+'_prompt_ids'] for r in panel]
    options = [SamplingParams(temperature=0., top_p=1., top_k=-1,
        max_tokens=min(1536,config['max_position_embeddings']-len(ids)),
        stop_token_ids=[0], detokenize=False) for ids in prompts]
    generated = engine.generate([dict(prompt_token_ids=p) for p in prompts], options, use_tqdm=False)
    results = []
    for row, output in zip(panel, generated, strict=True):
        sample = output.outputs[0]; ids = list(sample.token_ids)
        results.append(dict(id=row['id'], origin=row['origin'], arm=arm, token_ids=ids,
            response=tokenizer.decode(ids[:-1] if ids and ids[-1] == 0 else ids, skip_special_tokens=False),
            finish_reason=sample.finish_reason))
    write_json(destination,results); volume.commit(); return results
