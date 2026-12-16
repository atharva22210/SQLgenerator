"""vLLM-only GPU inference; independent of the Python 3.13 training image."""
import json
from pathlib import Path
import modal
app = modal.App('sqlgen-sequential-forgetting-vllm')
volume = modal.Volume.from_name('sqlgen-sft-data')
image = (modal.Image.debian_slim(python_version='3.12')
    .uv_pip_install('vllm==0.11.0', 'transformers==4.56.2')
    .env({'VLLM_USAGE_STATS': '0', 'VLLM_USE_V1': '1', 'HF_HUB_OFFLINE': '1'})
    .add_local_python_source('SFT.sequential_behavioral_forgetting'))


@app.function(image=image, gpu='A10', volumes={'/vol': volume}, timeout=14400,
              memory=16384, max_containers=1, scaledown_window=2)
def generate(evaluation_name: str, with_pass4: bool = False):
    """Generate greedy completions with raw token prompts, not a chat template.

    The exported tiny model uses head_dim=56. vLLM's FlexAttention supports
    this size without changing the model. Verify exported/native four-token
    predictions before using this engine for either stage's measurements.
    """
    import os
    import logging
    # Token-ID-only prompts intentionally omit tokenizer initialization. Stop
    # token 0 is supplied explicitly below; avoid thousands of identical logs.
    logging.getLogger('vllm.inputs.preprocess').setLevel(logging.ERROR)
    from vllm import LLM, SamplingParams
    volume.reload()
    out = Path('/vol/sft/evaluations')/evaluation_name
    model = out/'model'
    config = json.loads((model/'config.json').read_text())
    if config['head_dim'] not in (32, 64, 96, 128, 160, 192, 224, 256):
        os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    engine = LLM(model=str(model), skip_tokenizer_init=True, dtype='bfloat16',
                 max_model_len=config['max_position_embeddings'], max_num_seqs=64,
                 # A tiny model otherwise reserves ~17GiB of KV cache. Bound
                 # the pool explicitly: 4,096 blocks x 16 = 65,536 live tokens.
                 # This avoids very large FlexAttention indexing allocations
                 # while retaining room for 64 typical SQL completions.
                 block_size=16, num_gpu_blocks_override=4096,
                 max_num_batched_tokens=4096, gpu_memory_utilization=.5,
                 enforce_eager=True, enable_prefix_caching=False, seed=42,
                 generation_config='vllm')
    prompts = json.loads((out/'prompts.json').read_text())
    indices = json.loads((out/'parity-indices.json').read_text())
    parity = engine.generate([dict(prompt_token_ids=prompts[i]) for i in indices],
                             SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, detokenize=False), use_tqdm=False)
    actual = [list(r.outputs[0].token_ids) for r in parity]
    expected = json.loads((out/'parity.json').read_text())
    from .parity import matched_reference
    bf16_path = out/'parity-bfloat16.json'
    bf16 = json.loads(bf16_path.read_text()) if bf16_path.exists() else None
    matched = matched_reference(actual,expected,bf16)
    (out/'vllm-parity.json').write_text(json.dumps(dict(passed=True, expected=expected,
        expected_bf16=bf16, actual=actual,matched_reference=matched)))
    options = SamplingParams(temperature=0, max_tokens=1536, stop_token_ids=[0], detokenize=False)
    for start in range(0, len(prompts), 256):
        path = out/f'generations-{start}.json'
        if not path.exists():
            result = engine.generate([dict(prompt_token_ids=p) for p in prompts[start:start+256]], options, use_tqdm=False)
            rows = [dict(ids=list(r.outputs[0].token_ids), finish_reason=r.outputs[0].finish_reason,
                         stop_reason=r.outputs[0].stop_reason) for r in result]
            path.write_text(json.dumps(rows))
            volume.commit()
        print(f'vLLM: {min(start+256,len(prompts))}/{len(prompts)}', flush=True)
    if with_pass4:
        # Keep the greedy history unchanged. Four stochastic candidates are
        # additional SQL-only measurements; abstention has no execution pass@4.
        settings=dict(n=4,temperature=.8,top_p=.95,top_k=-1,seed=42,
                      max_tokens=1536,stop_token_ids=[0])
        metadata=out/'pass4-sampling.json'
        if metadata.exists() and json.loads(metadata.read_text())!=settings:
            raise ValueError('Cannot resume pass@4 with different sampling parameters')
        metadata.write_text(json.dumps(settings,indent=2));volume.commit()
        panel=json.loads((out/'fixtures.json').read_text())
        indices=[i for i,row in enumerate(panel) if row['kind']=='sql']
        sampled_options=SamplingParams(**settings,detokenize=False)
        for start in range(0,len(indices),64):
            path=out/f'pass4-generations-{start}.json'
            if path.exists():continue
            selected=indices[start:start+64]
            sampled=engine.generate([dict(prompt_token_ids=prompts[i]) for i in selected],
                                    sampled_options,use_tqdm=False)
            rows=[]
            for index,response in zip(selected,sampled,strict=True):
                if len(response.outputs)!=4:raise ValueError('Expected four candidates')
                rows.append(dict(original_index=index,candidates=[dict(ids=list(r.token_ids),
                    finish_reason=r.finish_reason,stop_reason=r.stop_reason) for r in response.outputs]))
            path.write_text(json.dumps(rows));volume.commit()
            print(f'vLLM pass@4: {min(start+64,len(indices))}/{len(indices)} prompts',flush=True)
    return str(out)
