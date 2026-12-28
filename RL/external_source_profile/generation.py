"""GPU-only inference for the eight independent samples and greedy control."""

import json
import os
import time

import modal

from RL.baseline_goldilocks.common import CHECKPOINT, RUN, TOKENIZER, volume, write_json
from SFT.sequential_behavioral_forgetting.inference import image as inference_image

from .settings import EXPECTED_CHECKPOINT_SHA, OUT

app = modal.App('sqlgen-external-source-profile-gpu')
gpu_image = inference_image.add_local_python_source('RL')


@app.function(image=gpu_image, volumes={'/vol':volume}, gpu='A10', cpu=4, memory=16384,
              timeout=430, scaledown_window=2)
def generate(source: str, deadline: float):
    from tokenizers import Tokenizer
    from vllm import LLM, SamplingParams
    from SFT.sequential_behavioral_forgetting.parity import matched_reference

    folder = OUT/source
    volume.reload()
    panel = json.loads((folder/'panel.json').read_text())
    if not panel:
        return 0
    if time.time() >= deadline-40:
        raise TimeoutError('Insufficient inference time')
    export = json.loads((RUN/'preparation.json').read_text())
    if (export['checkpoint'] != str(CHECKPOINT) or export['checkpoint_tokens'] != 8_000_025
            or export['checkpoint_sha256'] != EXPECTED_CHECKPOINT_SHA):
        raise ValueError('Inference export differs from original SFT-1')
    cfg = json.loads((RUN/'model/config.json').read_text())
    if cfg['head_dim'] not in (32, 64, 96, 128, 160, 192, 224, 256):
        os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    engine = LLM(model=str(RUN/'model'), skip_tokenizer_init=True, dtype='bfloat16',
                 max_model_len=cfg['max_position_embeddings'], max_num_seqs=64, block_size=16,
                 num_gpu_blocks_override=4096, max_num_batched_tokens=4096, gpu_memory_utilization=.5,
                 enforce_eager=True, enable_prefix_caching=True, enable_chunked_prefill=True,
                 seed=42, generation_config='vllm')
    parity = json.loads((RUN/'parity.json').read_text())
    baseline_panel = json.loads((RUN/'panel.json').read_text())
    check = engine.generate([dict(prompt_token_ids=baseline_panel[i]['prompt_ids']) for i in parity['indices']],
                            SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, detokenize=False),
                            use_tqdm=False)
    matched = matched_reference([list(r.outputs[0].token_ids) for r in check],
                                parity['references']['fp32'], parity['references']['bf16'])
    write_json(folder/'parity.json', dict(matched_reference=matched))
    tokenizer = Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))

    def decode(sample):
        ids = list(sample.token_ids)
        body = ids[:-1] if ids and ids[-1] == 0 else ids
        return dict(response=tokenizer.decode(body, skip_special_tokens=False),
                    tokens=len(ids), finish_reason=sample.finish_reason)

    count = 0
    for offset in range(0, len(panel), 8):
        if time.time() >= deadline-40:
            break
        path = folder/f'rollouts-{offset:03d}.json'
        if path.exists():
            count += len(json.loads(path.read_text()))
            continue
        group = panel[offset:offset+8]
        prompts = [dict(prompt_token_ids=row['prompt_ids']) for row in group]
        bounds = [min(1536, cfg['max_position_embeddings']-len(row['prompt_ids'])) for row in group]
        greedy = engine.generate(prompts, [SamplingParams(temperature=0, max_tokens=n,
                                 stop_token_ids=[0], detokenize=False) for n in bounds], use_tqdm=False)
        samples = engine.generate(prompts, [SamplingParams(n=8, temperature=1, top_p=1, top_k=-1,
                                  max_tokens=n, seed=42+row['profile_index'], stop_token_ids=[0],
                                  detokenize=False) for row, n in zip(group, bounds, strict=True)], use_tqdm=False)
        results = [dict(example_id=row['example_id'], greedy=decode(g.outputs[0]),
                        samples=[decode(sample) for sample in s.outputs])
                   for row, g, s in zip(group, greedy, samples, strict=True)]
        write_json(path, results)
        volume.commit()
        count += len(results)
        print(f'{source}: {count}/{len(panel)} groups generated', flush=True)
    return count
