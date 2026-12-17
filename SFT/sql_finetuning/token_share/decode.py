"""GPU-only frozen-panel decoding, isolated from the training/MySQL runtime."""
import hashlib
import json
from pathlib import Path

import modal
from SFT.sequential_behavioral_forgetting.inference import image as inference_image

app = modal.App('sqlgen-token-share-decode')
volume = modal.Volume.from_name('sqlgen-sft-data')
gpu_image = inference_image.add_local_python_source('SFT.sql_finetuning.token_share')


def sampled_panel_indices(fixtures):
    """Select the already frozen 576 question pairs, without viewing outcomes.

    Each question has its original length-bin prompt plus a zero-thinking prompt.
    Reusing that panel makes sampled pass@1/pass@4 directly comparable to greedy
    accuracy on the same prompts. Full-panel greedy accuracy is also reported.
    """
    ids = {str(r['source_id']) for r in fixtures if r['budget']=='zero'}
    selected = [i for i,r in enumerate(fixtures) if str(r['source_id']) in ids]
    if len(ids) != 576 or len(selected) != 1152:
        raise ValueError('Expected 576 complete original/zero question pairs')
    return selected


@app.function(image=gpu_image, gpu='A10', volumes={'/vol':volume}, memory=16384,
              timeout=14400, max_containers=1, scaledown_window=2)
def generate(attempt: str, smoke: bool = False, baseline: bool = False):
    """Decode full-panel greedy plus paired-panel n=4 at temperature .8/top-p .95.

    Freeze per-batch seeds and save every raw token sequence and stop reason.
    Native/export greedy parity is checked before measurements. A smoke uses
    eight prompts and writes separate files, never a partial full-panel report.
    """
    import os
    import logging
    from vllm import LLM, SamplingParams
    from SFT.sequential_behavioral_forgetting.parity import matched_reference
    logging.getLogger('vllm.inputs.preprocess').setLevel(logging.ERROR)
    volume.reload()
    root = Path('/vol/sft/evaluations')/attempt
    out = root/('pass4-smoke' if smoke else 'pass4')
    if baseline:
        if smoke:
            raise ValueError('Baseline engine check uses the complete greedy panel')
        root = Path('/vol/sft/evaluations/qwen-c200-zero-8m-val-576-v2')
        out = root/'matched-vllm-token-share-v1'
    out.mkdir(exist_ok=True)
    prompts = json.loads((root/'prompts.json').read_text())
    fixtures = json.loads((root/'fixtures.json').read_text())
    selected = set() if baseline else set(sampled_panel_indices(fixtures))
    indices = list(range(len(prompts)))
    if smoke:
        indices = sorted(i for b in ('zero','low','medium','high')
                         for i in [j for j in sorted(selected) if fixtures[j]['budget']==b][:2])
    config = json.loads((root/'model/config.json').read_text())
    if config['head_dim'] not in (32,64,96,128,160,192,224,256):
        os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    engine = LLM(model=str(root/'model'), skip_tokenizer_init=True, dtype='bfloat16',
        max_model_len=config['max_position_embeddings'], max_num_seqs=64, block_size=16,
        num_gpu_blocks_override=4096, max_num_batched_tokens=4096, gpu_memory_utilization=.5,
        enforce_eager=True, enable_prefix_caching=False, seed=42, generation_config='vllm')
    parity_path = root/'parity-indices.json'
    parity_indices = json.loads(parity_path.read_text()) if parity_path.exists() else [0,1343,2316,3061]
    parity = engine.generate([dict(prompt_token_ids=prompts[i]) for i in parity_indices],
        SamplingParams(temperature=0,max_tokens=4,ignore_eos=True,detokenize=False),use_tqdm=False)
    actual = [list(r.outputs[0].token_ids) for r in parity]
    bf16_path = root/'parity-bfloat16.json'
    matched = matched_reference(actual,json.loads((root/'parity.json').read_text()),
                                json.loads(bf16_path.read_text()) if bf16_path.exists() else None)
    metadata = dict(attempt=attempt, smoke=smoke, indices=indices, samples_per_prompt=0 if baseline else 4,
                    temperature=0 if baseline else .8, top_p=1. if baseline else .95, seed=42, max_new_tokens=1536,
                    prompts_sha256=hashlib.sha256((root/'prompts.json').read_bytes()).hexdigest(),
                    fixtures_sha256=hashlib.sha256((root/'fixtures.json').read_bytes()).hexdigest(),
                    model_sha256=hashlib.sha256((root/'model/model.safetensors').read_bytes()).hexdigest(),
                    parity_reference=matched, sampled_indices=sorted(selected.intersection(indices)))
    if baseline:
        metadata['baseline'] = True
    metadata_path = out/'config.json'
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError('Saved decoding configuration differs')
    metadata_path.write_text(json.dumps(metadata))
    def tokens(output):
        return dict(ids=list(output.token_ids),finish_reason=output.finish_reason,stop_reason=output.stop_reason)
    for start in range(0,len(indices),32):
        batch = indices[start:start+32]
        path = out/f'batch-{start:05d}.json'
        if path.exists():
            continue
        greedy = engine.generate([dict(prompt_token_ids=prompts[i]) for i in batch],
            SamplingParams(temperature=0,max_tokens=1536,stop_token_ids=[0],detokenize=False),use_tqdm=False)
        sampled_indices = [i for i in batch if i in selected]
        sampled = engine.generate([dict(prompt_token_ids=prompts[i]) for i in sampled_indices],
            SamplingParams(n=4,temperature=.8,top_p=.95,seed=42+start,max_tokens=1536,
                           stop_token_ids=[0],detokenize=False),use_tqdm=False) if sampled_indices else []
        by_index = {i:[tokens(v) for v in r.outputs] for i,r in zip(sampled_indices,sampled,strict=True)}
        rows = [dict(index=i,greedy=tokens(r.outputs[0]),samples=by_index.get(i,[])) for i,r in zip(batch,greedy,strict=True)]
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(rows))
        temporary.replace(path)
        volume.commit()
        print(f'Decoded {min(start+32,len(indices))}/{len(indices)} prompts',flush=True)
    return str(out)
