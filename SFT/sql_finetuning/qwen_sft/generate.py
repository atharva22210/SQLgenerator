import json
from pathlib import Path
import modal
app = modal.App('sqlgen-qwen-val-engine')
volume=modal.Volume.from_name('sqlgen-sft-data')

engine_image=modal.Image.debian_slim(python_version='3.12').uv_pip_install('torch==2.8.0','transformers==4.55.4')
@app.function(image=engine_image,gpu='A10',volumes={'/vol':volume},timeout=14400)
def generate(attempt: str):
    import torch
    from transformers import AutoModelForCausalLM
    out = Path('/vol/sft/evaluations') / attempt
    export = out / 'model'
    prompts=json.loads((out/'prompts.json').read_text())
    model=AutoModelForCausalLM.from_pretrained(export,torch_dtype=torch.bfloat16).cuda().eval()
    @torch.inference_mode()
    def decode(rows,limit):
        width=max(map(len,rows))
        ids=torch.tensor([[1]*(width-len(r))+r for r in rows],device='cuda')
        mask=torch.tensor([[0]*(width-len(r))+[1]*len(r) for r in rows],device='cuda')
        result=model.generate(input_ids=ids,attention_mask=mask,use_cache=True,do_sample=False,
                              max_new_tokens=limit,eos_token_id=0,pad_token_id=1)
        generated=result[:,width:].tolist()
        return [r[:r.index(0)+1] if 0 in r else r for r in generated]
    expected=json.loads((out/'parity.json').read_text())
    actual=decode([prompts[j] for j in [0,1343,2316,3061]],4)
    if actual!=expected:
        raise ValueError(f'Parity failed {actual}, {expected}')
    for start in range(0,len(prompts),256):
        path=out/f'tokens-{start}.json'
        if not path.exists():
            rows=[]
            for i in range(start,min(start+256,len(prompts)),32):
                rows.extend(decode(prompts[i:i+32],1536))
            path.write_text(json.dumps(rows))
            volume.commit()
        print(f'Generated {min(start+256,len(prompts))}/{len(prompts)}',flush=True)
    (out / "inference_engine.txt").write_text("Transformers 4.55.4\n")
    volume.commit()


vllm_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "vllm==0.11.0", "transformers==4.56.2"
)


@app.function(image=vllm_image, gpu="L4", volumes={"/vol": volume}, timeout=14400)
def generate_vllm(attempt: str):
    """Decode frozen IDs with vLLM after checking short native generations."""
    from vllm import LLM, SamplingParams

    out = Path("/vol/sft/evaluations") / attempt
    prompts = [
        {"prompt_token_ids": ids}
        for ids in json.loads((out / "prompts.json").read_text())
    ]
    engine = LLM(
        model=str(out / "model"), skip_tokenizer_init=True, dtype="bfloat16",
        enforce_eager=True, max_model_len=4096, max_num_seqs=64,
        gpu_memory_utilization=.35,
    )

    def decode(batch, limit):
        options = SamplingParams(
            temperature=0, max_tokens=limit, stop_token_ids=[0], detokenize=False,
        )
        return [
            list(result.outputs[0].token_ids)
            for result in engine.generate(batch, options, use_tqdm=False)
        ]

    expected = json.loads((out / "parity.json").read_text())
    actual = decode([prompts[index] for index in (0, 1343, 2316, 3061)], 4)
    if actual != expected:
        raise ValueError(f"Native/vLLM parity failed: {actual} versus {expected}")

    # Keep partial vLLM output separate so the fallback uses a single decoder.
    paths = []
    for start in range(0, len(prompts), 256):
        path = out / f"vllm-tokens-{start}.json"
        path.write_text(json.dumps(decode(prompts[start:start + 256], 1536)))
        paths.append((path, out / f"tokens-{start}.json"))
        print(f"Generated {min(start + 256, len(prompts))}/{len(prompts)}", flush=True)
        volume.commit()
    for source, target in paths:
        source.replace(target)
    (out / "inference_engine.txt").write_text("vLLM 0.11.0\n")
    volume.commit()
