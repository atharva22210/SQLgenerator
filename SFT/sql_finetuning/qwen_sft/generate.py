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
    indices_path=out/'parity-indices.json'
    indices=json.loads(indices_path.read_text()) if indices_path.exists() else [0,1343,2316,3061]
    actual=decode([prompts[j] for j in indices],4)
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
