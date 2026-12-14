"""Compatible dense-weight interpolation; never average adapter factors."""
import json
import os
from pathlib import Path
import modal
from SFT.sql_finetuning.qwen_sft import train

app = modal.App('sqlgen-forgetting-weight-merging')


def weighted_weights(states, weights):
    """Return a weighted native state after exact architecture/key/shape checks."""
    if len(states)!=len(weights) or not states or abs(sum(weights)-1)>1e-9:
        raise ValueError('Expected matching checkpoints and weights summing to one')
    config = states[0]['model_config']
    keys = states[0]['model'].keys()
    for state in states:
        if state['model_config']!=config or state['model'].keys()!=keys:
            raise ValueError('Cannot merge different architectures or parameter keys')
        if any(state['model'][key].shape!=states[0]['model'][key].shape for key in keys):
            raise ValueError('Cannot merge different parameter shapes')
    return {key:sum(state['model'][key].float()*weight for state,weight in zip(states,weights,strict=True))
            for key in keys}


@app.function(image=train.image, volumes={'/vol':train.volume}, memory=8192, cpu=2, timeout=1800)
def merge(attempt: str, sources: list[str], weights: list[float]):
    """Save an inference-only native checkpoint with explicit merge provenance."""
    import torch
    train.volume.reload()
    out = Path('/vol/sft/runs')/attempt
    out.mkdir(parents=True,exist_ok=True)
    path = out/'latest.pt'
    recipe = dict(sources=sources, weights=weights, additional_training_tokens=0)
    if path.exists():
        if json.loads((out/'merge.json').read_text()) != recipe:
            raise ValueError('Existing merge recipe differs')
        return str(path)
    states = [torch.load(p,map_location='cpu',weights_only=True,mmap=True) for p in sources]
    model = weighted_weights(states,weights)
    temporary = out/'writing.pt'
    torch.save(dict(model=model, model_config=states[0]['model_config'], run_id=attempt,
                    tokens=8_000_000, merge=recipe),temporary)
    os.replace(temporary,path)
    (out/'merge.json').write_text(json.dumps(recipe,indent=2))
    train.volume.commit()
    return str(path)
