"""CPU-only native export and fixed inference-panel construction."""
from collections import Counter
import json
import random
import time
import modal
from SFT.sql_finetuning.qwen_sft.export import image as base_image
from .common import RUN,CHECKPOINT,volume,write,digest

app=modal.App('sqlgen-sft2-export')
image=base_image.add_local_python_source('SFT','RL')


@app.function(image=image,volumes={'/vol':volume},cpu=4,memory=12288,timeout=600,scaledown_window=2)
def export(epoch:int):
    """Export a frozen checkpoint and verify native FP32/BF16 greedy prefixes."""
    import torch
    from safetensors.torch import save_file
    from model.transformer_35m import Transformer,TransformerConfig
    from SFT.sql_finetuning.qwen_sft.export import native_hf_weights
    volume.reload();torch.set_num_threads(4)
    directory=RUN/f'evaluation-{epoch}'
    checkpoint=CHECKPOINT if epoch==0 else RUN/f'epoch-{epoch}'/'checkpoint.pt'
    if (directory/'export.json').exists():
        old=json.loads((directory/'export.json').read_text())
        if old['checkpoint_sha256']!=digest(checkpoint):raise ValueError('Evaluation checkpoint changed')
        return old
    archived=json.loads((RUN/'archived-panel.json').read_text())
    validation=json.loads((RUN/'validation.json').read_text())
    if not (RUN/'eval-panel.json').exists():
        panel=[]
        for arm,n,temp in [('greedy',1,0.),('sampled',8,1.)]:
            for i,row in enumerate(validation):
                panel.append(dict(group_id=f'validation:{arm}:{i:04d}',example_id=row['example_id'],origin='target',
                    split='validation',difficulty=row['difficulty'],arm=arm,n=n,temperature=temp,seed=10042+i,
                    prompt_ids=row['prompt_ids'],budget='zero'))
        for i,row in enumerate(archived):
            panel.append(dict(group_id=f'archive:{i:04d}',example_id=f'archive:{i:04d}',origin='archive',
                archive_index=i,split='archive',arm='greedy',n=1,temperature=0.,seed=2042+i,
                prompt_ids=row['prompt_ids'],budget=row['budget']))
        write(RUN/'eval-panel.json',panel)
        grpo=json.loads((RUN/'grpo-exclusive.json').read_text());rng=random.Random(3042)
        chosen=[]
        for difficulty,n in [('easy',35),('medium',19),('hard',10)]:
            pool=sorted((r for r in grpo if r['difficulty']==difficulty),key=lambda r:r['example_id'])
            if len(pool)<n:raise ValueError('Too few GRPO-exclusive '+difficulty+' examples for fixed64 profile')
            chosen+=rng.sample(pool,n)
        profile=[dict(group_id=f'profile:{i:04d}',example_id=r['example_id'],origin='target',split='train',
            difficulty=r['difficulty'],arm='profile',n=8,temperature=1.,seed=3042+i,budget='zero',prompt_ids=r['prompt_ids'])
                 for i,r in enumerate(chosen)]
        write(RUN/'profile-panel.json',profile)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    c=TransformerConfig(**state['model_config']);model_dir=directory/'model';model_dir.mkdir(parents=True,exist_ok=True)
    config,weights=native_hf_weights(c,state['model']);write(model_dir/'config.json',config)
    save_file(weights,str(model_dir/'model.safetensors'))
    prompts=[archived[0]['prompt_ids']]
    model=Transformer(c).eval();model.load_state_dict(state['model']);parity=dict(prompts=prompts)
    for precision in ('fp32','bf16'):
        if precision=='bf16':
            for p in model.parameters():p.data=p.data.bfloat16()
        expected=[]
        with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16,enabled=precision=='bf16'):
            for prompt in prompts:
                ids=torch.tensor([prompt]);tokens=[]
                for _ in range(4):
                    logits,_=model(ids);token=int(logits[0,-1].argmax());tokens.append(token)
                    ids=torch.cat([ids,torch.tensor([[token]])],dim=1)
                expected.append(tokens)
        parity[precision]=expected
    write(directory/'parity.json',parity)
    result=dict(epoch=epoch,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
                eval_panel_sha256=digest(RUN/'eval-panel.json'),profile_panel_sha256=digest(RUN/'profile-panel.json'))
    write(directory/'export.json',result);volume.commit();return result
