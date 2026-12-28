"""Eight independent student samples per accepted zero-thinking prompt."""
import json
import os
from pathlib import Path
import time
import modal
from SFT.sequential_behavioral_forgetting.inference import image
from RL.baseline_goldilocks.common import RUN,TOKENIZER,volume

app=modal.App('sqlgen-gretel-final-profile')
image=image.add_local_python_source('RL')
ROOT=Path('/vol/rl_data/gretel-rl-20261228-v1')


@app.function(image=image,gpu='A10',cpu=4,memory=16384,volumes={'/vol':volume},
              timeout=240,max_containers=2,scaledown_window=2)
def generate(phase,shard,deadline_epoch):
    """One replica owns32 prompts; native token0 is the only stopping token."""
    from vllm import LLM,SamplingParams
    from tokenizers import Tokenizer
    volume.reload();out=ROOT/'profiles'/phase;dest=out/f'generations-{shard}.json'
    if dest.exists():return json.loads(dest.read_text())
    panel=json.loads((out/'panel.json').read_text())[shard::2]
    if time.time()>deadline_epoch-80:raise TimeoutError('Insufficient profiling time')
    started=time.time();cfg=json.loads((RUN/'model/config.json').read_text())
    if cfg['head_dim'] not in (32,64,96,128,160,192,224,256):os.environ['VLLM_ATTENTION_BACKEND']='FLEX_ATTENTION'
    engine=LLM(model=str(RUN/'model'),skip_tokenizer_init=True,dtype='bfloat16',max_model_len=4096,
        max_num_seqs=64,block_size=16,num_gpu_blocks_override=4096,max_num_batched_tokens=4096,
        gpu_memory_utilization=.5,enforce_eager=True,enable_prefix_caching=False,
        enable_chunked_prefill=True,seed=42+shard,generation_config='vllm')
    tokenizer=Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'));groups=[]
    # Small durable blocks preserve completed outputs if the deadline stops a shard.
    for start in range(0,len(panel),8):
        if time.time()>deadline_epoch-25:break
        batch=panel[start:start+8]
        options=[SamplingParams(n=8,temperature=1.,top_p=1.,top_k=-1,seed=42+int(r['profile_index']),
            max_tokens=min(1536,4096-len(r['prompt_ids'])),stop_token_ids=[0],detokenize=False) for r in batch]
        outputs=engine.generate([dict(prompt_token_ids=r['prompt_ids']) for r in batch],options,use_tqdm=False)
        for row,result in zip(batch,outputs,strict=True):
            rollouts=[]
            for j,sample in enumerate(result.outputs):
                ids=list(sample.token_ids)
                rollouts.append(dict(rollout_id=f'{phase}-{row["profile_index"]}-{j}',token_ids=ids,
                    response=tokenizer.decode(ids[:-1] if ids and ids[-1]==0 else ids,skip_special_tokens=False),
                    finish_reason=sample.finish_reason,truncated=sample.finish_reason=='length'))
            groups.append(dict(example_id=row['example_id'],difficulty=row['difficulty'],rollouts=rollouts))
        (out/f'partial-{shard}.json').write_text(json.dumps(groups));volume.commit()
    result=dict(groups=groups,gpu='A10',gpu_seconds=time.time()-started,generated_tokens=sum(len(r['token_ids']) for g in groups for r in g['rollouts']))
    dest.write_text(json.dumps(result));volume.commit();return result
