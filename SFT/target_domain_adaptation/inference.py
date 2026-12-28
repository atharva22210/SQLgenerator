"""Two independent vLLM replicas; the trained tiny model needs no tensor parallelism."""
import json
import os
import time
import modal
from SFT.sequential_behavioral_forgetting.inference import image as base_image
from .common import RUN, TOKENIZER, volume, write

app=modal.App('sqlgen-sft2-inference')
image=base_image.add_local_python_source('SFT.target_domain_adaptation')


@app.function(image=image,gpu='A10',cpu=4,memory=16384,timeout=1500,max_containers=2,
              scaledown_window=2,volumes={'/vol':volume})
def generate(epoch:int,phase:str,shard:int,deadline:float):
    """Generate saved groups, resuming completed batches without resampling.

    eval uses greedy219 validation and128 archived prompts, plus eight samples
    per validation prompt after adaptation. profile uses64 GRPO-exclusive
    prompts x8. Baseline sampled validation is reused from compatible artifacts.
    """
    from vllm import LLM,SamplingParams
    from tokenizers import Tokenizer
    from SFT.sequential_behavioral_forgetting.parity import matched_reference
    import logging
    logging.getLogger('vllm.inputs.preprocess').setLevel(logging.ERROR)
    volume.reload();started=time.time();directory=RUN/f'evaluation-{epoch}'
    out=directory/phase/f'shard-{shard}';out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():return json.loads((out/'summary.json').read_text())
    config=json.loads((directory/'model/config.json').read_text())
    if config['head_dim'] not in (32,64,96,128,160,192,224,256):os.environ['VLLM_ATTENTION_BACKEND']='FLEX_ATTENTION'
    engine=LLM(model=str(directory/'model'),skip_tokenizer_init=True,dtype='bfloat16',
        max_model_len=config['max_position_embeddings'],max_num_seqs=64,block_size=16,
        num_gpu_blocks_override=4096,max_num_batched_tokens=4096,gpu_memory_utilization=.5,
        enforce_eager=True,enable_prefix_caching=True,enable_chunked_prefill=True,seed=42+shard,generation_config='vllm')
    parity=json.loads((directory/'parity.json').read_text())
    actual=engine.generate([dict(prompt_token_ids=p) for p in parity['prompts']],
        SamplingParams(temperature=0,max_tokens=4,ignore_eos=True,detokenize=False),use_tqdm=False)
    matched=matched_reference([list(r.outputs[0].token_ids) for r in actual],parity['fp32'],parity['bf16'])
    write(out/'parity.json',dict(passed=True,matched_reference=matched))
    tokenizer=Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    panel=json.loads((RUN/(phase+'-panel.json')).read_text())
    if phase=='eval' and epoch==0:panel=[p for p in panel if p['arm']!='sampled']
    selected=panel[shard::2]
    for start in range(0,len(selected),16):
        path=out/f'batch-{start:04d}.json'
        if path.exists():continue
        if time.time()>deadline-45:raise TimeoutError('SFT-2 generation deadline')
        chunk=selected[start:start+16]
        options=[SamplingParams(n=row['n'],temperature=row['temperature'],top_p=1.,top_k=-1,
            seed=row['seed'],max_tokens=min(1536,config['max_position_embeddings']-len(row['prompt_ids'])),
            stop_token_ids=[0],detokenize=False) for row in chunk]
        before=time.perf_counter()
        results=engine.generate([dict(prompt_token_ids=r['prompt_ids']) for r in chunk],options,use_tqdm=False)
        seconds=time.perf_counter()-before;groups=[]
        for row,result in zip(chunk,results,strict=True):
            samples=[]
            for i,sample in enumerate(result.outputs):
                ids=list(sample.token_ids);body=ids[:-1] if ids and ids[-1]==0 else ids
                samples.append(dict(rollout_id=row['group_id']+f':{i}',token_ids=ids,
                    response=tokenizer.decode(body,skip_special_tokens=False),
                    finish_reason=sample.finish_reason,stop_reason=sample.stop_reason,
                    truncated=sample.finish_reason=='length'))
            if len(samples)!=row['n']:raise ValueError('Missing independent rollouts')
            groups.append(dict(row,rollouts=samples))
        write(path,dict(groups=groups,generation_seconds=seconds,
                       generated_tokens=sum(len(s['token_ids']) for g in groups for s in g['rollouts']),
                       cached_prompt_tokens=[getattr(r,'num_cached_tokens',None) for r in results]))
        volume.commit();print(f'SFT-2 epoch{epoch} {phase} shard{shard}: {min(start+16,len(selected))}/{len(selected)}',flush=True)
    result=dict(epoch=epoch,phase=phase,shard=shard,groups=len(selected),gpu='A10',
                started_at=started,finished_at=time.time(),gpu_seconds=time.time()-started)
    write(out/'summary.json',result);volume.commit();return result
