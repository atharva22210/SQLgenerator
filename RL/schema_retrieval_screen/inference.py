"""Read-only two-replica inference with durable per-arm artifacts."""
import json
import os
import modal
from SFT.sequential_behavioral_forgetting.inference import image
from RL.baseline_goldilocks.common import RUN, TOKENIZER, volume, write_json
from .schema import OUT

app=modal.App('sqlgen-oracle-rag-screen-inference')
image=image.add_local_python_source('RL')


@app.function(image=image,gpu='A10',cpu=4,memory=16384,volumes={'/vol':volume},timeout=300,max_containers=2,scaledown_window=2)
def generate(shard):
    from vllm import LLM,SamplingParams
    from tokenizers import Tokenizer
    volume.reload();panel=json.loads((OUT/'panel.json').read_text())
    cfg=json.loads((RUN/'model/config.json').read_text())
    if cfg['head_dim'] not in (32,64,96,128,160,192,224,256):os.environ['VLLM_ATTENTION_BACKEND']='FLEX_ATTENTION'
    engine=LLM(model=str(RUN/'model'),skip_tokenizer_init=True,dtype='bfloat16',
        max_model_len=4096,max_num_seqs=64,block_size=16,num_gpu_blocks_override=4096,
        max_num_batched_tokens=4096,gpu_memory_utilization=.5,enforce_eager=True,
        enable_prefix_caching=False,enable_chunked_prefill=True,seed=42,generation_config='vllm')
    tokenizer=Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    for arm in (['oracle','unqualified_full'] if shard==0 else ['rag']):
        dest=OUT/(arm+'-generations.json')
        if dest.exists():continue
        prompts=[r[arm+'_prompt_ids'] for r in panel]
        params=[SamplingParams(temperature=0,max_tokens=min(1536,4096-len(p)),
                              stop_token_ids=[0],detokenize=False) for p in prompts]
        result=engine.generate([dict(prompt_token_ids=p) for p in prompts],params,use_tqdm=False)
        rows=[]
        for row,r in zip(panel,result,strict=True):
            sample=r.outputs[0];ids=list(sample.token_ids)
            rows.append(dict(id=row['id'],arm=arm,token_ids=ids,finish_reason=sample.finish_reason,
                response=tokenizer.decode(ids[:-1] if ids and ids[-1]==0 else ids,skip_special_tokens=False)))
        write_json(dest,rows);volume.commit();print(f'{arm}: saved {len(rows)} greedy outputs',flush=True)
    return shard
