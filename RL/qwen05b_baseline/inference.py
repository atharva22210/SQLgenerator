"""Stock Qwen inference with efficient KV caching; no model conversion/training."""
import json
import time
import modal
from SFT.sequential_behavioral_forgetting.inference import image as base_image
from .common import OUT,volume,cache,write
from .protocol import normalize_wrapper

app=modal.App('sqlgen-qwen05b-rl-inference')
image=base_image.add_local_python_source('RL.qwen05b_baseline','SFT.target_domain_adaptation')


@app.function(image=image,gpu='A10',cpu=4,memory=16384,timeout=1800,scaledown_window=2,
              volumes={'/vol':volume,'/cache':cache})
def generate():
    """Save sixteen-prompt blocks so interruption does not resample old groups."""
    return generate_panel(OUT)


def generate_panel(folder):
    """Run the prepared manifest and panel in a dedicated volume folder.

    Each folder owns its batch cache. Never share one across validation sets.
    """
    import logging
    from vllm import LLM,SamplingParams
    from transformers import AutoTokenizer
    logging.getLogger('vllm.inputs.preprocess').setLevel(logging.ERROR)
    volume.reload();cache.reload();started=time.time()
    if (folder/'generation.json').exists():return json.loads((folder/'generation.json').read_text())
    manifest=json.loads((folder/'manifest.json').read_text());panel=json.loads((folder/'panel.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(manifest['model_path'],local_files_only=True)
    engine=LLM(model=manifest['model_path'],skip_tokenizer_init=True,dtype='bfloat16',max_model_len=4096,
        max_num_seqs=64,block_size=16,num_gpu_blocks_override=4096,max_num_batched_tokens=4096,
        gpu_memory_utilization=.5,enforce_eager=True,enable_prefix_caching=True,enable_chunked_prefill=True,
        seed=42,generation_config='vllm')
    for offset in range(0,len(panel),16):
        path=folder/'generation'/f'batch-{offset:04d}.json'
        if path.exists():continue
        rows=panel[offset:offset+16]
        settings=[SamplingParams(n=r['n'],temperature=r['temperature'],top_p=1.,top_k=-1,seed=r['seed'],
            max_tokens=r['max_new_tokens'],stop_token_ids=manifest['eos_token_ids'],detokenize=False) for r in rows]
        before=time.perf_counter()
        results=engine.generate([dict(prompt_token_ids=r['prompt_ids']) for r in rows],settings,use_tqdm=False)
        seconds=time.perf_counter()-before;groups=[]
        for row,result in zip(rows,results,strict=True):
            samples=[]
            for index,sample in enumerate(result.outputs):
                ids=list(sample.token_ids);body=ids[:-1] if ids and ids[-1] in manifest['eos_token_ids'] else ids
                text=tokenizer.decode(body,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                samples.append(dict(rollout_id=row['group_id']+f':{index}',token_ids=ids,response=text,
                    normalized_response=normalize_wrapper(text),finish_reason=sample.finish_reason,
                    stop_reason=sample.stop_reason,truncated=sample.finish_reason=='length'))
            if len(samples)!=row['n']:raise ValueError('Wrong number of rollouts')
            groups.append(dict(row,rollouts=samples))
        write(path,dict(groups=groups,generation_seconds=seconds,
            generated_tokens=sum(len(s['token_ids']) for g in groups for s in g['rollouts']),
            cached_prompt_tokens=[getattr(r,'num_cached_tokens',None) for r in results]))
        volume.commit();print(f'Qwen0.5B: {min(offset+16,len(panel))}/{len(panel)} groups',flush=True)
    result=dict(gpu='A10',gpu_seconds=time.time()-started,started_at=started,finished_at=time.time(),groups=len(panel))
    write(folder/'generation.json',result);volume.commit();return result
