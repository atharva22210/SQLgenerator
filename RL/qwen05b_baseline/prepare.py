"""Cache public pinned weights on CPU and freeze existing evaluation inputs."""
import json
import time
import modal
from SFT.sql_finetuning.qwen_sft.export import image as base_image
from .common import OUT,SFT2,TOKENIZER,MODEL,REVISION,CACHE,SYSTEM,volume,cache,write,digest
from .protocol import recover_user

app=modal.App('sqlgen-qwen05b-rl-prepare')
image=base_image.add_local_python_source('RL','SFT')


@app.function(image=image,volumes={'/vol':volume,'/cache':cache},cpu=2,memory=8192,timeout=600,scaledown_window=2)
def prepare():
    """Bind exact validation/profile populations and native-tokenizer prompt IDs."""
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    started=time.time();volume.reload();cache.reload()
    source_manifest=json.loads((SFT2/'manifest.json').read_text())
    if (OUT/'manifest.json').exists():
        old=json.loads((OUT/'manifest.json').read_text())
        if old['sft2_manifest_sha256']!=digest(SFT2/'manifest.json') or old['panel_sha256']!=digest(OUT/'panel.json'):
            raise ValueError('Frozen baseline inputs changed')
        return old
    path=snapshot_download(MODEL,revision=REVISION,cache_dir=CACHE,
        allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])
    cache.commit()
    qwen=AutoTokenizer.from_pretrained(path,local_files_only=True)
    native=Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    panels={name:json.loads((SFT2/(name+'-panel.json')).read_text()) for name in ('eval','profile')}
    selected=[r for r in panels['eval'] if r['origin']=='target']+panels['profile']
    panel=[];context_issues=[]
    for row in selected:
        user=recover_user(native.decode(row['prompt_ids'],skip_special_tokens=False))
        ids=qwen.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=user)],
                                     tokenize=True,add_generation_prompt=True)
        available=4096-len(ids)
        if available<64:context_issues.append(dict(group_id=row['group_id'],prompt_tokens=len(ids),available=available))
        panel.append(dict(row,native50m_prompt_ids=row['prompt_ids'],prompt_ids=ids,user_text=user,
                          max_new_tokens=min(1536,available)))
    if context_issues:raise ValueError('Qwen context guards fail for existing panel: '+str(context_issues[:5]))
    if len(panel)!=502 or len({r['group_id'] for r in panel})!=502:raise ValueError('Expected219 greedy+219 sampled+64 profile groups')
    OUT.mkdir(parents=True,exist_ok=True);write(OUT/'panel.json',panel)
    config=json.loads((__import__('pathlib').Path(path)/'config.json').read_text())
    generation_path=__import__('pathlib').Path(path)/'generation_config.json'
    generation=json.loads(generation_path.read_text()) if generation_path.exists() else {}
    eos=generation.get('eos_token_id',config.get('eos_token_id',qwen.eos_token_id))
    eos=[eos] if isinstance(eos,int) else list(eos)
    if qwen.eos_token_id not in eos:eos.append(qwen.eos_token_id)
    result=dict(model=MODEL,revision=REVISION,model_path=path,system=SYSTEM,panel_sha256=digest(OUT/'panel.json'),
        sft2_manifest_sha256=digest(SFT2/'manifest.json'),dataset_sha256=source_manifest['dataset_sha256'],
        source_panel_sha256={name:digest(SFT2/(name+'-panel.json')) for name in panels},
        tokenizer_sha256=digest(__import__('pathlib').Path(path)/'tokenizer.json'),eos_token_ids=eos,
        model_config_sha256=digest(__import__('pathlib').Path(path)/'config.json'),
        counts=dict(validation_prompts=219,validation_sampled_groups=219,grpo_profile_prompts=64,total_rollouts=2483),
        settings=dict(max_model_len=4096,max_new_tokens=1536,n_sampled=8,sampled_temperature=1.,greedy_temperature=0.,
                      top_p=1.,top_k=-1,max_num_seqs=64,gpu='A10:1',training=False),
        prompt_token_range=[min(len(r['prompt_ids']) for r in panel),max(len(r['prompt_ids']) for r in panel)],
        prepare_seconds=time.time()-started)
    write(OUT/'manifest.json',result);volume.commit();print(json.dumps(result,indent=2),flush=True);return result
