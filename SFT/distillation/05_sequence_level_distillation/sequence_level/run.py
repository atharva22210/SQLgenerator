"""Explicit CPU prepare / GPU smoke / train / existing vLLM evaluation entrypoint."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import modal
from .config import Config
from SFT.distillation.off_policy_kd import train as shared
from SFT.distillation.off_policy_kd.config import validate_label,PANEL,BASELINE_EVAL
from SFT.sql_finetuning.qwen_sft import export
from SFT.sequential_behavioral_forgetting import inference,judgment

app=modal.App('sqlgen-sequence-level-distillation')
for module in (export,inference,judgment):app.include(module.app)
image=shared.image
volumes={'/vol':shared.volume,'/cache':shared.cache}
root=Path('/vol/sft/distillation/sequence_level')

@app.function(image=image,volumes=volumes,cpu=2,memory=4096,timeout=1800)
def prepare_sequence(label,settings):
    """Pin teacher cache and hash the unchanged student/data before GPU use."""
    from huggingface_hub import snapshot_download
    from SFT.distillation.off_policy_kd.filtering import selected_high_ids
    from SFT.distillation.off_policy_kd.config import HIGH_FILTER
    from .train import teacher_prompt,SQL_BUDGET_SHARES
    validate_label(label);config=Config(**settings);shared.volume.reload()
    snapshot_download(config.teacher,revision=config.teacher_revision,cache_dir='/cache/huggingface/hub',
        allow_patterns=['*.safetensors','*.json','*.txt','*.jinja'])
    _,audit=selected_high_ids(HIGH_FILTER)
    # Hash the actual prompt implementation and text instructions, not just
    # a version label; both arms receive identical semantic user inputs.
    import inspect
    from SFT.distillation.qwen_off_policy_forward_kl.teacher_prompt import COMMON_SYSTEM,SCHEMA_QUESTION,DEMO_QUERY,common_teacher_messages
    from SFT.distillation.off_policy_kd.data import TEACHER_SYSTEM
    identity=dict(settings=settings,initializer_sha256=shared.digest(config.initializer),
        sql_manifest_sha256=shared.digest(shared.shared.SQL/'manifest.json'),
        other_manifest_sha256=shared.digest(shared.shared.ROOT/'manifest.json'),high_filter=audit,
        teacher_prompt_sha256=hashlib.sha256((inspect.getsource(teacher_prompt)+inspect.getsource(common_teacher_messages)+COMMON_SYSTEM+SCHEMA_QUESTION+DEMO_QUERY+TEACHER_SYSTEM).encode()).hexdigest(),
        method='sequence-text-mass-v1',mixture='95% SQL / 5% abstention by prompt; SQL budgets 15/25/25/35%',
        sql_budget_shares=dict(zip(('zero','low','medium','high'),SQL_BUDGET_SHARES)),
        model_dtype='student FP32 weights with BF16 autocast; teacher BF16',
        optimizer='AdamW, betas=(0.9,0.95), peak LR 2e-5')
    directory=root/label;directory.mkdir(parents=True,exist_ok=True);path=directory/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('Run identity changed; use a new label')
    path.write_text(json.dumps(identity,indent=2));shared.cache.commit();shared.volume.commit();return identity

@app.function(image=image,gpu='L40S',volumes=volumes,cpu=4,memory=24576,timeout=86400,max_containers=1,scaledown_window=2)
def train(label,identity,stop_tokens:int=0):
    """One GPU, frozen teacher. No paid launch occurs just by importing code."""
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from model.transformer_35m import Transformer,TransformerConfig
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    from .paths import VocabularyIndex
    from .train import train_local,PromptSampler
    config=Config(**identity['settings']);shared.volume.reload();shared.cache.reload()
    if json.loads((root/label/'manifest.json').read_text())!=identity:raise ValueError('Missing prepared identity')
    for path,key in [(config.initializer,'initializer_sha256'),(shared.shared.SQL/'manifest.json','sql_manifest_sha256'),(shared.shared.ROOT/'manifest.json','other_manifest_sha256')]:
        if shared.digest(path)!=identity[key]:raise ValueError('Prepared artifacts changed')
    from SFT.distillation.off_policy_kd.filtering import selected_high_ids
    from SFT.distillation.off_policy_kd.config import HIGH_FILTER
    if selected_high_ids(HIGH_FILTER)[1]!=identity['high_filter']:raise ValueError('Prepared high audit changed')
    sampler=PromptSampler()  # volume reloads must precede any mmap checkpoint.
    torch.manual_seed(config.seed)
    state=torch.load(config.initializer,map_location='cpu',weights_only=True,mmap=True)
    student=Transformer(TransformerConfig(**state['model_config']));student.load_state_dict(state['model']);del state
    student.cuda().eval()
    tokenizer=load_tokenizer(shared.shared.ROOT.parent/'tokenizer')
    teacher_tokenizer=AutoTokenizer.from_pretrained(config.teacher,revision=config.teacher_revision,
        cache_dir='/cache/huggingface/hub',local_files_only=True)
    teacher=AutoModelForCausalLM.from_pretrained(config.teacher,revision=config.teacher_revision,
        cache_dir='/cache/huggingface/hub',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    teacher.requires_grad_(False)
    sindex=VocabularyIndex(tokenizer,tokenizer.eos_token_id);tindex=VocabularyIndex(teacher_tokenizer,teacher_tokenizer.eos_token_id)
    directory=Path('/vol/sft/runs')/('sequence-'+label)
    return train_local(config,identity,directory,student,teacher,sindex,tindex,sampler,shared.volume.commit,stop_tokens)

@app.local_entrypoint()
def run(label:str,direction:str='reverse',mode:str='A',action:str='prepare',updates:int=100,num_paths:int=1,
        beam_width:int=1,rollouts_per_prompt:int=1,prompts_per_update:int=4,max_new_tokens:int=512,
        loo_baseline:bool=False,reward_clip:float=0.,normalize_rewards:bool=False,auxiliary_sft_weight:float=0.,
        total_tokens:int=0,stop_tokens:int=0,resume_from:str=''):
    """Prepare caches first; smoke uses its own label and two optimizer updates.

    Evaluation reuses the native exporter, vLLM and populated MySQL fixtures.
    It does not claim independent OOD results unless an OOD panel is provided.
    """
    validate_label(label)
    if action not in ('prepare','smoke','train','evaluate','screen'):raise ValueError('Unknown action')
    config=Config(direction=direction,mode=mode,num_paths=num_paths,updates=2 if action=='smoke' else updates,
        beam_width=beam_width,rollouts_per_prompt=rollouts_per_prompt,prompts_per_update=prompts_per_update,
        max_new_tokens=max_new_tokens,loo_baseline=loo_baseline,reward_clip=reward_clip or None,
        normalize_rewards=normalize_rewards,auxiliary_sft_weight=auxiliary_sft_weight,total_tokens=total_tokens)
    if action=='smoke':label+='-smoke'
    if action=='evaluate':
        result=evaluate_sequence(label,direction,mode,config.initializer)
    elif action=='screen':
        if not total_tokens or not stop_tokens:raise ValueError('Screen requires full and stop token budgets')
        result=screen_sequence.remote(label,asdict(config),stop_tokens,resume_from)
    else:
        identity=prepare_sequence.remote(label,asdict(config))
        if resume_from:migrate_cap.remote(resume_from,label,identity)
        result=identity if action=='prepare' else train.remote(label,identity,stop_tokens)
    print(json.dumps(result,indent=2))

from SFT.distillation.off_policy_kd import pass4
app.include(pass4.app)

@app.function(image=image,volumes=volumes,cpu=1,memory=2048,timeout=300)
def read_checkpoint_metadata(label,direction,mode):
    import torch
    shared.volume.reload()
    state=torch.load('/vol/sft/runs/sequence-'+label+'/latest.pt',map_location='cpu',weights_only=True,mmap=True)
    if state['identity']['settings']['direction']!=direction or state['identity']['settings']['mode']!=mode:
        raise ValueError('Checkpoint arm differs from evaluation request')
    return dict(tokens=state['tokens'],update=state['update'])

@app.function(image=image,volumes=volumes,cpu=1,memory=2048,timeout=300)
def report(label,name):
    from .report import write_report
    shared.volume.reload()
    result=write_report(Path('/vol/sft/evaluations')/name,Path('/vol/sft/evaluations')/BASELINE_EVAL,root/label/'results'/name)
    shared.volume.commit();return result


def evaluate_sequence(label,direction,mode,initializer,trained=None):
    """Same frozen prompts, actual immutable token-stop weights, automatic scoring."""
    saved=trained or read_checkpoint_metadata.remote(label,direction,mode)
    attempt='sequence-'+label;name=f"{attempt}-tokens-{saved['source_input_tokens'] if trained else saved['tokens']}"
    tokens=saved['source_input_tokens'] if trained else saved['tokens']
    checkpoint=saved['checkpoint'] if trained else '/vol/sft/runs/'+attempt+'/latest.pt'
    export.prepare.remote('qwen-filtered-high-token-share-8m-20261215-v1',PANEL,8_000_000,BASELINE_EVAL,initializer)
    if not has_generations.remote(BASELINE_EVAL,False):inference.generate.remote(BASELINE_EVAL,False)
    judgment.judge.remote(BASELINE_EVAL,wandb_mode='disabled')
    export.prepare.remote(attempt,PANEL,tokens,name,checkpoint)
    if not has_generations.remote(name,True):inference.generate.remote(name,True)
    judgment.judge.remote(name,BASELINE_EVAL,tokens,wandb_mode='disabled')
    sampled=pass4.flatten_candidates.remote(name)
    judgment.judge.remote(sampled,stage_tokens=tokens,wandb_mode='disabled')
    return report.remote(label,name)

@app.function(image=image,cpu=.125,timeout=86400)
def screen_sequence(label,settings,stop_tokens,resume_from=''):
    """Durable train→evaluate screen; survives local CLI disconnection."""
    config=Config(**settings)
    if not 0<stop_tokens<=config.total_tokens:raise ValueError('Invalid review stop')
    identity=prepare_sequence.remote(label,settings)
    if resume_from:migrate_cap.remote(resume_from,label,identity)
    trained=train.remote(label,identity,stop_tokens)
    result=evaluate_sequence(label,config.direction,config.mode,config.initializer,trained)
    return dict(training=trained,evaluation=result)

@app.function(image=image,volumes=volumes,cpu=1,memory=2048,timeout=300)
def has_generations(name,with_pass4):
    """Avoid allocating vLLM GPU when the needed outputs are already durable."""
    shared.volume.reload();path=Path('/vol/sft/evaluations')/name
    if not (path/'vllm-parity.json').exists():return False
    panel=json.loads((path/'fixtures.json').read_text())
    for start in range(0,len(panel),256):
        p=path/f'generations-{start}.json'
        if not p.exists() or len(json.loads(p.read_text()))!=min(256,len(panel)-start):return False
    if with_pass4:
        if not (path/'pass4-sampling.json').exists():return False
        count=sum(r['kind']=='sql' for r in panel)
        for start in range(0,count,64):
            p=path/f'pass4-generations-{start}.json'
            if not p.exists() or len(json.loads(p.read_text()))!=min(64,count-start):return False
    return True

@app.function(image=image,volumes=volumes,cpu=2,memory=4096,timeout=1800)
def migrate_cap(source_label,label,identity):
    from .resume import migrate_output_cap
    validate_label(source_label);validate_label(label);shared.volume.reload()
    if json.loads((root/label/'manifest.json').read_text())!=identity:raise ValueError('Destination not prepared')
    directory=Path('/vol/sft/runs')
    evidence=migrate_output_cap(directory/('sequence-'+source_label),directory/('sequence-'+label),identity,shared.digest)
    shared.volume.commit();return evidence
