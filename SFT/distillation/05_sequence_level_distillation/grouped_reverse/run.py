"""Explicit prepare→frozen calibration→smoke→25-update pilot→existing evaluation."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import inspect
import json
import math
import modal
from .config import Config
from SFT.distillation.sequence_level.run import shared
from SFT.distillation.sequence_level.train import PromptSampler,teacher_prompt,SQL_BUDGET_SHARES
from SFT.distillation.off_policy_kd.config import PANEL,BASELINE_EVAL,validate_label,HIGH_FILTER
from SFT.sql_finetuning.qwen_sft import export
from SFT.sequential_behavioral_forgetting import inference,judgment
from SFT.distillation.off_policy_kd import pass4

app=modal.App('sqlgen-grouped-reverse-distillation')
for module in (export,inference,judgment,pass4):app.include(module.app)
image=shared.image
volumes={'/vol':shared.volume,'/cache':shared.cache}
ROOT=Path('/vol/sft/distillation/grouped_reverse')


def read(path):return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

@app.function(image=image,volumes=volumes,cpu=2,memory=4096,timeout=1800)
def prepare_grouped(label):
    """Pin original SFT and TRAIN manifests before spending GPU time."""
    import torch
    from huggingface_hub import snapshot_download
    from SFT.distillation.off_policy_kd.filtering import selected_high_ids
    from SFT.distillation.qwen_off_policy_forward_kl.teacher_prompt import COMMON_SYSTEM,SCHEMA_QUESTION,DEMO_QUERY,common_teacher_messages
    from SFT.distillation.off_policy_kd.data import TEACHER_SYSTEM
    from . import objective,rollouts,trainer,calibration
    validate_label(label);cfg=Config();shared.volume.reload()
    state=torch.load(cfg.initializer,map_location='cpu',weights_only=True,mmap=True)
    if state['run_id']!='qwen-filtered-high-token-share-8m-20261215-v1' or state['tokens']!=8_000_025:
        raise ValueError('Requires the unchanged original mixed-budget SFT checkpoint')
    del state
    snapshot_download(cfg.teacher,revision=cfg.teacher_revision,cache_dir='/cache/huggingface/hub',
        allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])
    _,audit=selected_high_ids(HIGH_FILTER)
    identity=dict(settings=asdict(cfg),initializer_sha256=shared.digest(cfg.initializer),
        sql_manifest_sha256=shared.digest(shared.shared.SQL/'manifest.json'),
        other_manifest_sha256=shared.digest(shared.shared.ROOT/'manifest.json'),high_filter=audit,
        teacher_prompt_sha256=hashlib.sha256((inspect.getsource(teacher_prompt)+inspect.getsource(common_teacher_messages)+COMMON_SYSTEM+SCHEMA_QUESTION+DEMO_QUERY+TEACHER_SYSTEM).encode()).hexdigest(),
        implementation_sha256=hashlib.sha256(''.join(inspect.getsource(m) for m in (objective,rollouts,trainer,calibration)).encode()).hexdigest(),
        sql_prompt_shares=dict(zip(('zero','low','medium','high'),SQL_BUDGET_SHARES)),abstention_prompt_share=.05,
        calibration='per thinking budget, completed original-SFT TRAIN draws, population std; frozen',
        method='grouped-calibrated-path-reverse-v1; no exact cross-tokenizer KL claim')
    path=ROOT/label/'manifest.json'
    if path.exists() and read(path)!=identity:
        previous=read(path);a=dict(previous);b=dict(identity)
        a.pop('implementation_sha256');b.pop('implementation_sha256')
        # Only a pre-calibration code fix may reuse original-SFT draws. Frozen
        # statistics or any learned checkpoint make protocol mutation illegal.
        learned=any((Path('/vol/sft/runs')/f'grouped-{label}-{phase}'/'latest.pt').exists() for phase in ('smoke','pilot'))
        if a!=b or (ROOT/label/'calibration/statistics.json').exists() or learned:
            raise ValueError('Frozen run identity differs; use a new label')
        save(ROOT/label/'manifest-before-calibration-fix.json',previous)
        save(ROOT/label/'calibration-code-fix.json',dict(
            reason='Use standard decoded text for teacher scoring; original sampled IDs unchanged',
            previous_implementation=previous['implementation_sha256'],new_implementation=identity['implementation_sha256'],
            frozen_statistics_existed=False,training_started=False))
    save(path,identity);shared.volume.commit();shared.cache.commit();return identity


def load_original(identity):
    """Every phase starts from original weights; only its own checkpoint may resume."""
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from model.transformer_35m import Transformer,TransformerConfig
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    from SFT.distillation.sequence_level.models import CausalScorer
    from SFT.distillation.sequence_level.paths import VocabularyIndex
    cfg=Config(**identity['settings']);shared.volume.reload();shared.cache.reload()
    for path,key in [(cfg.initializer,'initializer_sha256'),(shared.shared.SQL/'manifest.json','sql_manifest_sha256'),(shared.shared.ROOT/'manifest.json','other_manifest_sha256')]:
        if shared.digest(path)!=identity[key]:raise ValueError('Prepared source changed')
    sampler=PromptSampler()  # Finish its volume reload before opening checkpoint.
    torch.manual_seed(cfg.seed)
    state=torch.load(cfg.initializer,map_location='cpu',weights_only=True,mmap=True)
    model=Transformer(TransformerConfig(**state['model_config']));model.load_state_dict(state['model']);del state
    model.cuda().eval()
    st=load_tokenizer(shared.shared.ROOT.parent/'tokenizer')
    tt=AutoTokenizer.from_pretrained(cfg.teacher,revision=cfg.teacher_revision,cache_dir='/cache/huggingface/hub',local_files_only=True)
    tm=AutoModelForCausalLM.from_pretrained(cfg.teacher,revision=cfg.teacher_revision,
        cache_dir='/cache/huggingface/hub',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    tm.requires_grad_(False)
    return cfg,CausalScorer(model,native=True,context=model.config.max_seq_len),CausalScorer(tm,context=tm.config.max_position_embeddings),VocabularyIndex(st,st.eos_token_id),VocabularyIndex(tt,tt.eos_token_id),sampler

@app.function(image=image,gpu='L40S',volumes=volumes,cpu=4,memory=24576,timeout=10800,max_containers=1,scaledown_window=2)
def grouped_worker(label,identity,phase):
    """One GPU phase. Calibration never updates either model."""
    import torch
    from .calibration import BUDGETS,calibration_statistics
    from .rollouts import eligible_prompt,completed_reward
    from .trainer import train_loop
    from SFT.distillation.sequence_level.objectives import sample_rollout
    if phase not in ('calibrate','smoke','pilot'):raise ValueError('Only authorized short phases are implemented')
    if read(ROOT/label/'manifest.json')!=identity:raise ValueError('Prepared identity mismatch')
    cfg,student,teacher,sindex,tindex,sampler=load_original(identity)
    folder=ROOT/label/'calibration';stats_path=folder/'statistics.json'
    if phase=='calibrate':
        if stats_path.exists():
            stored=read(stats_path)
            if stored['identity']!=identity:raise ValueError('Frozen calibration identity changed')
            return stored
        student.model.requires_grad_(False)
        plan_path=folder/'prompts.json'
        if plan_path.exists():plan=read(plan_path)
        else:
            plan=[];counts={b:0 for b in BUDGETS};seen=set()
            for _ in range(10000):
                row=sampler.next();budget=row['budget']
                if counts[budget]>=cfg.calibration_per_budget or row['example_id'] in seen:continue
                prompt=eligible_prompt(row,sindex,tindex,student,teacher,cfg)
                if prompt is None:continue
                plan.append(prompt);counts[budget]+=1;seen.add(row['example_id'])
                if all(n==cfg.calibration_per_budget for n in counts.values()):break
            if not all(n==cfg.calibration_per_budget for n in counts.values()):raise ValueError('Cannot form calibration plan')
            save(plan_path,plan);shared.volume.commit()
        records=[]
        for i,prompt in enumerate(plan):
            path=folder/'draws'/f'{i:04d}.json'
            if path.exists():
                record=read(path)
                # Previously saved completed draws passed strict UTF-8 scoring.
                # Verify standard decoding is identical before reusing rewards.
                if record['completed'] and 'decoded_text' not in record:
                    content=record['response_ids'][:-1]
                    decoded=sindex.tokenizer.decode(content,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                    if sindex.raw_bytes(content).decode('utf8')!=decoded:
                        raise ValueError('Cannot reuse a calibration score under changed decoded text')
                    record['decoded_text']=decoded
            else:
                student.clear();teacher.clear()
                generator=torch.Generator(device='cpu').manual_seed(cfg.seed+100_000+i)
                rollout=sample_rollout(student,prompt['student_prompt'],sindex.eos_id,cfg.max_new_tokens,generator)
                raw=tlp=slp=None
                if not rollout.truncated:
                    raw,tlp,slp=completed_reward(student,teacher,sindex,tindex,prompt,rollout)
                record=dict(prompt_id=prompt['row']['example_id'],budget=prompt['row']['budget'],kind=prompt['row']['kind'],
                    response_ids=list(rollout.ids),completed=not rollout.truncated,raw_reward=raw,
                    decoded_text=sindex.tokenizer.decode(list(rollout.ids[:-1] if not rollout.truncated else rollout.ids),skip_special_tokens=False,clean_up_tokenization_spaces=False),
                    teacher_log_probability=tlp,sampled_student_log_probability=slp)
                save(path,record);shared.volume.commit()
            if record.get('decoded_text') is not None:record['decode_replacement_count']=record['decoded_text'].count('\ufffd')
            if record['prompt_id']!=prompt['row']['example_id']:raise ValueError('Calibration draw identity changed')
            records.append(record)
            if (i+1)%16==0:print(f'Original-SFT calibration {i+1}/{len(plan)}',flush=True)
        result=dict(identity=identity,statistics=calibration_statistics(records,cfg),draws=len(records))
        save(stats_path,result);shared.volume.commit();return result
    frozen=read(stats_path)
    if frozen['identity']!=identity:raise ValueError('Calibration not frozen to this original SFT protocol')
    phase_identity=dict(identity,phase=phase,calibration_sha256=shared.digest(stats_path))
    path=Path('/vol/sft/runs')/f'grouped-{label}-{phase}'
    return train_loop(path,phase_identity,cfg,frozen['statistics'],student,teacher,sindex,tindex,sampler,
                      2 if phase=='smoke' else 25,shared.volume.commit)

@app.function(image=image,volumes=volumes,cpu=1,memory=4096,timeout=300)
def smoke_gate(label):
    """Numerical/format safety only; never labels these TRAIN probes SQL accuracy."""
    shared.volume.reload();path=Path('/vol/sft/runs')/f'grouped-{label}-smoke'
    rows=[json.loads(x) for x in (path/'history.jsonl').read_text().splitlines() if x.strip()]
    before=read(path/'generation-initial.json');after=read(path/'generation-final.json')
    checks=dict(two_updates=len(rows)==2,eight_trajectories=all(r['completed']+r['truncated']==8 for r in rows),
        finite=all(math.isfinite(r[k]) for r in rows for k in ('loss_total','loss_pg','loss_failure','raw_gradient_norm')),
        same_probe_ids=[r['id'] for r in before]==[r['id'] for r in after],
        retained_generation=all((not a['truncated'] and a['format_adherent'] and a['length_adherent'])
            for b,a in zip(before,after,strict=True) if b['format_adherent'] and b['length_adherent']))
    result=dict(checks=checks,passed=all(checks.values()),limitation='Seven stratified TRAIN probes, no SQL execution claim')
    save(ROOT/label/'smoke-gate.json',result);shared.volume.commit();return result

@app.function(image=image,volumes=volumes,cpu=1,memory=4096,timeout=300)
def cached_outputs(name,with_pass4):
    shared.volume.reload();path=Path('/vol/sft/evaluations')/name
    if not (path/'vllm-parity.json').exists():return False
    panel=read(path/'fixtures.json')
    for start in range(0,len(panel),256):
        p=path/f'generations-{start}.json'
        if not p.exists() or len(read(p))!=min(256,len(panel)-start):return False
    if with_pass4:
        if not (path/'pass4-sampling.json').exists():return False
        total=sum(r['kind']=='sql' for r in panel)
        for start in range(0,total,64):
            p=path/f'pass4-generations-{start}.json'
            if not p.exists() or len(read(p))!=min(64,total-start):return False
    return True

@app.function(image=image,volumes=volumes,cpu=1,memory=4096,timeout=300)
def grouped_report(label,name):
    from SFT.distillation.sequence_level.report import write_report
    shared.volume.reload()
    result=write_report(Path('/vol/sft/evaluations')/name,Path('/vol/sft/evaluations')/BASELINE_EVAL,ROOT/label/'results')
    shared.volume.commit();return result

@app.function(image=image,cpu=.125,timeout=86400)
def smoke_then_pilot(label):
    """No full-run branch: stop after 25 updates plus existing paired evaluation."""
    identity=prepare_grouped.remote(label)
    calibration=grouped_worker.remote(label,identity,'calibrate')
    smoke=grouped_worker.remote(label,identity,'smoke')
    gate=smoke_gate.remote(label)
    if not gate['passed']:return dict(smoke=smoke,gate=gate,pilot='not launched')
    pilot=grouped_worker.remote(label,identity,'pilot')
    attempt=f'grouped-{label}-pilot';name=f"{attempt}-tokens-{pilot['source_input_tokens']}"
    export.prepare.remote('qwen-filtered-high-token-share-8m-20261215-v1',PANEL,8_000_000,BASELINE_EVAL,Config().initializer)
    if not cached_outputs.remote(BASELINE_EVAL,False):inference.generate.remote(BASELINE_EVAL,False)
    judgment.judge.remote(BASELINE_EVAL,wandb_mode='disabled')
    export.prepare.remote(attempt,PANEL,pilot['source_input_tokens'],name,pilot['checkpoint'])
    if not cached_outputs.remote(name,True):inference.generate.remote(name,True)
    judgment.judge.remote(name,BASELINE_EVAL,pilot['source_input_tokens'],wandb_mode='disabled')
    sampled=pass4.flatten_candidates.remote(name)
    judgment.judge.remote(sampled,stage_tokens=pilot['source_input_tokens'],wandb_mode='disabled')
    result=grouped_report.remote(label,name)
    return dict(smoke=smoke,gate=gate,pilot=pilot,calibration=calibration['statistics'],evaluation=result,
                next_step='Await user review; no 250K screen or full run launched')

@app.local_entrypoint()
def run(label:str='termination-recovery-20261220-v1'):
    validate_label(label)
    print(json.dumps(smoke_then_pilot.remote(label),indent=2))
