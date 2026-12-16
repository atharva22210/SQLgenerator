"""Single-GPU native D2 loop; Qwen is frozen and every source uses GOLD only."""
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import shutil
import time
from types import SimpleNamespace
import modal
from training.config import image as base_image
from SFT.sql_finetuning.qwen_sft import train as shared
from .config import D2Config,learning_rate,validate_label

app=modal.App('sqlgen-d2-off-policy-kd')
volume=shared.volume
cache=modal.Volume.from_name('sqlgen-qwen-teacher-cache',create_if_missing=True)
image=base_image.add_local_python_source('SFT.distillation','SFT.sql_finetuning.qwen_sft',
    'SFT.catastrophic_forgetting_mitigation','SFT.sequential_behavioral_forgetting')


def digest(path):
    """Hash a large checkpoint incrementally, never materializing another copy."""
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()


@app.function(image=image,volumes={'/vol':volume,'/cache':cache},cpu=2,memory=4096,timeout=3600)
def prepare_d2(label,settings):
    """Freeze source/model identities on CPU before any GPU allocation."""
    from huggingface_hub import model_info,snapshot_download
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    from .data import TEACHER_SYSTEM
    from .filtering import selected_high_ids
    validate_label(label);config=D2Config(**settings);volume.reload()
    directory=Path('/vol/sft/distillation/off_policy_kd')/label
    path=directory/'manifest.json'
    previous=json.loads(path.read_text()) if path.exists() else None
    if previous:
        if previous['requested_settings']!=settings:raise ValueError('Existing run settings differ')
        revision=previous['resolved_settings']['teacher_revision']
    else:revision=model_info(config.teacher,revision=config.teacher_revision).sha
    resolved=replace(config,teacher_revision=revision)
    # Download a pinned model before paying for a GPU. Reuse the existing teacher cache.
    snapshot_download(config.teacher,revision=revision,cache_dir='/cache/huggingface/hub',
        ignore_patterns=['*.bin','*.gguf','*.onnx','*.h5','*.msgpack'])
    tokenizer=load_tokenizer(shared.ROOT.parent/'tokenizer')
    _,filter_evidence=selected_high_ids(config.high_filter)
    import torch
    initial=torch.load(config.initializer,map_location='cpu',weights_only=True,mmap=True)
    initial_config=json.loads((Path(config.initializer).parent/'config.json').read_text())
    if initial_config.get('mixture_unit')!='non_padding_input_tokens':
        raise ValueError('Expected the user-selected token-share SFT initializer')
    if initial_config['sql_manifest']!=digest(shared.SQL/'manifest.json') or initial_config['other_manifest']!=digest(shared.ROOT/'manifest.json'):
        raise ValueError('Initializer dataset manifests differ from D2 sources')
    inherited=initial_config['token_mixture_evidence']
    if inherited['counts']['sql/high']!=filter_evidence['accepted_rows'] or inherited['audit_sha256']!=filter_evidence['summary_sha256']:
        raise ValueError('D2 high filter differs from the initializer training pool')
    identity=dict(requested_settings=settings,resolved_settings=resolved.identity(),
        initializer_run=initial['run_id'],initializer_training_tokens=initial['tokens'],
        initializer_model_config=initial['model_config'],high_filter_evidence=filter_evidence,
        initializer_sha256=digest(config.initializer),
        sql_manifest_sha256=digest(shared.SQL/'manifest.json'),
        other_manifest_sha256=digest(shared.ROOT/'manifest.json'),
        tokenizer_sha256=json.loads((shared.SQL/'manifest.json').read_text())['tokenizer_sha256'],
        teacher_instruction_sha256=hashlib.sha256(TEACHER_SYSTEM.encode()).hexdigest(),
        loss='GOLD matched forward subprobability + sorted unmatched L1; CE weight zero',
        eos='explicit end-of-assistant alias; included on both sides',
        high_input_share=.85,old_input_share=.15,old_sql_example_probability=.95)
    if previous and previous!=identity:raise ValueError('Artifact identity changed')
    directory.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(identity,indent=2))
    cache.commit();volume.commit();return identity


def load_sampler(config):
    """Reuse the exact established high/old input-token sampler and TRAIN pools."""
    from training.sft_dataset import iter_examples
    from SFT.catastrophic_forgetting_mitigation.sampling import ReplaySampler
    from .filtering import selected_high_ids,filter_high
    buckets,traces,_,_=shared.pools()
    direct={r['source_id']:r for r in iter_examples(shared.SQL,'sql/train/zero')}
    values=list(traces.values())
    accepted,_=selected_high_ids(config.high_filter)
    high=filter_high([r for r in values if r['budget']=='high'],accepted)
    sampler=ReplaySampler(dict(high=.85,old=.15,pretrain=0.),
        high,[r for r in values if r['budget']=='low'],direct,buckets)
    # Frozen TRAIN-only diagnostic panel covers every trained kind/budget.
    groups=[sampler.high,sampler.direct,sampler.low,
        list(buckets['abstention','zero'].values()),list(buckets['abstention','low'].values())]
    probes=[]
    for rows in groups:
        probes.extend(sorted(rows,key=lambda r:hashlib.sha256(r['example_id'].encode()).hexdigest())[:4])
    return sampler,probes


@app.function(image=image,gpu='A10',volumes={'/vol':volume,'/cache':cache},
    cpu=4,memory=24576,timeout=14400,max_containers=1,scaledown_window=2)
def train(label,identity,target=2_000_000,max_updates=0,pilot=False):
    """Train to target or a bounded pilot stop; no teacher/student sampling.

    max_updates is a per-invocation cap. Pilot checkpoints use a separate label
    supplied by run.py and cannot be silently promoted. LR schedule is always
    the configured full budget. One whole example may overshoot a token stop.
    All examples use identical GOLD loss, including old-task abstentions.
    """
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from model.transformer_35m import Transformer,TransformerConfig
    from training.optimizers import build_optimizer
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    from .alignment import AlignedGOLD
    from .data import pair_example
    from .loss import chunked_gold
    from .checkpoint import restore,save_checkpoint,trim_history
    validate_label(label);config=D2Config(**identity['resolved_settings'])
    if not 0<target<=config.total_tokens:raise ValueError('Target outside fixed token schedule')
    if max_updates<0:raise ValueError('Update cap cannot be negative')
    if pilot and max_updates<=0:raise ValueError('Pilot requires a bounded update count')
    volume.reload();cache.reload()
    prepared=Path('/vol/sft/distillation/off_policy_kd')/label/'manifest.json'
    if not prepared.exists() or json.loads(prepared.read_text())!=identity:
        raise ValueError('GPU launch requires the exact CPU-prepared manifest')
    if (digest(config.initializer)!=identity['initializer_sha256'] or
        digest(shared.SQL/'manifest.json')!=identity['sql_manifest_sha256'] or
        digest(shared.ROOT/'manifest.json')!=identity['other_manifest_sha256']):
        raise ValueError('Prepared artifacts changed before GPU initialization')
    from .filtering import selected_high_ids
    if selected_high_ids(config.high_filter)[1]!=identity['high_filter_evidence']:
        raise ValueError('High filtering decisions changed before training')
    directory=Path('/vol/sft/runs')/('d2-'+label);directory.mkdir(parents=True,exist_ok=True)
    path=directory/'latest.pt';history=directory/'history.jsonl'
    torch.manual_seed(config.seed);random.seed(config.seed)
    # The shared pool loader reloads the volume. Finish it before opening a
    # memory-mapped checkpoint; Modal forbids reload with mmap handles alive.
    sampler,probes=load_sampler(config)
    state=torch.load(path if path.exists() else config.initializer,map_location='cpu',weights_only=True,mmap=True)
    if path.exists() and state['tokens']>target+4096:
        raise ValueError('Cannot relabel a later checkpoint as an earlier training stop')
    student=Transformer(TransformerConfig(**state['model_config']))
    student.load_state_dict(state['model']);student.cuda().train()
    optimizer=build_optimizer(student,SimpleNamespace(optimizer='muon',peak_lr=config.peak_lr,
        companion_peak_lr=config.companion_peak_lr,weight_decay=0.))
    for group in optimizer.adamw.param_groups:
        if any(p is student.token_embedding.weight for p in group['params']):group['weight_decay']=.01
    processed=update=0
    if path.exists():processed,update=restore(state,student,optimizer,sampler,identity)
    del state;trim_history(history,update)
    tokenizer=load_tokenizer(shared.ROOT.parent/'tokenizer')
    teacher_tokenizer=AutoTokenizer.from_pretrained(config.teacher,revision=config.teacher_revision,
        cache_dir='/cache/huggingface/hub',local_files_only=True)
    teacher=AutoModelForCausalLM.from_pretrained(config.teacher,revision=config.teacher_revision,
        torch_dtype=torch.bfloat16,cache_dir='/cache/huggingface/hub',
        local_files_only=True,attn_implementation='sdpa').cuda().eval()
    teacher.requires_grad_(False)
    if config.teacher_context>teacher.config.max_position_embeddings:
        raise ValueError('Teacher context exceeds its supported position range')
    for module in student.modules():
        if isinstance(module,torch.nn.Dropout):module.p=0.
    kernel=AlignedGOLD(tokenizer,teacher_tokenizer,config,device='cuda')
    # Pair preparation is CPU-only and bounded; cache contains no GPU tensors.
    rows_by_id={}
    @lru_cache(maxsize=512)
    def paired(example_id):return pair_example(rows_by_id[example_id],tokenizer,teacher_tokenizer,config.teacher_context)
    def objective(row):
        rows_by_id[row['example_id']]=row
        pair=paired(row['example_id'])
        sids=torch.tensor([pair.student_ids],device='cuda');tids=torch.tensor([pair.teacher_ids],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            with torch.no_grad():th=teacher.model(input_ids=tids,use_cache=False,return_dict=True).last_hidden_state[0]
            sh=student.forward_hidden(sids)[0]
            return chunked_gold(sh,th,student._vocabulary_logits,teacher.lm_head,pair,kernel,config.groups_per_chunk)
    def diagnostics():
        student.eval();groups=defaultdict(list)
        with torch.no_grad():
            for row in probes:
                _,metrics=objective(row);groups[row['kind']+'/'+row['budget']].append(metrics)
        student.train()
        return {key:{m:sum(r[m] for r in values)/len(values) for m in
            ('aligned_loss','matched_loss','unmatched_loss','teacher_matched_mass','alignment_coverage')}
            for key,values in groups.items()}
    if not (directory/'probe.json').exists():
        (directory/'probe.json').write_text(json.dumps(dict(ids=[r['example_id'] for r in probes],
            selection='four per kind/budget by SHA256 example_id, TRAIN only'),indent=2))
        (directory/'diagnostics-initial.json').write_text(json.dumps(diagnostics(),indent=2));volume.commit()
    initial_update=update
    with history.open('a') as log:
        while processed<target and (not max_updates or update-initial_update<max_updates):
            started=time.perf_counter();rows=[];tokens=0
            stop=min([target]+[x for x in (2_000_000,4_000_000,8_000_000) if x>processed])
            # Shorten only the final accumulation window, never truncate a row.
            while tokens<min(config.batch_tokens,stop-processed):
                row=sampler.next();rows.append(row);tokens+=row['sequence_length']
            counts=[len(r['input_ids'])-r['assistant_spans'][0]['start'] for r in rows]
            total_targets=sum(counts)
            lr=learning_rate(processed+tokens,config)
            for group in optimizer.param_groups:group['lr']=lr*group.get('lr_scale',1.)
            optimizer.zero_grad(set_to_none=True);metrics=defaultdict(float)
            for row,count in zip(rows,counts,strict=True):
                loss,components=objective(row)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite GOLD loss')
                (loss*(count/total_targets)).backward()
                for key in ('aligned_loss','matched_loss','unmatched_loss','teacher_matched_mass','alignment_coverage'):
                    metrics['distill/'+key]+=components[key]*count/total_targets
            norm=torch.nn.utils.clip_grad_norm_(student.parameters(),config.grad_clip,error_if_nonfinite=True)
            optimizer.step();processed+=tokens;update+=1
            metrics.update(non_padding_tokens=processed,optimizer_update=update,
                **{'train/lr':lr,'train/grad_norm':norm.item(),'train/clipped':int(norm.item()>config.grad_clip),
                   'perf/input_tokens_per_second':tokens/(time.perf_counter()-started),
                   'perf/peak_allocated_bytes':torch.cuda.max_memory_allocated(),'hard_ce_weight':0.})
            for source in ('high','old'):metrics['data/'+source+'_cumulative_tokens']=sampler.tokens[source]
            log.write(json.dumps(dict(metrics))+'\n');log.flush()
            milestone=any(processed-tokens<x<=processed for x in (2_000_000,4_000_000,8_000_000))
            last=processed>=target or (max_updates and update-initial_update>=max_updates)
            if update==1 or update%50==0 or milestone or last:
                save_checkpoint(path,student,optimizer,sampler,processed,update,identity,'d2-'+label)
                if milestone:
                    snapshots=directory/'snapshots';snapshots.mkdir(exist_ok=True)
                    for x in (2_000_000,4_000_000,8_000_000):
                        if processed-tokens<x<=processed:shutil.copyfile(path,snapshots/f'tokens-{x}.pt')
                (directory/f'diagnostics-{processed}.json').write_text(json.dumps(diagnostics(),indent=2))
                volume.commit();print(f'D2 checkpoint: {processed} tokens, update {update}',flush=True)
    if any(p.grad is not None for p in teacher.parameters()):raise RuntimeError('Teacher received gradients')
    return dict(checkpoint=str(path),tokens=processed,updates=update,pilot=pilot)
