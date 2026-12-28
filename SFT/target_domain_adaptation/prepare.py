"""CPU preparation: reuse eligibility, reference SQL, saved tokens and audits."""
from collections import Counter
import json
import random
import time
import modal
from SFT.sql_finetuning.qwen_sft.export import image as base_image
from .common import RUN, DATA, BUNDLE, CHECKPOINT, CHECKPOINT_SHA, TOKENIZER, AUDIT, ARCHIVE, volume, write, digest, verifier
from .planning import keys, split_databases, epoch_plan, batches, plan_hash

app = modal.App('sqlgen-sft2-prepare')
image = base_image.add_local_python_source('SFT', 'RL')


@app.function(image=image,volumes={'/vol':volume},cpu=1,memory=2048,timeout=90,scaledown_window=2)
def inventory():
    volume.reload()
    fixtures=json.loads((ARCHIVE/'fixtures.json').read_text())
    print(json.dumps(dict(total=len(fixtures),kinds=dict(Counter(r.get('kind') for r in fixtures)),
                         budgets=dict(Counter(r.get('budget') for r in fixtures)),
                         kind_budget=dict(Counter(str((r.get('kind'),r.get('budget'))) for r in fixtures)),
                         fields=list(fixtures[0]),paths=[str(p) for p in ARCHIVE.iterdir()]),indent=2),flush=True)


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=4096,timeout=120,scaledown_window=2)
def verify_smoke_checkpoints():
    """Check saved smoke tensors against their post-update synchronized hashes."""
    import torch
    from .worker import state_hash
    volume.reload();results={}
    for world in (1,2):
        folder=RUN/f'smoke-{world}gpu'
        result=json.loads((folder/'result.json').read_text())
        checkpoint=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
        if digest(folder/'checkpoint.pt')!=result['checkpoint_sha256'] or state_hash(checkpoint['model'])!=result['parameter_sha256']:
            raise ValueError('Saved smoke checkpoint integrity failed')
        results[str(world)]=dict(file_sha256_verified=True,model_tensor_hash_verified=True)
    write(RUN/'smoke-checkpoint-integrity.json',results);volume.commit();return results


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=4096,timeout=240,scaledown_window=2)
def verify_completed_checkpoints():
    """Verify every committed epoch and the selected copy without more training."""
    import torch
    from .worker import state_hash
    volume.reload();results={}
    for folder in sorted(RUN.glob('epoch-*')):
        if not (folder/'result.json').exists():continue
        result=json.loads((folder/'result.json').read_text())
        checkpoint=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
        if digest(folder/'checkpoint.pt')!=result['checkpoint_sha256'] or state_hash(checkpoint['model'])!=result['parameter_sha256']:
            raise ValueError('Saved epoch tensor/file integrity failed: '+folder.name)
        if checkpoint['initializer_sha256']!=CHECKPOINT_SHA or checkpoint['manifest_sha256']!=digest(RUN/'manifest.json'):
            raise ValueError('Saved checkpoint input identity changed')
        results[folder.name]=dict(file_sha256_verified=True,model_tensor_hash_verified=True,
                                 global_update=checkpoint['update'],initializer_verified=True)
    if digest(CHECKPOINT)!=CHECKPOINT_SHA:raise ValueError('Original checkpoint changed')
    if (RUN/'best.json').exists():
        best=json.loads((RUN/'best.json').read_text())
        if digest(RUN/'best.pt')!=best['sha256'] or digest(best['source_checkpoint'])!=best['sha256']:
            raise ValueError('Best checkpoint copy differs from selected epoch')
        results['best']=dict(epoch=best['epoch'],exact_copy_verified=True)
    write(RUN/'checkpoint-integrity.json',results);volume.commit();return results


@app.function(image=image, volumes={'/vol':volume}, cpu=4, memory=16384, timeout=900, scaledown_window=2)
def prepare(deadline):
    """Freeze grouped splits and labels before any optimizer or GPU allocation."""
    import torch
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer,TOKENIZER_SHA256
    from pretraining_experiments.sft_data_analysis.messages import sql_messages
    from pretraining_experiments.sft_data_analysis.tokenize import encode_conversations, validate_encoded, prompt_ids
    volume.reload(); started=time.time();deadline=float(deadline)
    if (RUN/'manifest.json').exists():
        old=json.loads((RUN/'manifest.json').read_text())
        if old['checkpoint_sha256']!=digest(CHECKPOINT): raise ValueError('Initializer identity changed')
        for name, sha in old['artifacts'].items():
            if digest(RUN/name)!=sha: raise ValueError('Prepared artifact changed: '+name)
        return old
    if digest(CHECKPOINT)!=CHECKPOINT_SHA: raise ValueError('Original SFT checkpoint SHA256 mismatch')
    state=torch.load(CHECKPOINT,map_location='cpu',weights_only=True,mmap=True)
    if state['tokens']!=8000025: raise ValueError('Unexpected initializer training stop')
    tokenizer=load_tokenizer(TOKENIZER)
    if tokenizer.eos_token_id!=0 or tokenizer.pad_token_id!=1 or len(tokenizer)!=state['model_config']['vocab_size']:
        raise ValueError('Tokenizer/checkpoint identity mismatch')
    # Read the already deployed capability snapshot; never run another broad
    # reference validation job as part of adaptation preparation.
    availability_path=__import__('pathlib').Path('/vol/rl_verifier/rl1-v1/availability.json')
    availability=json.loads(availability_path.read_text())
    all_rows={s:[json.loads(line) for line in (DATA/(s+'.jsonl')).read_text().splitlines() if line.strip()]
              for s in ('train','validation')}
    eligible={s:{r['example_id'] for r in availability[s] if r['available']} for s in all_rows}
    rows={s:[r for r in all_rows[s] if r['example_id'] in eligible[s] and r.get('context_eligible',True)] for s in all_rows}
    if {s:len(r) for s,r in rows.items()}!={'train':2265,'validation':219}:
        raise ValueError('Eligibility differs from the requested2265/219 snapshot')
    # A known duplicate question exists across the frozen source splits. Keep
    # validation fixed and quarantine conflicting training records only in this
    # experiment's manifests; never modify the frozen source release.
    blocked={key for row in rows['validation'] for key in keys(row)}
    quarantined=[dict(example_id=r['example_id'],overlap_keys=sorted(blocked.intersection(keys(r))))
                 for r in rows['train'] if blocked.intersection(keys(r))]
    clean=[r for r in rows['train'] if not blocked.intersection(keys(r))]
    from RL.gretel_rl_final.selection import operation_flags
    clean=[dict(r,operation_flags=operation_flags(r['reference_sql'])) for r in clean]
    adaptation,grpo,split=split_databases(clean,rows['validation'])
    encoded=[]; over_context=[]
    for row in adaptation:
        messages=sql_messages(dict(budget='zero',schema=row['mysql_schema'],question=row['question'],reasoning='',sql=row['reference_sql']))
        value=encode_conversations(tokenizer,[messages])[0]
        # Reuse the exact stored prompt IDs only after proving the training
        # serializer reproduces them. Targets are appended without BPE merging
        # across the masked Assistant header / supervised response boundary.
        old=row['prompt_ids']; prefix=prompt_ids(tokenizer,messages[:-1])
        if old!=prefix: raise ValueError('Stored RL prompt differs from the original SFT role serializer')
        if value['sequence_length']>state['model_config']['max_seq_len']:
            over_context.append(row['example_id']); continue
        validate_encoded(value,0)
        encoded.append(dict(value,example_id=row['example_id'],budget='zero',source='adaptation'))
    if over_context: raise ValueError('Full reference responses exceed context: '+str(over_context[:10]))
    panel=json.loads((AUDIT/'panel.json').read_text()); judgments=json.loads((AUDIT/'results.json').read_text())
    judgments={r['example_id']:r for r in judgments}; replay=[]; rejected=[]
    for row in panel:
        judgment=judgments[row['example_id']]
        answers=judgment.get('response',{}).get('answers',{})
        concrete_error=any(a.get('choice')=='incorrect' for a in answers.values())
        admitted=bool(answers) and judgment['decision'] in ('accepted_proxy','needs_review') and not concrete_error
        if not admitted: rejected.append(row['source_id']); continue
        ids=row['prompt_ids']+row['response_ids']; start=len(row['prompt_ids'])
        value=dict(input_ids=ids,labels=[-100]*start+ids[start:],assistant_spans=[dict(start=start,stop=len(ids))],
                   sequence_length=len(ids),supervised_tokens=len(ids)-start,example_id=row['example_id'],
                   source_id=row['source_id'],budget=row['budget'],source='replay',jev_decision=judgment['decision'])
        validate_encoded(value,0); replay.append(value)
    if set(r['budget'] for r in replay)!={'zero','low','medium','high'}: raise ValueError('Replay lost a reasoning budget')
    # Match32 archived questions across all four budgets. The old panel omitted
    # medium, so change only its instruction using the production formatter;
    # schema, question, reference and populated fixture remain archived bytes.
    fixtures=json.loads((ARCHIVE/'fixtures.json').read_text()); prompts=json.loads((ARCHIVE/'prompts.json').read_text())
    archived=[]; rng=random.Random(2042)
    from SFT.sequential_behavioral_forgetting.protocol import change_budget
    sql_manifest=json.loads((BUNDLE/'qwen_teacher/qwen-coder7b-full-c200-plus-zero-v2/tokenized/manifest.json').read_text())
    selected=rng.sample([i for i,r in enumerate(fixtures) if r['kind']=='sql' and r['budget']=='zero'],32)
    for budget in ('zero','low','medium','high'):
        for i in selected:
            original=fixtures[i]
            matching=next((j for j,r in enumerate(fixtures) if r['kind']=='sql' and r['budget']==budget
                           and str(r['source_id'])==str(original['source_id'])),None)
            if matching is not None:
                archive_row=fixtures[matching];ids=prompts[matching]
            else:
                text=tokenizer.decode(prompts[i],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                user=text[len('User:\n'):-len('\n\nAssistant:\n')]
                ids=prompt_ids(tokenizer,[dict(role='user',content=change_budget(user,budget,sql_manifest['thresholds']))])
                archive_row=dict(original,budget=budget,caps=sql_manifest['thresholds'])
            archived.append(dict(archive_row,prompt_ids=ids,archive_index=matching,
                                 index=len(archived),historical_source_index=original['index']))
    if len(archived)!=128: raise ValueError('Archived panel lacks32 examples per budget')
    RUN.mkdir(parents=True,exist_ok=True)
    files={'adaptation.json':adaptation,'grpo-exclusive.json':grpo,'validation.json':rows['validation'],
           'quarantined-overlap.json':quarantined,
           'adaptation-tokenized.json':encoded,'replay-tokenized.json':replay,'archived-panel.json':archived}
    for name,value in files.items():write(RUN/name,value)
    plans={str(e):epoch_plan(len(encoded),len(replay),e) for e in range(1,4)}
    write(RUN/'epoch-plans.json',plans)
    artifacts={name:digest(RUN/name) for name in [*files,'epoch-plans.json']}
    manifest=dict(experiment=RUN.name,checkpoint=str(CHECKPOINT),checkpoint_sha256=CHECKPOINT_SHA,
        model_config=state['model_config'],tokenizer_sha256=digest(TOKENIZER/'tokenizer.json'),
        tokenizer_fingerprint=TOKENIZER_SHA256,
        original_config=json.loads((CHECKPOINT.parent/'config.json').read_text()),
        dataset_sha256={s:digest(DATA/(s+'.jsonl')) for s in all_rows},capability_sha256=digest(availability_path),
        counts=dict(eligible_train=len(rows['train']),clean_train=len(clean),quarantined_overlap=len(quarantined),
                    adaptation=len(encoded),grpo_exclusive=len(grpo),validation=len(rows['validation']),
                    screened_replay=len(replay),rejected_audited_replay=len(rejected),archived_panel=len(archived)),
        split=split,replay_budgets=dict(Counter(r['budget'] for r in replay)),
        conditional_replay=sum(r['jev_decision']=='needs_review' for r in replay),
        replay_policy='Existing200-label audit only; exclude any concrete incorrect aspect across all budgets; conditionally keep needs_review without such errors.',
        settings=dict(peak_lr=2e-5,epochs=3,global_batch_examples=16,microbatch_examples=2,weight_decay=.01,
                      adamw_betas=[.9,.999],eps=1e-8,grad_clip=1.,warmup_fraction=.03,seed=42,
                      adaptation_example_share=.8,replay_example_share=.2,bf16=True,world_size=2),
        total_updates=sum(len(batches(p)) for p in plans.values()),plan_sha256={e:plan_hash(p) for e,p in plans.items()},
        adaptation_input_tokens=sum(r['sequence_length'] for r in encoded),
        artifacts=artifacts,started_at=started,deadline=deadline,prepare_seconds=time.time()-started)
    write(RUN/'manifest.json',manifest); volume.commit()
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('model_config','original_config','artifacts')},indent=2),flush=True)
    return manifest
