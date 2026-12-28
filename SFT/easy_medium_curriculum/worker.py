"""Token-bounded SFT-3 worker using the tested SFT-2 collation/DDP loss core."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
import os
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from distributed_training.ddp_core import accumulated_backward
from model.transformer_35m import Transformer, TransformerConfig
from SFT.target_domain_adaptation.worker import CompletionBatch, state_hash, parameter_hash
from .common import RUN, CHECKPOINT, CHECKPOINT_SHA, digest, write
from .planning import learning_rate, plan_hash


def run(stage, smoke, deadline):
    """Train one500K-token segment, preserving optimizer/counters across segments.

    Only stage1 initializes from SFT-1 with fresh AdamW. Smoke uses a separate
    directory and can never initialize real training. Native labels are masked
    before collation; the shared backward core normalizes globally by completion
    token count even when ranks have different completion lengths.
    """
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl',timeout=timedelta(minutes=4))
    started=time.time();torch.manual_seed(42);torch.set_num_threads(2)
    output=RUN/(f'smoke-{world}gpu' if smoke else f'epoch-{stage}')
    try:
        manifest=json.loads((RUN/'manifest.json').read_text());settings=manifest['settings']
        pools={name:json.loads((RUN/(name+'-tokenized.json')).read_text()) for name in ('easy','medium','replay')}
        plan=json.loads((RUN/'epoch-plans.json').read_text())[str(stage)]
        if plan_hash(plan)!=manifest['plan_sha256'][str(stage)]:raise ValueError('Frozen draw plan changed')
        if digest(CHECKPOINT)!=CHECKPOINT_SHA:raise ValueError('SFT-1 initializer changed')
        path=CHECKPOINT if stage==1 or smoke else RUN/f'epoch-{stage-1}'/'checkpoint.pt'
        saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        if stage>1 and not smoke:
            if saved['epoch']!=stage-1 or saved['manifest_sha256']!=digest(RUN/'manifest.json') or saved['smoke']:
                raise ValueError('Cannot resume from another stage, dataset or smoke weights')
        raw=Transformer(TransformerConfig(**saved['model_config'])).to(device)
        raw.load_state_dict(saved['model']);raw.train()
        model=DDP(raw,device_ids=[local],broadcast_buffers=False,gradient_as_bucket_view=True) if world>1 else raw
        optimizer=torch.optim.AdamW(raw.parameters(),lr=settings['peak_lr'],betas=tuple(settings['adamw_betas']),
            eps=settings['eps'],weight_decay=settings['weight_decay'],fused=True)
        update=0;tokens=targets=0;presentations=Counter();source_counts=Counter();source_tokens=Counter();budgets=Counter()
        if stage>1 and not smoke:
            optimizer.load_state_dict(saved['optimizer']);update=saved['update']
            tokens=saved['input_tokens'];targets=saved['supervised_tokens']
            presentations.update(saved['presentations']);source_counts.update(saved['source_examples'])
            source_tokens.update(saved['source_input_tokens']);budgets.update(saved['replay_budget_presentations'])
            rng=saved['rank_rng'][rank];torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state(rng['cuda'],device)
        del saved
        updates=plan[:2] if smoke else plan
        output.mkdir(parents=True,exist_ok=True)
        if rank==0 and (output/'history.jsonl').exists() and not (output/'result.json').exists():
            suffix=str(time.time_ns())
            for name in ('history.jsonl','checkpoint.pt'):
                previous=output/name
                if previous.exists():previous.replace(output/(previous.stem+'-interrupted-'+suffix+previous.suffix))
        torch.cuda.reset_peak_memory_stats(device);last=None
        for step,draws in enumerate(updates):
            if time.time()>deadline-30:raise TimeoutError('SFT-3 wall deadline before optimizer update')
            selected=[pools[source][index] for source,index in draws[rank::world]]
            local_batches=[CompletionBatch(selected[i:i+settings['microbatch_examples']])
                for i in range(0,len(selected),settings['microbatch_examples'])]
            if not local_batches:raise ValueError('A DDP rank received no real data')
            if step==0:
                h=hashlib.sha256(repr([r['example_id'] for r in selected]).encode()).hexdigest();hashes=[h]*world
                if world>1:dist.all_gather_object(hashes,h)
                if len(set(hashes))!=world:raise AssertionError('Ranks received identical draws')
                if rank==0:write(output/'rank-data.json',dict(distinct_draws=True,hashes=hashes))
            update_tokens=sum(pools[s][i]['sequence_length'] for s,i in draws)
            lr=learning_rate(tokens+update_tokens,settings['peak_lr'],settings['total_input_tokens'],settings['warmup_tokens'])
            for group in optimizer.param_groups:group['lr']=lr
            before=time.perf_counter();optimizer.zero_grad(set_to_none=True)
            loss_sum,counts=accumulated_backward(model,local_batches,device,world_size=world,
                no_sync=True,loss_chunk_size=64,bf16=True)
            if world>1:dist.all_reduce(loss_sum)
            norm=torch.nn.utils.clip_grad_norm_(raw.parameters(),settings['grad_clip'],error_if_nonfinite=True)
            if not torch.isfinite(loss_sum):raise FloatingPointError('Nonfinite completion CE')
            if int(counts[1])!=update_tokens:raise AssertionError('Planned and observed input-token counters differ')
            optimizer.step();torch.cuda.synchronize(device);update+=1
            tokens+=int(counts[1]);targets+=int(counts[0]);elapsed=time.perf_counter()-before
            for source,index in draws:
                row=pools[source][index];source_counts[source]+=1;source_tokens[source]+=row['sequence_length']
                presentations[source+':'+row['example_id']]+=1
                if source=='replay':budgets[row['budget']]+=1
            last=dict(epoch=stage,optimizer_update=update,loss=float(loss_sum/counts[0]),learning_rate=lr,
                raw_gradient_norm=float(norm),input_tokens=tokens,supervised_tokens=targets,
                update_input_tokens=int(counts[1]),update_supervised_tokens=int(counts[0]),seconds=elapsed,
                input_tokens_per_second=int(counts[1])/elapsed,source_examples=dict(source_counts),
                source_input_tokens=dict(source_tokens),replay_budget_presentations=dict(budgets),
                unique_presented_examples=len(presentations),maximum_repeat_count=max(presentations.values()),
                max_allocated_bytes=torch.cuda.max_memory_allocated(device))
            if rank==0:
                with (output/'history.jsonl').open('a') as stream:stream.write(json.dumps(last)+'\n')
                if step%20==0:print(json.dumps(last),flush=True)
        if any(not torch.isfinite(p).all().item() for p in raw.parameters()):raise FloatingPointError('Nonfinite final weights')
        checksum=parameter_hash(raw);checksums=[checksum]*world
        rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device));rank_rng=[rng]*world
        if world>1:dist.all_gather_object(checksums,checksum);dist.all_gather_object(rank_rng,rng)
        if len(set(checksums))!=1:raise AssertionError('DDP weights diverged')
        if rank==0:
            snapshot=dict(model={k:v.detach().cpu() for k,v in raw.state_dict().items()},model_config=asdict(raw.config),
                optimizer=optimizer.state_dict(),epoch=stage,update=update,input_tokens=tokens,supervised_tokens=targets,
                manifest_sha256=digest(RUN/'manifest.json'),rank_rng=rank_rng,initializer_sha256=CHECKPOINT_SHA,
                run_id=RUN.name,smoke=smoke,presentations=dict(presentations),source_examples=dict(source_counts),
                source_input_tokens=dict(source_tokens),replay_budget_presentations=dict(budgets))
            temp=output/'writing.pt';torch.save(snapshot,temp);temp.replace(output/'checkpoint.pt')
            reloaded=torch.load(output/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
            if state_hash(reloaded['model'])!=checksum:raise ValueError('Saved weights differ from synchronized weights')
            result=dict(epoch=stage,smoke=smoke,world_size=world,updates=len(updates),completed_updates=update,
                parameter_sha256=checksum,rank_parameter_sha256=checksums,checkpoint_sha256=digest(output/'checkpoint.pt'),
                checkpoint_bytes=(output/'checkpoint.pt').stat().st_size,last_metrics=last,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),elapsed_seconds=time.time()-started,
                optimizer_fresh=(stage==1 or smoke),optimizer_resume=(stage>1 and not smoke),
                checkpoint_reload_passed=True,saved_tensor_hash_verified=True,torch_version=torch.__version__,
                cuda_version=torch.version.cuda,gpu_name=torch.cuda.get_device_name(device))
            write(output/'result.json',result)
        if world>1:dist.barrier()
    finally:
        if world>1 and dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--epoch',type=int,required=True)
    parser.add_argument('--deadline',type=float,required=True);parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();run(args.epoch,args.smoke,args.deadline)
