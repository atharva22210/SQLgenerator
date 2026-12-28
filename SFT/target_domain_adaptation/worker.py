"""Torchrun SFT-2 worker, reusing the tested global-token DDP backward core.

One global update takes distinct whole examples on each rank. Only completion
tokens contribute to CE; prompt/padding tokens never become supervised targets.
The shared core weights unequal local target counts before DDP averages them.
"""
from dataclasses import asdict
from datetime import timedelta
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from distributed_training.ddp_core import accumulated_backward
from model.transformer_35m import Transformer, TransformerConfig
from training.sft_dataset import collate_examples
from .common import RUN, CHECKPOINT, CHECKPOINT_SHA, digest, write
from .planning import batches, learning_rate, plan_hash


class CompletionBatch:
    """Adapt existing SFT collation to the shared DDP count/scaling interface."""
    mode='sft'
    def __init__(self, rows):
        self.values=collate_examples(rows,1)
        self.predicted_tokens=self.values['valid_target_count']
        self.non_pad_tokens=sum(len(r['input_ids']) for r in rows)
        self.sql_tokens=self.non_pad_tokens

    def model_inputs(self, mode, device):
        return {key:(value.to(device) if torch.is_tensor(value) else value) for key,value in self.values.items()}


def parameter_hash(model):
    """Exact post-update equality diagnostic, including every native tensor."""
    return state_hash(model.state_dict())


def state_hash(state):
    """Hash CPU/device state identically, for saved-tensor integrity checks."""
    result=hashlib.sha256()
    for name,value in state.items():
        result.update(name.encode());result.update(value.detach().float().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def run(epoch, smoke, deadline):
    """Train one epoch, or two isolated smoke updates, then save atomically.

    Resume is only from the preceding SFT-2 epoch, including Adam moments and
    the global LR update count. A fresh optimizer is used at epoch1 and in both
    smoke runs. Original SFT momentum and its token counters are not inherited.
    """
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl',timeout=timedelta(minutes=4))
    started=time.time();torch.manual_seed(42);torch.set_num_threads(2)
    manifest=json.loads((RUN/'manifest.json').read_text());settings=manifest['settings']
    output=RUN/(f'smoke-{world}gpu' if smoke else f'epoch-{epoch}')
    try:
        pools={name:json.loads((RUN/(name+'-tokenized.json')).read_text()) for name in ('adaptation','replay')}
        plans=json.loads((RUN/'epoch-plans.json').read_text())
        plan=plans[str(epoch)]
        if plan_hash(plan)!=manifest['plan_sha256'][str(epoch)]:raise ValueError('Training order changed')
        if digest(CHECKPOINT)!=CHECKPOINT_SHA:raise ValueError('Original checkpoint changed')
        path=CHECKPOINT if epoch==1 or smoke else RUN/f'epoch-{epoch-1}'/'checkpoint.pt'
        state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        if not smoke and epoch>1 and (state['epoch']!=epoch-1 or state['manifest_sha256']!=digest(RUN/'manifest.json')):
            raise ValueError('Cannot resume another experiment or epoch')
        raw=Transformer(TransformerConfig(**state['model_config'])).to(device)
        raw.load_state_dict(state['model']);raw.train()
        model=DDP(raw,device_ids=[local],broadcast_buffers=False,gradient_as_bucket_view=True) if world>1 else raw
        optimizer=torch.optim.AdamW(raw.parameters(),lr=settings['peak_lr'],betas=tuple(settings['adamw_betas']),
                                   eps=settings['eps'],weight_decay=settings['weight_decay'],fused=True)
        update=0;input_tokens=supervised_tokens=0
        if epoch>1 and not smoke:
            optimizer.load_state_dict(state['optimizer']);update=state['update']
            input_tokens=state['input_tokens'];supervised_tokens=state['supervised_tokens']
            torch.set_rng_state(state['torch_rng'])
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        del state
        updates=batches(plan,settings['global_batch_examples'])[:2] if smoke else batches(plan,settings['global_batch_examples'])
        output.mkdir(parents=True,exist_ok=True)
        if rank==0 and (output/'history.jsonl').exists() and not (output/'result.json').exists():
            # Incomplete epochs restart from the preceding complete checkpoint.
            # Preserve the abandoned attempt, but do not append duplicate update
            # numbers to the successful epoch's authoritative learning curve.
            suffix=str(time.time_ns())
            for name in ('history.jsonl','checkpoint.pt'):
                previous=output/name
                if previous.exists():previous.replace(output/(previous.stem+'-interrupted-'+suffix+previous.suffix))
        rows_log=[];source_examples={'adaptation':0,'replay':0};source_tokens={'adaptation':0,'replay':0}
        torch.cuda.reset_peak_memory_stats(device)
        for step,draws in enumerate(updates):
            if time.time()>deadline-30:raise TimeoutError('SFT-2 wall deadline before next optimizer update')
            # Round-robin partitions draws, never duplicates them across ranks.
            selected=[pools[source][index] for source,index in draws[rank::world]]
            local_batches=[CompletionBatch(selected[i:i+settings['microbatch_examples']])
                           for i in range(0,len(selected),settings['microbatch_examples'])]
            if not local_batches:raise ValueError('A rank received no training data')
            if step==0:
                batch_hash=hashlib.sha256(repr([r['example_id'] for r in selected]).encode()).hexdigest()
                hashes=[None]*world
                if world>1:dist.all_gather_object(hashes,batch_hash)
                else:hashes=[batch_hash]
                if len(set(hashes))!=world:raise AssertionError('DDP ranks repeated their data draws')
                if rank==0:write(output/'rank-data.json',dict(distinct_draws=True,hashes=hashes))
            before=time.perf_counter();update+=1
            lr=learning_rate(update,manifest['total_updates'],settings['peak_lr'])
            for group in optimizer.param_groups:group['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            loss_sum,counts=accumulated_backward(model,local_batches,device,world_size=world,no_sync=True,loss_chunk_size=64,bf16=True)
            if world>1:dist.all_reduce(loss_sum)
            norm=torch.nn.utils.clip_grad_norm_(raw.parameters(),settings['grad_clip'],error_if_nonfinite=True)
            if not torch.isfinite(loss_sum):raise FloatingPointError('Nonfinite completion CE')
            optimizer.step();torch.cuda.synchronize(device)
            input_tokens+=int(counts[1]);supervised_tokens+=int(counts[0]);elapsed=time.perf_counter()-before
            for source,index in draws:
                source_examples[source]+=1;source_tokens[source]+=pools[source][index]['sequence_length']
            metrics=dict(epoch=epoch,optimizer_update=update,loss=float(loss_sum/counts[0]),learning_rate=lr,
                raw_gradient_norm=float(norm),input_tokens=input_tokens,supervised_tokens=supervised_tokens,
                update_input_tokens=int(counts[1]),update_supervised_tokens=int(counts[0]),seconds=elapsed,
                input_tokens_per_second=int(counts[1])/elapsed,source_examples=dict(source_examples),
                source_input_tokens=dict(source_tokens),max_allocated_bytes=torch.cuda.max_memory_allocated(device))
            rows_log.append(metrics)
            if rank==0:
                with (output/'history.jsonl').open('a') as stream:stream.write(json.dumps(metrics)+'\n')
                if step%10==0 or step==len(updates)-1:print(json.dumps(metrics),flush=True)
        # Every rank verifies all parameters and exact synchronization before
        # rank0 publishes a checkpoint. A matching scalar checksum is weaker.
        if any(not torch.isfinite(p).all().item() for p in raw.parameters()):raise FloatingPointError('Nonfinite final weights')
        checksum=parameter_hash(raw);checksums=[checksum]*world
        if world>1:dist.all_gather_object(checksums,checksum)
        if len(set(checksums))!=1:raise AssertionError('DDP parameter divergence')
        if rank==0:
            checkpoint=dict(model={k:v.detach().cpu() for k,v in raw.state_dict().items()},model_config=asdict(raw.config),
                optimizer=optimizer.state_dict(),epoch=epoch,update=update,input_tokens=input_tokens,
                supervised_tokens=supervised_tokens,manifest_sha256=digest(RUN/'manifest.json'),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),initializer_sha256=CHECKPOINT_SHA,
                run_id=RUN.name,smoke=smoke)
            temp=output/'writing.pt';torch.save(checkpoint,temp);temp.replace(output/'checkpoint.pt')
            saved=torch.load(output/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
            if saved['update']!=update or saved['initializer_sha256']!=CHECKPOINT_SHA:raise ValueError('Checkpoint reload failed')
            if state_hash(saved['model'])!=checksum:raise ValueError('Saved model tensors differ from synchronized weights')
            result=dict(epoch=epoch,smoke=smoke,world_size=world,updates=len(updates),completed_updates=update,
                parameter_sha256=checksum,rank_parameter_sha256=checksums,checkpoint_sha256=digest(output/'checkpoint.pt'),
                checkpoint_bytes=(output/'checkpoint.pt').stat().st_size,last_metrics=rows_log[-1],
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),elapsed_seconds=time.time()-started,
                optimizer_fresh=(smoke or epoch==1),optimizer_resume=(epoch>1 and not smoke),
                checkpoint_reload_passed=True,saved_tensor_hash_verified=True,
                torch_version=torch.__version__,cuda_version=torch.version.cuda,
                gpu_name=torch.cuda.get_device_name(device))
            write(output/'result.json',result)
        if world>1:dist.barrier()
    finally:
        if world>1 and dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--epoch',type=int,required=True)
    parser.add_argument('--deadline',type=float,required=True);parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();run(args.epoch,args.smoke,args.deadline)
