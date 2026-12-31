"""One independent synchronous A10 trial with held-out greedy evaluation."""
import copy
import json
import random
import time
from pathlib import Path

import modal
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import (
    runtime, volume, initialize, refresh, POOL, write_json, verified_groups)
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.stream import generate
from .plan import CAPS, manifests

app = modal.App('sqlgen-search-gpu')


def evaluate(llm, held, score, *, detailed=False):
    """Score one greedy output per ordered question-budget pair without training on it."""
    from vllm import SamplingParams
    options = [SamplingParams(temperature=0., max_tokens=CAPS[g['budget']],
                              stop_token_ids=[0], detokenize=False) for g in held]
    outputs = llm.generate([dict(prompt_token_ids=g['ids']) for g in held], options, use_tqdm=False)
    records = [(str(i),g['example'],g['budget'],list(o.outputs[0].token_ids))
               for i,(g,o) in enumerate(zip(held,outputs,strict=True))]
    results = []
    for start in range(0,len(records),64):
        judged,_ = score.remote(records[start:start+64],'validation')
        for a in judged:
            i = len(results)
            if a['key'] != str(i):
                raise ValueError('Validation order changed')
            row = dict(source=held[i]['source'],budget=held[i]['budget'],
                       correct=a['reward'],adherent=a['adherent'],formatted=a['formatted'],
                       retry=bool(a['retry']), truncated=outputs[i].outputs[0].finish_reason=='length')
            if detailed:
                row.update(example=held[i]['example'], reasoning_tokens=a['reasoning_tokens'],
                           sql_tokens=a['sql_tokens'], parseable=a['parseable'], reason=a['reason'])
            results.append(row)
    if len(results)!=len(held) or llm.llm_engine.reset_prefix_cache() is False:
        raise ValueError('Incomplete validation or stale cache')
    return results


@app.function(image=runtime, gpu='A10', volumes={'/vol':volume}, timeout=2700,
              cpu=(2,4), memory=16384, retries=0, scaledown_window=2, single_use_containers=True)
def trial(score, run_id, label, lr, beta, manifest):
    """Train from SFT-1 at (lr, beta) on the judge's manifest. SFT runs a disposable check."""
    import torch
    from training.checkpointing import save_checkpoint, restore_checkpoint
    from RL.infrastructure_selection.part_b_rl_profiling.exp_1e2_grpo_correctness.trainer import GRPOConfig, update
    start = time.monotonic()
    dest = Path('/vol/rl_experiments/grpo-search')/run_id/label
    batches,held,key = manifests(*(list(map(json.loads,p.read_text().splitlines()))
                                  for p in (POOL,POOL.with_name('validation.jsonl'))))
    if key != manifest:
        raise ValueError('Judge and sampler disagree on data')
    llm,model = initialize()
    refresh(llm,model)
    ref = copy.deepcopy(model).requires_grad_(False)
    c = model.config
    cfg = GRPOConfig(micro_batch_size=16, grad_accum_steps=32, bucket=True,
                     peak_lr=lr,min_lr=lr,beta=beta,seq_len=c.max_seq_len,d_model=c.d_model,
                     n_heads=c.n_heads,n_layers=c.n_layers,n_kv_heads=c.n_kv_heads,ffn_dim=c.ffn_dim,
                     use_qk_norm=c.use_qk_norm,readout_base_width=c.readout_base_width)
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.)
    rng = random.Random(cfg.seed)
    identity = dict(manifest=key,label=label,lr=lr,beta=beta)
    history, validation = [], {}
    target = dest/'latest.pt'
    if label=='SFT':
        validation['0'] = evaluate(llm,held,score)
        batches = batches[-1:]
    elif target.exists():
        saved = torch.load(target,map_location='cpu',weights_only=True)
        if saved['dataset_identity']!=identity or saved['update']!=len(saved['history']):
            raise ValueError('Wrong resume cursor')
        restore_checkpoint(saved,model,opt,cfg,rng)
        refresh(llm,model)
        history = saved['history']
        for step in (12,24):
            if step<=len(history):
                validation[str(step)] = json.loads((dest/f'valid-{step}.json').read_text())
        del saved
    resumed = len(history)
    for step,groups in enumerate(batches[resumed:],resumed+1):
        t = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        row = generate(llm,groups,step-1,score,limit=CAPS)
        answers = [a for g in groups for a in g['answers']]
        kept = verified_groups(groups)
        excluded = len(groups)-len(kept)
        if excluded>3:
            raise ValueError('Inspect verifier exclusions')
        row.update(update(model,ref,opt,kept,cfg,step,monitor=step%5==0 or step==len(batches),
                          excluded_groups=excluded,expected_groups=len(groups)))
        refresh(llm,model)
        if abs(row['ratio_mean']-1)>.02 or row['outside_clip']>.05:
            raise ValueError('Check sampler agreement')
        row.update(responses=len(answers),excluded_groups=excluded,trained_answers=8*len(kept),
                   retries=sum(bool(a['retry']) for a in answers),
                   unresolved=sum(a['reward'] is None for a in answers),
                   adherent=sum(a['adherent'] for a in answers)/len(answers),
                   truncation=sum(a['finish']=='length' for a in answers)/len(answers),
                   peak_gib=torch.cuda.max_memory_allocated()/2**30, step_s=time.monotonic()-t)
        history.append(row)
        print('HP',label,step,row['mean_reward'],row['reference_kl'],row['step_s'],flush=True)
        if step in (12,24):
            validation[str(step)] = evaluate(llm,held,score)
            write_json(dest/f'valid-{step}.json',validation[str(step)])
        if step%6==0:
            save_checkpoint(target,model,opt,cfg,step,rng,sum(r['input_tokens'] for r in history),
                            '',dest,history=history,dataset=identity)
        write_json(dest/'history.json',history)
        volume.commit()
    result = dict(**identity,run_id=run_id,history=history,validation=validation,
                  resumed=resumed,gpu_elapsed_s=time.monotonic()-start)
    write_json(dest/'result.json',result)
    volume.commit()
    return result
