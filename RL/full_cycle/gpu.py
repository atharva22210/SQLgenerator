"""Run one continuous four-pass GRPO cycle with bounded, same-policy top-ups."""

from collections import Counter
import copy
import json
from pathlib import Path
import random
import time

import modal

from RL.hyperparameter_search.gpu import evaluate
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import (
    POOL, initialize, refresh, runtime, verified_groups, volume, write_json)
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.stream import generate
from .diagnostics import rollout_evidence, sampled_summary, update_metrics
from .plan import CAPS, INITIAL, MAXIMUM, SEED, collect_adaptive, cycle_plan, reward_state

app = modal.App('sqlgen-full-cycle-gpu')
ROOT = Path('/vol/rl_experiments/grpo-full-cycle')
GRETEL_ROOT = ROOT.with_name('grpo-gretel-only')
RATE = 1e-5
BETA = .01
MICROBATCH = 16


class RunLimit(Exception):
    """Leave the last completed checkpoint available when the allotted time ends."""


def is_oom(error, cuda_oom):
    """Recognize device allocation errors, including an engine-wrapped exception."""
    if isinstance(error, cuda_oom):
        return True
    return isinstance(error, RuntimeError) and any(
        text in str(error).casefold() for text in ('cuda out of memory','cuda error: out of memory','cublas_status_alloc_failed'))


def memory_metrics(torch):
    """Collect allocator peaks and the observed device allocation at this boundary."""
    free, total = torch.cuda.mem_get_info()
    scale = 2**30
    return dict(peak_gib=torch.cuda.max_memory_allocated()/scale,
                reserved_peak_gib=torch.cuda.max_memory_reserved()/scale,
                device_used_gib=(total-free)/scale)


def probe(llm, held, score, version, check):
    """Generate eight answers on the fixed validation slice in bounded chunks."""
    records = []
    for offset in range(0,len(held),32):
        check()
        groups = [dict(row) for row in held[offset:offset+32]]
        generate(llm,groups,version,score,limit=CAPS,split='validation')
        for row in groups:
            row['initial_state'] = reward_state(row['answers'])
        records.extend(rollout_evidence(groups,retain_tokens=True))
    if llm.llm_engine.reset_prefix_cache() is False:
        raise ValueError('Incomplete validation cache reset')
    return dict(summary=sampled_summary(records),records=records)


@app.function(image=runtime, gpu='A10', volumes={'/vol':volume}, timeout=7200,
              cpu=(2,4), memory=16384, retries=0, single_use_containers=True, scaledown_window=2)
def train(score, run_id, verifier_digest, deadline, evaluation_only=False, curriculum=False,
          gretel_only=False):
    """Train from SFT-1 using the verified score callback until the cycle or deadline.

    The run ID selects the persistent checkpoint and artifacts. Gretel-only
    mode uses a dedicated directory and the existing mixed-run baseline.
    """
    import torch
    from RL.infrastructure_selection.part_b_rl_profiling.exp_1e2_grpo_correctness.trainer import GRPOConfig, update
    from training.checkpointing import restore_checkpoint, save_checkpoint

    started = time.time()
    if gretel_only and curriculum:
        raise ValueError('The Gretel-only experiment uses shuffled training order')
    root = ROOT.with_name('grpo-curriculum') if curriculum else ROOT
    dest = (GRETEL_ROOT if gretel_only else root)/run_id
    maximum = INITIAL if curriculum else MAXIMUM
    planned_updates = 76 if gretel_only else 96
    checkpoint = dest/'latest.pt'
    status = dict(run_id=run_id, phase='loading', completed_updates=0, planned_updates=planned_updates)
    history = []
    batch = ()
    waves = ()
    current_groups = ()

    def check():
        if time.time()+30 >= deadline:
            raise RunLimit('Experiment time limit')

    def receipt(state, **extra):
        payload = dict(status,state=state,elapsed_s=time.time()-started,**extra)
        write_json(dest/'status.json',payload)
        volume.commit()
        print('STATE',json.dumps(payload),flush=True)
        return payload

    def save_history():
        temp = dest/'history.jsonl.tmp'
        temp.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in history))
        temp.replace(dest/'history.jsonl')

    if evaluation_only:
        prior = json.loads((dest/'status.json').read_text())
        if (prior['state'] not in ('failed','time_limit') or prior['phase'] != 'final_sampled_validation'
                or prior['completed_updates'] != planned_updates or not checkpoint.is_file()):
            raise ValueError('Final evaluation recovery requires a saved, non-OOM final checkpoint')
    try:
        receipt('running')
        check()
        train_rows,held_rows = [list(map(json.loads,p.read_text().splitlines()))
                                for p in (POOL,POOL.with_name('validation.jsonl'))]
        plan = cycle_plan(train_rows,held_rows,gretel_only=gretel_only)
        expected_digest = plan['digest'] if gretel_only else plan['first_digest']
        if expected_digest != verifier_digest or len(plan['batches'])!=planned_updates:
            raise ValueError('Verifier, sampler, or cycle plan disagree')
        identity = dict(digest=plan['digest'], first_pass=plan['first_digest'], lr=RATE, beta=BETA,
                        initial=INITIAL, maximum=maximum, seed=SEED, microbatch=MICROBATCH)
        if curriculum:
            from RL.curriculum_grpo.schedule import COUNTS, batches
            identity.update(curriculum='low-profile-v1', counts=COUNTS)
        first_pass = plan['batches'][:plan['updates_per_pass']]
        write_json(dest/'manifest.json',dict(**identity,updates=len(plan['batches']),
                   updates_per_pass=plan['updates_per_pass'], answer_caps=CAPS,
                   validation_pairs=len(plan['held']), probe_pairs=len(plan['probe']),
                   sources=dict(Counter(row['source'] for batch in first_pass for row in batch))))
        status['phase'] = 'initializing_a10'
        llm, model = initialize()
        ref = copy.deepcopy(model).requires_grad_(False)
        c = model.config
        cfg = GRPOConfig(micro_batch_size=MICROBATCH, grad_accum_steps=64, bucket=True,
            peak_lr=RATE,min_lr=RATE,beta=BETA,max_steps=len(plan['batches']),
            seq_len=c.max_seq_len,d_model=c.d_model,n_heads=c.n_heads,n_layers=c.n_layers,
            n_kv_heads=c.n_kv_heads,ffn_dim=c.ffn_dim,use_qk_norm=c.use_qk_norm,
            readout_base_width=c.readout_base_width)
        opt = torch.optim.AdamW(model.parameters(),lr=RATE,weight_decay=0.)
        rng = random.Random(SEED)
        if checkpoint.exists():
            saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
            if saved['dataset_identity']!=identity or saved['update']!=len(saved['history']):
                raise ValueError('Wrong checkpoint cursor or cycle manifest')
            restore_checkpoint(saved,model,opt,cfg,rng)
            history = saved['history']
            status['completed_updates'] = len(history)
            save_history()
            del saved
        if evaluation_only and len(history) != len(plan['batches']):
            raise ValueError('Final evaluation recovery may not run any optimizer updates')
        if refresh(llm,model)!=123:
            raise ValueError('Initial sampler tensors differ')
        baseline = (('valid-000.json',plan['held']),('probe-000.json',plan['probe']))
        for name, panel in (() if gretel_only else baseline):
            if (dest/name).is_file():
                continue
            if history:
                raise ValueError('A resumed run is missing the SFT-1 evaluation')
            status['phase'] = 'sft1_validation'
            check()
            value = evaluate(llm,panel,score,detailed=True) if name.startswith('valid') else probe(llm,panel,score,0,check)
            write_json(dest/name,value)
            volume.commit()
            print('EVAL',name,flush=True)

        def validate_step(step):
            status['phase'] = 'heldout_validation'
            check()
            path = dest/f'valid-{step:03}.json'
            if not path.exists():
                write_json(path,evaluate(llm,plan['held'],score,detailed=True))
                volume.commit()
                print('EVAL',path.name,flush=True)

        if history and len(history)%plan['updates_per_pass']==0:
            # Recover if the worker stopped between saving latest.pt and its copy.
            if curriculum and not (dest/'checkpoints'/f'update-{len(history):03}.pt').exists():
                from RL.curriculum_grpo.profile import preserve
                preserve(checkpoint, len(history))
                volume.commit()
            validate_step(len(history))
        if curriculum:
            from RL.curriculum_grpo.profile import collect_profile
            def profile(rows, path):
                status['phase'] = 'sft1_profile'
                collect_profile(rows, path, llm, score, check)
            pending = batches(plan, dest, len(history), profile, write_json)
        else:
            pending = plan['batches'][len(history):]
        for step, batch in enumerate(pending,len(history)+1):
            check()
            status.update(attempted_update=step,phase='sampling',questions=len(batch))
            torch.cuda.reset_peak_memory_stats()
            begin = time.monotonic()

            def sample_wave(rows, n, wave):
                status.update(phase='sampling',wave=wave,wave_questions=len(rows))
                return generate(llm,rows,step-1,score,limit=CAPS,samples=n,wave=wave)

            current_groups,waves = collect_adaptive(batch,sample_wave,check,maximum=maximum)
            evidence = rollout_evidence(current_groups,retain_tokens=True)
            keep = verified_groups(current_groups)
            excluded = len(batch)-len(keep)
            if excluded>3:
                raise ValueError('Inspect verifier exclusions')
            status.update(phase='learner', sampled_answers=sum(w['responses'] for w in waves))
            row = update_metrics(evidence,waves)
            row.update(update(model,ref,opt,keep,cfg,step,monitor=step%5==0 or step==planned_updates,
                       excluded_groups=excluded,expected_groups=len(batch),
                       max_group_size=maximum,check_sampler=True))
            status['phase'] = 'weight_refresh'
            if refresh(llm,model)!=123:
                raise ValueError('Incomplete sampler weight refresh')
            row.update(step_s=time.monotonic()-begin, pass_index=(step-1)//plan['updates_per_pass']+1,
                       questions=len(batch),policy_version=step-1,excluded_groups=excluded,
                       trained_answers=sum(len(g['answers']) for g in keep),**memory_metrics(torch))
            history.append(row)
            status['completed_updates'] = step
            status['phase'] = 'saving'
            write_json(dest/'rollouts'/f'{step:03}.json',dict(waves=waves,questions=evidence))
            pass_end = step%plan['updates_per_pass']==0
            if step==1 or step%6==0 or step==planned_updates or (gretel_only and pass_end):
                save_checkpoint(checkpoint,model,opt,cfg,step,rng,sum(h['input_tokens'] for h in history),
                                '',dest,history=history,dataset=identity)
                if curriculum and step % 24 == 0:
                    from RL.curriculum_grpo.profile import preserve
                    preserve(checkpoint, step)
            save_history()
            volume.commit()
            print('UPDATE',json.dumps(row,allow_nan=False),flush=True)
            if pass_end:
                validate_step(step)
        status['phase'] = 'final_sampled_validation'
        check()
        if curriculum or gretel_only:
            from .evaluate_validation import score_panel
            score_panel(llm, plan, score, dest, check, step=planned_updates)
        elif not (dest/'probe-096.json').is_file():
            write_json(dest/'probe-096.json',probe(llm,plan['probe'],score,96,check))
        status['phase'] = 'complete'
        return receipt('completed',gpu_seconds=time.time()-started)
    except RunLimit as error:
        return receipt('time_limit',message=str(error))
    except Exception as error:
        if not is_oom(error,torch.cuda.OutOfMemoryError):
            receipt('failed',error_type=type(error).__name__,message=str(error)[:500])
            raise
        try:
            memory = memory_metrics(torch)
        except RuntimeError:
            memory = {}
        return receipt('out_of_memory',error_type=type(error).__name__,message=str(error)[:500],**memory)
