"""Measure a finite K=8 update with the same offline engine as Experiment 0."""
import json
import random
import time
from pathlib import Path

import modal

from RL.baseline_goldilocks.common import volume
from SFT.sequential_behavioral_forgetting.inference import image

app = modal.App('sqlgen-inference-baseline')
POOL = Path('/vol/rl_data/business-sample-pool-20261229-v1/train.jsonl')
MODEL = Path('/vol/rl_experiments/vllm-rollout-correctness-v1/model')
BUDGETS = ('zero', 'low', 'medium', 'high')


def panel(rows, seed=42):
    """Return 64 shuffled prompt records plus four disjoint warm-up records.

    Sample without replacement across budgets so a question gets one budget
    just as it would during a pass. Seeds travel with prompts if reordered.
    """
    rng = random.Random(seed)
    prompts, warm = [], []
    for source, count in [('unused_filtered_gretel', 13), ('shop_sql', 3)]:
        pool = [r for r in rows if r['source'] == source]
        for i, row in enumerate(rng.sample(pool, 4 * count + 2)):
            budget = BUDGETS[i % 4]
            target = prompts if i < 4 * count else warm
            target.append(dict(example=row['example_id'], source=source, budget=budget,
                               ids=row['prompt_variants'][budget]['prompt_ids'],
                               seed=seed + len(target)))
    rng.shuffle(prompts)
    if len({p['example'] for p in prompts + warm}) != 68:
        raise ValueError('Repeated question')
    return prompts, warm


@app.function(image=image.add_local_python_source('RL'), volumes={'/vol': volume},
              gpu='A10', cpu=(2, 4), memory=16384, timeout=480, retries=0,
              max_containers=1, scaledown_window=2)
def benchmark(config=None):
    """Return prompt manifest, 512 answer lengths and engine/GPU time series."""
    import os
    config = config or {}

    start = time.monotonic()
    os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    from vllm import LLM, SamplingParams

    rows = [json.loads(line) for line in POOL.read_text().splitlines()]
    prompts, warm = panel(rows)
    limit = json.loads((MODEL/'config.json').read_text())['max_position_embeddings']
    llm = LLM(model=str(MODEL), skip_tokenizer_init=True, dtype='bfloat16',
              max_model_len=limit, max_num_seqs=config.get("seqs", 64), enforce_eager=config.get("eager", True),
              block_size=16, num_gpu_blocks_override=config.get("blocks", 4096),
              max_num_batched_tokens=config.get("tokens", 4096),
              gpu_memory_utilization=config.get("memory", .5), enable_prefix_caching=True,
              seed=42, generation_config='vllm', disable_log_stats=False)

    def generate(batch, cap):
        options = [SamplingParams(n=8, seed=p['seed'], temperature=1., top_p=1., top_k=-1,
                                  max_tokens=min(cap, limit-len(p['ids'])), stop_token_ids=[0],
                                  logprobs=scores, detokenize=False) for p in batch]
        return llm.generate([dict(prompt_token_ids=p['ids']) for p in batch],
                            options, use_tqdm=False)

    import torch
    device = torch.cuda.get_device_name(0)
    print('GPU', device, flush=True)
    initialized = time.monotonic()
    scores = config.get('scores', [5])[0]
    generate(warm, 64)
    warmed = time.monotonic()
    runs = []
    for index, scores in enumerate(config.get('scores', [5])):
        reset = time.monotonic()
        llm.llm_engine.reset_prefix_cache()
        reset_time = time.monotonic() - reset
        panel_seed = config.get('panels', [42] * len(config.get('scores', [5])))[index]
        batch, _ = panel(rows, panel_seed)
        # Change submission order only. Never reseed by the new position.
        long_first = index in config.get('long_first', [])
        if long_first:
            batch = sorted(batch, key=lambda p: BUDGETS.index(p['budget']), reverse=True)
        run = _measure(llm, generate, batch)
        run.update(device=device, init=initialized-start, warm=warmed-initialized, reset=reset_time,
                   scores=scores, config=config, panel_seed=panel_seed, long_first=long_first)
        runs.append(run)
        print('Measured', scores, run['elapsed'], flush=True)
    return runs if config else runs[0]


def _measure(llm, generate, prompts):
    """Observe one finite batch without charging initialization to generation."""
    import threading
    import subprocess
    import hashlib
    from array import array

    # vLLM 0.11 V1 combines eight child outputs before returning a request.
    # Observe the underlying events before grouping, without changing sampling.
    core = llm.llm_engine.engine_core
    original = core.get_output
    events, gpu = [], []
    monitor = subprocess.Popen(
        ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
         '--format=csv,noheader,nounits', '-lms', '200'],
        stdout=subprocess.PIPE, text=True)

    def sample():
        for line in monitor.stdout:
            utilization, mib = map(float, line.split(','))
            gpu.append((time.monotonic()-t0, utilization, mib / 1024))

    def observe():
        batch = original()
        stats = batch.scheduler_stats
        events.append((time.monotonic()-t0, sum(len(o.new_token_ids) for o in batch.outputs),
                       sum(o.finish_reason is not None for o in batch.outputs),
                       stats.num_running_reqs if stats else None,
                       stats.num_waiting_reqs if stats else None))
        return batch

    core.get_output = observe
    t0 = time.monotonic()
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        results = generate(prompts, 1536)
        elapsed = time.monotonic()-t0
    finally:
        monitor.terminate()
        monitor.wait()
        thread.join()
        core.get_output = original
    answers = []
    for p, result in zip(prompts, results, strict=True):
        if list(result.prompt_token_ids) != p['ids'] or len(result.outputs) != 8:
            raise ValueError('Prompt or group mismatch')
        for a in result.outputs:
            # logprobs=0 must still return the sampled token at each position.
            if any(t not in step for t, step in zip(a.token_ids, a.logprobs, strict=True)):
                raise ValueError('Missing sampled score')
            fingerprint = hashlib.sha256(array('I', a.token_ids).tobytes()).hexdigest()
            answers.append(dict(example=p['example'], budget=p['budget'], index=a.index,
                                digest=fingerprint, length=len(a.token_ids), finish=a.finish_reason))
    return dict(elapsed=elapsed,
                prompts=prompts, answers=answers, events=events, gpu=gpu)


@app.local_entrypoint()
def main(setting: str = "", gpu: str = ""):
    """Save raw measurements locally before plotting so analysis needs no GPU."""
    if setting:
        from .tuning import settings
        config = settings(setting)
        if gpu:
            folder_name = gpu
            if gpu == 'L40S' and setting == 'matched_128':
                folder_name = 'L40S-128'
            elif gpu not in ('L4', 'L40S', 'A10') or setting != 'matched_baseline':
                raise ValueError('Unsupported 1C comparison')
            runs = benchmark.with_options(gpu=gpu).remote(config)
            folder = Path('artifacts/rl/1c') / folder_name / str(time.time_ns())
        else:
            runs = benchmark.remote(config)
            folder = Path('artifacts/rl/1b') / setting / str(time.time_ns())
        folder.mkdir(parents=True)
        for index, run in enumerate(runs):
            (folder / f'{index}.json').write_text(json.dumps(run))
            print(folder, index, run['scores'], run['elapsed'])
        return
    path = Path('artifacts/rl/1a') / f'{time.time_ns()}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    data = benchmark.remote()
    path.write_text(json.dumps(data))
    print(path, data['elapsed'], len(data['answers']))
