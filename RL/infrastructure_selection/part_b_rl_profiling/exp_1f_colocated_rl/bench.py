"""Matched sampler timings, no optimizer updates. Separate cold and warm calls."""
import copy
import json
from pathlib import Path
import time
import modal
from .gpu import initialize, runtime, volume, CHECKPOINT, POOL, load_policy, refresh
from .plan import panels
from .stream import generate

app = modal.App('sqlgen-1f-interface')
if modal.is_local():
    from .reward import app as verifier, Judge
    app.include(verifier)


@app.function(image=runtime, gpu='A10', volumes={'/vol':volume}, timeout=750,
              cpu=(2,4), memory=16384, retries=0, scaledown_window=2)
def measure(separate, score):
    """Run matched panels under one process setting, rotating collection order."""
    import torch
    llm, model = initialize(separate=separate)
    from vllm import SamplingParams
    from model.transformer_35m import TransformerConfig
    batch = panels([json.loads(line) for line in POOL.read_text().splitlines()])
    if model is not None:
        refresh(llm, model)
        ref = copy.deepcopy(model).requires_grad_(False)
    rows = []

    def trial(label, index):
        groups = copy.deepcopy(batch[index])
        if llm.llm_engine.reset_prefix_cache() is False:
            raise ValueError('Cache reset failed')
        start = time.monotonic()
        wait = 0
        if label in ('stream', 'overlap'):
            result = generate(llm, groups, index, score if label=='overlap' else None)
            if label=='overlap':
                wait = result['wait_s']
            lengths = [len(a['ids']) for g in groups for a in g['answers']]
        else:
            options = [SamplingParams(n=8, seed=g['seed'], temperature=1., top_p=1., top_k=-1,
                       max_tokens=min(1536,4096-len(g['ids'])), stop_token_ids=[0],
                       logprobs=5, detokenize=False) for g in groups]
            outputs = llm.generate([dict(prompt_token_ids=g['ids']) for g in groups],
                                   options, use_tqdm=False)
            lengths = [len(a.token_ids) for o in outputs for a in o.outputs]
        seconds = time.monotonic()-start-wait
        if len(lengths)!=512:
            raise ValueError('Missing answer')
        row = dict(mode=label, panel=index+1, seconds=seconds, wait=wait,
                   tokens=sum(lengths), longest=max(lengths), separate=separate)
        rows.append(row)
        print('TRIAL', json.dumps(row), flush=True)

    trial('warmup', 4)
    if separate:
        for i in (2,3):
            trial('original', i)
        state = torch.load(CHECKPOINT, weights_only=True, map_location='cpu', mmap=True)
        model = load_policy(state, TransformerConfig(**state['model_config']))
        ref = copy.deepcopy(model).requires_grad_(False)
        for i in (3,2):
            trial('resident', i)
    else:
        for i, order in [(2,['batch','stream','overlap']), (3,['overlap','stream','batch'])]:
            for mode in order:
                trial(mode, i)
    return rows


@app.local_entrypoint()
def main():
    """Save each arm immediately so interruptions cannot discard earlier timings."""
    folder = Path('artifacts/rl/1f/diagnostics')/str(time.time_ns())
    folder.mkdir(parents=True)
    print(folder, flush=True)
    judge = Judge()
    ready = judge.ready.spawn()
    rows = measure.remote(True, None)
    (folder/'separate.json').write_text(json.dumps(rows,indent=2))
    print('CPU ready', ready.get(), flush=True)
    rows = measure.remote(False, judge.score)
    (folder/'inprocess.json').write_text(json.dumps(rows,indent=2))
