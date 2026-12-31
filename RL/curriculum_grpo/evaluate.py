"""Fill intermediate sampled panels from saved weights without training."""

import json
import time

import modal

from RL.full_cycle.evaluate_validation import score_panel
from RL.full_cycle.gpu import POOL, ROOT, initialize, refresh, runtime, volume
from RL.full_cycle.plan import cycle_plan


app = modal.App('sqlgen-curriculum-validation')
# The A10 image has no MySQL build dependencies. Only the launcher
# needs the verifier definition to pass its bound score method to the GPU.
if modal.is_local():
    from RL.hyperparameter_search.verifier import Judge, app as judge_app
    app.include(judge_app)


@app.function(image=runtime, gpu='A10', volumes={'/vol': volume}, timeout=3300,
              cpu=(2, 4), memory=16384, retries=0, single_use_containers=True)
def evaluate(score, run_id, digest):
    """Load each pass state, verify its manifest, then score 1,000 groups of eight."""
    import torch

    dest = ROOT.with_name('grpo-curriculum') / run_id
    manifest = json.loads((dest/'manifest.json').read_text())
    plan = cycle_plan(*(list(map(json.loads, p.read_text().splitlines()))
                        for p in (POOL, POOL.with_name('validation.jsonl'))))
    if manifest['digest'] != plan['digest'] or digest != plan['first_digest'] or len(plan['held']) != 1000:
        raise ValueError('Sampler, verifier and training manifests disagree')
    deadline = time.monotonic() + 3240

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError('Resume from committed validation shards')

    llm, model = initialize()
    for step in (24, 48, 72):
        saved = torch.load(dest/'checkpoints'/f'update-{step:03}.pt', weights_only=True,
                           map_location='cpu', mmap=True)
        if saved['update'] != step or saved['dataset_identity']['digest'] != manifest['digest']:
            raise ValueError('Unexpected checkpoint')
        model.load_state_dict(saved['model'])
        del saved
        if refresh(llm, model) != 123:
            raise ValueError('Incomplete weight refresh')
        summary = score_panel(llm, plan, score, dest, check, step=step)
        print('PANEL', step, summary, flush=True)


@app.function(image=runtime, timeout=4500, retries=0)
def orchestrate(ready, score, run_id):
    """Keep the handoff on Modal even if the laptop sleeps during verifier setup."""
    digest, seconds, fixtures = ready.remote()
    print('VERIFIER_READY', seconds, fixtures, flush=True)
    evaluate.remote(score, run_id, digest)


@app.local_entrypoint()
def main(run_id: str):
    """Score intermediate weights inside the specified curriculum volume folder."""
    if not run_id or not all(c.isalnum() or c == '-' for c in run_id):
        raise ValueError('Expected a run identifier')
    judge = Judge()
    job = orchestrate.spawn(judge.ready.hydrate(), judge.score.hydrate(), run_id)
    print('EVALUATION', job.object_id, flush=True)
    job.get()
