"""Score the frozen full validation set from update 96 without a learner."""

import json
import time

from .diagnostics import sampled_summary
from .gpu import POOL, ROOT, app, initialize, probe, refresh, runtime, volume, write_json
from .plan import cycle_plan


def pair(row):
    return row['example'], row['budget']


@app.function(image=runtime, gpu='A10', volumes={'/vol': volume}, timeout=1500,
              cpu=(2, 4), memory=16384, retries=0, single_use_containers=True)
def score_validation(score, run_id, verifier_digest, deadline):
    """Run eight temperature-one samples per held-out question-budget pair."""
    import torch

    def check():
        if time.time() + 30 >= deadline:
            raise TimeoutError('Validation reached its time cap')

    dest = ROOT / run_id
    manifest = json.loads((dest / 'manifest.json').read_text())
    plan = cycle_plan(*(list(map(json.loads, path.read_text().splitlines()))
                        for path in (POOL, POOL.with_name('validation.jsonl'))))
    saved = torch.load(dest / 'latest.pt', map_location='cpu', weights_only=True, mmap=True)
    if (saved['update'] != 96 or manifest['digest'] != plan['digest']
            or saved['dataset_identity']['digest'] != plan['digest']
            or plan['first_digest'] != verifier_digest or len(plan['held']) != 1000):
        raise ValueError('The checkpoint, validator and frozen validation panel disagree')
    check()
    llm, model = initialize()
    model.load_state_dict(saved['model'])
    del saved
    if refresh(llm, model) != 123:
        raise ValueError('Sampler weight refresh was incomplete')

    return score_panel(llm, plan, score, dest, check)


def score_panel(llm, plan, score, dest, check, *, step=96):
    """Score one loaded checkpoint using baseline seeds, isolating shards by update."""
    prefix = f'probe-{step:03}'
    shard_dir = 'validation-sample-shards' if step == 96 else f'validation-sample-shards-{step:03}'

    def score_part(path, panel):
        """Commit complete shards so a restart preserves finished samples."""
        if path.is_file():
            result = json.loads(path.read_text())
        else:
            result = probe(llm, panel, score, step, check)
            write_json(path, result)
            volume.commit()
        records = result['records']
        if [pair(row) for row in records] != [pair(row) for row in panel]:
            raise ValueError('Sampled validation shard has a different prompt order')
        print('SCORED', path.name, json.dumps(result['summary']), flush=True)
        return records

    # Keep the original order, seeds and batch size for the matched SFT-1 slice.
    matched = score_part(dest / f'{prefix}.json', plan['probe'])
    indexed = {pair(row): row for row in matched}
    remaining = [dict(row, seed=row['seed'] + 25000)
                 for row in plan['held'] if pair(row) not in indexed]
    for start in range(0, len(remaining), 64):
        check()
        path = dest / shard_dir / f'{start:04}.json'
        records = score_part(path, remaining[start:start + 64])
        indexed.update((pair(row), row) for row in records)
    records = [indexed[pair(row)] for row in plan['held']]
    result = dict(summary=sampled_summary(records), records=records)
    write_json(dest / f'{prefix}-full.json', result)
    volume.commit()
    return result['summary']
