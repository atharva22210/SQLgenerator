"""Execute the saved Qwen draws against the frozen Gretel validation fixtures."""
import json
from tempfile import TemporaryDirectory

import modal

from RL.baseline_goldilocks.common import volume, write_json
from RL.verifier.launch import image
from .inference import DEST

app = modal.App('sqlgen-gretel-qwen-score')


def evaluate(engine, groups):
    """Return one strict and one fence-only verdict for every original draw."""
    from RL.external_source_profile.final_business.profile import guarded_batch
    from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.judgments import classify

    # Only execute the second version when removing a single fence changes it.
    for field in ('response', 'normalized_response'):
        pending = []
        for group in groups:
            for sample in group['rollouts']:
                if field != 'response' and sample[field] == sample['response']:
                    sample[field+'_reward'] = sample['response_reward']
                    continue
                item = dict(example_id=group['example'], rollout_id=sample['rollout_id'],
                            response=sample[field])
                pending.append((item, sample))
        for start in range(0, len(pending), 32):
            batch = pending[start:start+32]
            results = guarded_batch(engine, [i for i, _ in batch], 'validation', trace_retries=True)
            for (item, sample), result in zip(batch, results, strict=True):
                if any(item[k] != result[k] for k in ('example_id', 'rollout_id')):
                    raise ValueError('Verifier reordered draws')
                reward, reason = classify(item['response'], sample['truncated'], result)
                if reward not in (0, 1):
                    raise ValueError(f'Unavailable verdict for {item["rollout_id"]}: {reason}')
                sample[field+'_reward'] = reward
    return [dict(example=g['example'], budget=g['budget'],
                 rewards=[s['response_reward'] for s in g['rollouts']],
                 normalized=[s['normalized_response_reward'] for s in g['rollouts']],
                 truncated=sum(s['truncated'] for s in g['rollouts'])) for g in groups]


@app.function(image=image, volumes={'/vol': volume}, cpu=4, memory=12288,
              block_network=True, timeout=1200, scaledown_window=2)
def score():
    """Load only the 167 held-out databases and save compact ordered rewards."""
    from RL.external_source_profile.final_business.export import frozen_rows
    from RL.verifier.service import Verifier, Limits

    volume.reload()
    panel = json.loads((DEST/'panel.json').read_text())
    groups = [g for path in sorted((DEST/'generation').glob('batch-*.json'))
              for g in json.loads(path.read_text())['groups']]
    ids = {g['example'] for g in groups}
    if (len(ids) != 167 or len(groups) != 668 or any(len(g['rollouts']) != 8 for g in groups)
            or [dict(g, rollouts=None) for g in groups] != [dict(p, rollouts=None) for p in panel]):
        raise ValueError('Generation is incomplete or does not match the frozen prompts')
    with TemporaryDirectory() as tmp:
        engine = Verifier(list(frozen_rows(ids)), tmp, Limits(workers=4, max_rows=20000))
        try:
            if set(engine.references) != {('validation', eid) for eid in ids}:
                raise ValueError('Missing validation reference')
            records = evaluate(engine, groups)
        finally:
            engine.close()
    write_json(DEST/'rewards.json', records)
    volume.commit()
    return sum(sum(r['rewards']) for r in records)
