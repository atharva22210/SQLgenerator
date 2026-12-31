"""Compare execution rewards, preserving paired questions across budgets."""
import json
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/rl')
BASE = ROOT/'curriculum_grpo/20261230-215828-curriculum/rechecked/baseline'
FINAL = ROOT/'gretel_grpo/20261231-gretel-t1-adaptive'
BUDGETS = ('zero', 'low', 'medium', 'high')


def counts(rows, field='rewards', *, historical=False):
    """Index eight binary draws by pair. Only archived panels can lack verdicts."""
    result = {}
    for row in rows:
        key = row['example'], row['budget']
        rewards = row[field]
        allowed = (0, 1, None) if historical else (0, 1)
        if key in result or len(rewards) != 8 or any(r not in allowed for r in rewards):
            raise ValueError(f'Invalid or duplicate group {key}')
        result[key] = None if None in rewards else sum(rewards)
    return result


def compare(models, pairs):
    """Compute Pass@1 over draws and Pass@8 over groups on identical pair keys."""
    summary = {}
    for name, panel in models.items():
        hits = [panel[key] for key in pairs]
        summary[name] = dict(correct=sum(hits), pass1=sum(hits)/(8*len(hits)),
                             pass8=sum(h > 0 for h in hits)/len(hits))
    return dict(pairs=len(pairs), models=summary)


def report(rows):
    """Join downloaded Qwen records to saved checkpoint draws and historical masks."""
    final = json.loads((FINAL/'probe-076-full.json').read_text())['records']
    ours = counts([dict(r, rewards=[a['reward'] for a in r['answers']]) for r in final])
    models = dict(ours=ours, qwen=counts(rows), fence_removed=counts(rows, 'normalized'))
    history = {}
    for step in ('000', '096'):
        saved = json.loads((BASE/f'probe-{step}-full.json').read_text())
        history[step] = counts([r for r in saved if r['source'] == 'unused_filtered_gretel'],
                               historical=True)
    questions = sorted({q for q, _ in ours})
    keys = [(q, b) for q in questions for b in BUDGETS]
    if len(keys) != 668 or any(set(p) != set(keys) for p in [*models.values(), *history.values()]):
        raise ValueError('Validation panel mismatch')
    matched = [k for k in keys if all(p[k] is not None for p in history.values())]
    # Resample questions together with all four budgets to preserve dependence.
    def interval(other):
        gaps = np.array([ours[k]-models[other][k] for k in keys]).reshape(-1, 4).mean(axis=1)/8
        draws = np.random.default_rng(42).choice(gaps, (10000, len(questions))).mean(axis=1)
        return np.quantile(draws, [.025, .975]).tolist()

    return dict(full=compare(models, keys),
                matched=compare(dict(models, sft1=history['000'], mixed=history['096']), matched),
                by_budget={b: compare(models, [k for k in keys if k[1] == b]) for b in BUDGETS},
                ours_minus_qwen_ci=interval('qwen'),
                ours_minus_fence_removed_ci=interval('fence_removed'),
                qwen_truncated=sum(r['truncated'] for r in rows))


if __name__ == '__main__':
    from RL.baseline_goldilocks.common import volume, write_json
    from .inference import DEST

    folder = ROOT/DEST.name
    for name in ('rewards.json', 'manifest.json', 'generation.json'):
        data = b''.join(volume.read_file(str(DEST/name).removeprefix('/vol')))
        write_json(folder/name, json.loads(data))
    result = report(json.loads((folder/'rewards.json').read_text()))
    write_json(folder/'comparison.json', result)
    print(json.dumps(result, indent=2))
