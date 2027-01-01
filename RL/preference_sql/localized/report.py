"""Pair all checkpoint metrics on identical prompts and summarize fragment drift."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

import modal

from RL.baseline_goldilocks.metrics import pass_at_k
from .worker import ARMS, OUTPUT


def key(row):
    return row['example'], row['budget']


def index(rows):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise ValueError(f'Duplicate validation prompt: {identity}')
        result[identity] = row
    return result


def complete(answers):
    return len(answers) == 8 and all(a['reward'] in (0, 1) for a in answers)


def sampled_metrics(models, panel):
    """Use a shared denominator for all models within a panel or slice."""
    planned = list(map(key, panel))
    shared = [k for k in planned if all(complete(records[k]['answers']) for records in models.values())]
    counts = {name: [sum(a['reward'] for a in model[k]['answers']) for k in shared]
              for name, model in models.items()}
    baseline = counts['step8']
    scores = {}
    for name, correct in counts.items():
        rows = models[name]
        answers = [a for k in shared for a in rows[k]['answers']]
        scores[name] = dict(pass_rates={str(k): mean(pass_at_k(c, 8, k) for c in correct)
                                       for k in (1, 4, 8)},
                            all_wrong=correct.count(0), all_correct=correct.count(8),
                            mixed=sum(0 < c < 8 for c in correct),
                            parseable=mean(a['parseable'] is True for a in answers),
                            truncation=mean(a['truncated'] for a in answers),
                            mean_reasoning_tokens=mean(a['reasoning_tokens'] for a in answers
                                                       if a['reasoning_tokens'] is not None),
                            recovered=sum(prev == 0 and now > 0 for prev, now in zip(baseline, correct)),
                            recovered_twice=sum(prev == 0 and now >= 2 for prev, now in zip(baseline, correct)),
                            lost=sum(prev > 0 and now == 0 for prev, now in zip(baseline, correct)))
    return dict(planned=len(planned), groups=len(shared), scores=scores)


def pass1_interval(models, panel, left, right):
    """Resample questions within source, retaining all budgets for each question."""
    strata = defaultdict(lambda: defaultdict(list))
    for row in panel:
        k = key(row)
        a, b = models[left][k]['answers'], models[right][k]['answers']
        if all(complete(model[k]['answers']) for model in models.values()):
            strata[row['source']][k[0]].append((sum(q['reward'] for q in a) -
                                               sum(q['reward'] for q in b)) / 8)
    clusters = [[(sum(v), len(v)) for v in src.values()] for src in strata.values()]
    rng = Random(4240)
    distribution = []
    for _ in range(6000):
        sampled = [pair for src in clusters for pair in rng.choices(src, k=len(src))]
        distribution.append(sum(x for x, _ in sampled) / sum(n for _, n in sampled))
    distribution.sort()
    return [distribution[150], distribution[-151]]


def fragment_interval(entries, deltas):
    """Paired uncertainty across prompts for rejected-context fragment scores."""
    by_question = defaultdict(list)
    for row, delta in zip(entries, deltas, strict=True):
        by_question[row['example']].append((delta, len(row['positions'][1])))
    units = [(sum(a for a, _ in values), sum(n for _, n in values))
             for values in by_question.values()]
    rng = Random(24651)
    estimates = []
    for _ in range(5000):
        drawn = rng.choices(units, k=len(units))
        estimates.append(sum(a for a, _ in drawn) / sum(n for _, n in drawn))
    estimates.sort()
    return [estimates[125], estimates[-126]]


def fragment_metrics(probe):
    """Measure changes per token and per fragment under each original history."""
    states = probe['states']
    output = {}
    for group, entries in probe['fragments'].items():
        result = {}
        intervals = {}
        counts = [sum(len(f['positions'][side]) for f in entries) for side in (0, 1)]
        comparisons = [(name, 'step8') for name in states if name != 'step8']
        for name in states:
            if name.startswith('local_dpo/'):
                step = name.split('/')[1]
                comparisons.extend((name, arm + '/' + step) for arm in ('full_dpo', 'chosen_control')
                                   if arm + '/' + step in states)
        for left, right in comparisons:
            deltas = [[a[side] - b[side] for a, b in zip(states[left][group], states[right][group], strict=True)]
                      for side in (0, 1)]
            result[left + ' minus ' + right] = {
                side: dict(nats_per_token=sum(d) / n, fragments_down=sum(v < 0 for v in d))
                for side, d, n in zip(('chosen', 'rejected'), deltas, counts, strict=True)}
            if left.startswith('local_dpo/') and right.startswith('full_dpo/'):
                intervals[left] = fragment_interval(entries, deltas[1])
        output[group] = dict(fragments=len(entries), tokens=counts, comparisons=result,
                             rejected_local_minus_full_intervals=intervals)
    return output


def main():
    """Download run artifacts, then use the previous step-8 scores for the baseline."""
    root = Path('artifacts/rl/localized-dpo')
    root.mkdir(parents=True, exist_ok=True)
    old = Path('artifacts/rl/sql-mined-preference/balanced-validation')
    previous = Path('../external-rl-source-profile/artifacts/rl/balanced-opd/validation-1000')
    remote = modal.Volume.from_name('sqlgen-sft-data', environment_name='main')
    remote_path = OUTPUT.relative_to('/vol')

    def pull(name):
        dest = root / name
        if not dest.exists():
            raw = b''.join(remote.read_file(str(remote_path / name)))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
        return json.loads(dest.read_text())

    training = {arm: pull(f'arms/{arm}/training.json') for arm in ARMS}
    audit = pull('selection.json')
    probe = pull('fragment-scores.json')
    if sha256((root / 'selection.json').read_bytes()).hexdigest() != probe['selection_sha256'] or any(
            row['identity']['selection_sha256'] != probe['selection_sha256'] for row in training.values()):
        raise ValueError('Fragment and evaluation checkpoints have different selections')
    held = json.loads((old / 'panel.json').read_text())['panel']
    dev = audit['development']
    base = index(r for f in sorted(Path('/private/tmp/sqlgen-step8-sql-audit/pilot_08').glob('part-*.json'))
                 for r in json.loads(f.read_text()))
    for fix in json.loads((previous / 'regrades.json').read_text()):
        if fix['model'] == 'pilot_08' and fix['reward'] is not None:
            answer = base[key(fix)]['answers'][fix['rollout']]
            if answer['reward'] is not None or answer['reason'] != fix['before']:
                raise ValueError('Step-8 regrade does not match the cached baseline')
            answer.update(reward=fix['reward'], reason=fix['after'])

    wanted = {key(r) for r in dev}
    mined = index(r for path in Path('/private/tmp/sqlgen-contrast-rpo/mined').glob('lane-*/part-*.json')
                  for r in json.loads(path.read_text()) if key(r) in wanted)
    # Mining kept the actual SQL tokens and native verdicts. Apply the
    # identical parser used by the new batch verifier for this baseline.
    from tokenizers import Tokenizer
    from RL.external_source_profile.scoring import parseable

    tokenizer = Tokenizer.from_file('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    for record in mined.values():
        for answer in record['answers']:
            if 'parseable' not in answer:
                ids = answer['ids']
                answer['parseable'] = parseable(tokenizer.decode(
                    ids[:-1] if ids[-1] == 0 else ids, skip_special_tokens=False
                ))

    records = dict(heldout={'step8': base}, development={'step8': mined},
                   greedy={'step8': index(json.loads((old / 'distillation-step8-greedy.json').read_text())['records'])})
    jobs = {}
    for arm, info in training.items():
        for checkpoint in map(lambda p: Path(p).stem, info['checkpoints']):
            model = f'{arm}/{checkpoint}'
            for kind in records:
                jobs[model, kind] = [f'arms/{arm}/validation/{checkpoint}/lane-{lane:02}/{kind}.json'
                                     for lane in (0, 1)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for (model, kind), paths in jobs.items():
            target = dev if kind == 'development' else held
            lanes = list(pool.map(pull, paths))
            for i, rows in enumerate(lanes):
                if list(map(key, rows)) != list(map(key, target[i::2])):
                    raise ValueError(f'{model} {kind} diverged from the frozen panel')
            records[kind][model] = index(r for rows in lanes for r in rows)

    def slices(panel):
        parts = {'all': panel}
        for field in ('source', 'budget', 'family'):
            for value in sorted({r[field] for r in panel if field in r}):
                parts[value] = [r for r in panel if r.get(field) == value]
        return parts

    def greedy(panel):
        shared = [k for k in map(key, panel)
                  if all(rows[k]['correct'] in (0, 1) for rows in records['greedy'].values())]
        return dict(groups=len(shared), scores={m: mean(rows[k]['correct'] for k in shared)
                                                 for m, rows in records['greedy'].items()})

    final = Path(training['local_dpo']['checkpoints'][-1]).stem
    comparison = {ref: pass1_interval(records['heldout'], held, f'local_dpo/{final}', ref)
                  for ref in ('step8', f'full_dpo/{final}', f'chosen_control/{final}')}
    out = dict(heldout={label: sampled_metrics(records['heldout'], rows) for label, rows in slices(held).items()},
               development={label: sampled_metrics(records['development'], rows)
                            for label, rows in slices(dev).items()},
               greedy={label: greedy(rows) for label, rows in slices(held).items()}, fragments=fragment_metrics(probe),
               cluster_bootstrap_local_pass1=comparison)
    (root / 'metrics.json').write_text(json.dumps(out, indent=2) + '\n')
    for label, value in out['heldout']['all']['scores'].items():
        print(label, value, 'greedy', out['greedy']['all']['scores'][label])


if __name__ == '__main__':
    main()
