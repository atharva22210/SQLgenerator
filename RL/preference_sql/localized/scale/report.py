"""Compare the scaled arm, the small localized pilot, and their common initializer."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import modal

from RL.preference_sql.localized.report import (fragment_metrics, index, key,
                                                 pass1_interval, sampled_metrics)
from .settings import OUTPUT


def read(path):
    return json.loads(path.read_text())


def fetch(remote, root, name):
    """Cache immutable run outputs, validating JSON before publishing locally."""
    path = root/name
    if not path.exists():
        raw = b''.join(remote.read_file(str(OUTPUT.relative_to('/vol')/name)))
        json.loads(raw)
        path.parent.mkdir(parents=True,exist_ok=True)
        part = path.with_suffix('.tmp')
        part.write_bytes(raw)
        part.replace(path)
    return read(path)


def baseline(held, development):
    """Reuse the exact held-out step-8 rollouts, regrades, and dev answers."""
    from tokenizers import Tokenizer
    from RL.external_source_profile.scoring import parseable

    initial = index(r for f in sorted(Path('/private/tmp/sqlgen-step8-sql-audit/pilot_08').glob('part-*.json'))
                    for r in read(f))
    fixed = Path('../external-rl-source-profile/artifacts/rl/balanced-opd/validation-1000/regrades.json')
    for row in read(fixed):
        if row['model']=='pilot_08' and row['reward'] is not None:
            answer = initial[key(row)]['answers'][row['rollout']]
            if answer['reward'] is not None or answer['reason'] != row['before']:
                raise ValueError('Regrade differs from the existing cached baseline')
            answer.update(reward=row['reward'],reason=row['after'])
    ids = {key(r) for r in development}
    dev = index(r for f in Path('/private/tmp/sqlgen-contrast-rpo/mined').glob('lane-*/part-*.json')
                for r in read(f) if key(r) in ids)
    tokenizer = Tokenizer.from_file('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    for row in dev.values():
        for answer in row['answers']:
            if 'parseable' not in answer:
                tokens = answer['ids']
                answer['parseable'] = parseable(tokenizer.decode(
                    tokens[:-1] if tokens[-1]==0 else tokens,skip_special_tokens=False))
    greedy = index(read(Path('artifacts/rl/sql-mined-preference/balanced-validation/distillation-step8-greedy.json'))['records'])
    if set(map(key,held))-initial.keys() or dev.keys()!=ids:
        raise ValueError('The previous baseline does not cover the same questions')
    return dict(heldout={'step8':initial}, development={'step8':dev}, greedy={'step8':greedy})


def add_model(models, label, records, held, dev):
    """Check exact order and membership of the frozen evaluation shards."""
    for kind,lanes in records.items():
        panel = dev if kind=='development' else held
        for lane,rows in enumerate(lanes):
            if list(map(key,rows))!=list(map(key,panel[lane::2])):
                raise ValueError(f'{label} {kind} does not use the exact held-out prompts')
        models[kind][label] = index(r for rows in lanes for r in rows)


def slices(panel):
    output = {'all':panel}
    for field in ('source','budget','family'):
        for value in sorted({r[field] for r in panel if field in r}):
            output[value] = [r for r in panel if r.get(field)==value]
    return output


def greedy_metrics(table, panel):
    usable = [k for k in map(key,panel) if all(r[k]['correct'] in (0,1) for r in table.values())]
    return dict(groups=len(usable),scores={model:mean(rows[k]['correct'] for k in usable)
                                         for model,rows in table.items()})


def main():
    root = Path('artifacts/rl/localized-dpo-1000')
    remote = modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
    names = ['selection.json','verified-fixtures.json','arms/local_dpo/training.json','fragment-scores.json']
    with ThreadPoolExecutor(max_workers=4) as pool:
        selected,fixtures,training,fragments = pool.map(lambda n:fetch(remote,root,n),names)
    selected_sha = sha256((root/'selection.json').read_bytes()).hexdigest()
    if (selected_sha!=training['identity']['selection_sha256'] or selected_sha!=fragments['selection_sha256']
            or fixtures['candidate_sha256']!=selected['audit']['candidate_sha256']):
        raise ValueError('The training, evaluation, or fragment receipts have different inputs')

    held = read(Path('artifacts/rl/sql-mined-preference/balanced-validation/panel.json'))['panel']
    dev = selected['development']
    models = baseline(held,dev)
    old = Path('artifacts/rl/localized-dpo/arms/local_dpo/validation')
    for step in (4,13):
        records = {kind:[read(old/f'step-{step:02}'/f'lane-{lane:02}'/(kind+'.json')) for lane in range(2)]
                   for kind in models}
        add_model(models,f'74-pair/step-{step:02}',records,held,dev)
    for checkpoint in map(lambda path:Path(path).stem,training['checkpoints']):
        files = [f'arms/local_dpo/validation/{checkpoint}/lane-{lane:02}/{kind}.json'
                 for kind in models for lane in range(2)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            loaded = dict(zip(files,pool.map(lambda n:fetch(remote,root,n),files),strict=True))
        records = {kind:[loaded[f'arms/local_dpo/validation/{checkpoint}/lane-{lane:02}/{kind}.json']
                         for lane in range(2)] for kind in models}
        add_model(models,f'1000-pair/{checkpoint}',records,held,dev)
    final = f"1000-pair/{Path(training['checkpoints'][-1]).stem}"
    result = dict(heldout={label:sampled_metrics(models['heldout'],rows) for label,rows in slices(held).items()},
                  development={label:sampled_metrics(models['development'],rows) for label,rows in slices(dev).items()},
                  greedy={label:greedy_metrics(models['greedy'],rows) for label,rows in slices(held).items()},
                  fragments=fragment_metrics(fragments),
                  cluster_bootstrap_final_pass1={r:pass1_interval(models['heldout'],held,final,r)
                                                for r in ('step8','74-pair/step-13','1000-pair/step-13')},
                  cluster_bootstrap_matched_13_pass1=pass1_interval(
                      models['heldout'],held,'1000-pair/step-13','74-pair/step-13'))
    (root/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    for group in ('heldout','development'):
        print(group,result[group]['all']['groups'])
        for model,row in result[group]['all']['scores'].items():
            print(model,[round(100*v,2) for v in row['pass_rates'].values()])


if __name__=='__main__':
    main()
