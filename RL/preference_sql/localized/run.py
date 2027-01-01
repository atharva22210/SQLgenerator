"""Execute the locked three-arm localized SQL preference pilot on Modal."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import modal

from RL.baseline_goldilocks.common import TOKENIZER, volume, write_json
from RL.full_cycle.plan import BUDGETS
from RL.preference_sql.contrast.judge import Judge, app as judge_app
from RL.preference_sql.contrast.settings import OUT as ORIGINAL, STYLES
from RL.preference_sql.contrast.train import check_provenance
from RL.verifier.launch import image
from .pairs import edit_pair
from .worker import ARMS, OUTPUT, app as gpu_app, evaluate_locked, stored_training, train_locked

app = modal.App('sqlgen-localized-dpo')
app.include(judge_app)
app.include(gpu_app)
PAYLOAD = Path('/mnt/localized-dpo-pairs.json')
LOCAL = '/private/tmp/sqlgen-localized-dpo-pairs.json'


@app.function(image=image.add_local_file(LOCAL, str(PAYLOAD)), cpu=2, memory=4096,
              timeout=800, volumes={'/vol': volume})
def verify(score, receipt):
    """Rebuild the edits against the archived rows, then score on both fixtures."""
    from tokenizers import Tokenizer

    volume.reload()
    candidate = json.loads(PAYLOAD.read_text())
    base = (ORIGINAL / 'selection.json').read_bytes()
    if sha256(base).hexdigest() != candidate['audit']['base_selection_sha256']:
        raise ValueError('The localized pairs do not derive from the original selection')
    original = json.loads(base)
    if receipt != json.loads((ORIGINAL / 'native-audit.json').read_text()):
        raise ValueError('The judge loaded a different frozen release')
    if candidate['development'] != original['development']:
        raise ValueError('The development panel changed')
    archive = json.loads((ORIGINAL / 'candidates.json').read_text())
    cases = {r['example_id']: r for r in archive['rows']}
    initial = {r['example_id']: r for r in original['rows']}
    tokenizer = Tokenizer.from_file(str(TOKENIZER / 'tokenizer.json'))
    for row in candidate['rows']:
        eid = row['example_id']
        if row['bucket'] == 'replay':
            if row != initial[eid]:
                raise ValueError('A replay context changed')
            continue
        if eid in initial:
            source = initial[eid]
        else:
            if eid not in candidate['audit']['supplemental'] or cases[eid]['bucket'] != 'contrast':
                raise ValueError('The repair was outside the approved candidate release')
            source = dict(row, chosen_sql=cases[eid]['reference_sql'])
        if edit_pair(source, tokenizer) != row:
            raise ValueError(f'The submitted edit cannot be reproduced for {eid}')
    provenance = [dict(row, chosen_sql=cases[row['example_id']]['reference_sql'])
                  if row['bucket'] != 'replay' else row for row in candidate['rows']]
    check_provenance(dict(rows=provenance, audit=original['audit']))

    rows = [r for r in candidate['rows'] if r['bucket'] != 'replay']
    verdicts = []
    for offset in range(0, len(rows), 16):
        chunk = rows[offset:offset + 16]
        records = [(i, r['example_id'], r['budget'], r[side + '_ids'])
                   for i, (r, side) in enumerate((r, side) for r in chunk for side in ('chosen', 'rejected'))]
        verdicts.extend(score.remote(records, 'train')[0])
    accepted, rejected, native = set(), {}, {}
    for i, row in enumerate(rows):
        positive, negative = verdicts[2*i:2*i+2]
        eid = row['example_id']
        native[eid] = dict(chosen=list(positive['fixture_rewards']), rejected=list(negative['fixture_rewards']),
                           rejected_reasons=list(negative['fixture_reasons']))
        observed_negative = tuple(negative['fixture_rewards'])
        if tuple(positive['fixture_rewards']) == (1, 1) and observed_negative == tuple(row['fixture_rewards']):
            accepted.add(eid)
        else:
            rejected[eid] = native[eid]
    candidate['rows'] = [r for r in candidate['rows']
                         if r['bucket'] == 'replay' or r['example_id'] in accepted]
    pairs = [r for r in candidate['rows'] if r['bucket'] != 'replay']
    count = Counter((r['style'], r['budget']) for r in pairs)
    audit = dict(accepted=len(pairs), screened=len(rows), rejected=rejected,
                 cells={'/'.join(k): v for k, v in sorted(count.items())},
                 by_component=dict(Counter(r['decision_component'] for r in pairs)), verdicts=native)
    candidate['audit']['native'] = audit
    if len(pairs) < 48 or any(count[s, b] < 3 for s in STYLES for b in BUDGETS):
        raise ValueError(f'Insufficient verified original-budget coverage: {audit["cells"]}')
    selection = OUTPUT / 'selection.json'
    if selection.exists() and json.loads(selection.read_text()) != candidate:
        raise ValueError('The persisted ablation selection differs from native verification')
    write_json(selection, candidate)
    identity = sha256(selection.read_bytes()).hexdigest()
    volume.commit()
    return dict(selection_sha256=identity, accepted=len(pairs), cells=audit['cells'],
                screened=len(rows), by_component=audit['by_component'])


@app.local_entrypoint()
def main(stage: str = 'all'):
    """Verify, train, and evaluate this small experiment in bounded stages."""
    if stage not in ('all', 'audit', 'resume', 'evaluate'):
        raise ValueError('Stage must be all, audit, resume or evaluate')
    judge = Judge()
    startup = judge.ready.spawn()
    if stage == 'evaluate':
        training = stored_training()
    else:
        if stage == 'resume':
            remote = modal.Volume.from_name('sqlgen-sft-data', environment_name='main')
            raw = b''.join(remote.read_file(str(OUTPUT.relative_to('/vol') / 'selection.json')))
            if not json.loads(raw)['audit']['native']['accepted']:
                raise ValueError('Cannot resume without the completed native preflight')
            proof = dict(selection_sha256=sha256(raw).hexdigest())
        else:
            proof = verify.remote(judge.score, startup.get())
        print('LOCALIZED_NATIVE', json.dumps(proof), flush=True)
        if stage == 'audit':
            return
        calls = [train_locked.spawn(arm, proof['selection_sha256']) for arm in ARMS]
        print('LOCALIZED_TRAIN_CALLS', [call.object_id for call in calls], flush=True)
        training = [call.get() for call in calls]
    startup.get()
    if len({item['steps'] for item in training}) != 1:
        raise ValueError('Matched arms have different update counts')

    jobs = [(judge.score, row, Path(row['checkpoints'][i]).stem, lane, 2)
            for i in (0, -1) for row in training for lane in (0, 1)]
    for item in evaluate_locked.starmap(jobs, order_outputs=False):
        print('LOCALIZED_EVALUATION', json.dumps(item), flush=True)
