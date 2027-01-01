"""Verify and scale the localized DPO arm without launching additional arms."""

from hashlib import sha256
import json
from pathlib import Path

import modal

from RL.baseline_goldilocks.common import volume,write_json
from RL.preference_sql.contrast.judge import Judge, app as original_judge_app
from RL.preference_sql.localized.worker import OUTPUT as PRIOR
from RL.verifier.launch import image
from .gpu import app as gpu_app, evaluate_scaled, mine, train_scaled
from .screen import ScreeningJudge, app as screen_app
from .select import selection
from .settings import MOUNT, OUTPUT, PAYLOAD

app = modal.App('sqlgen-localized-dpo-1000')
for component in (gpu_app,screen_app,original_judge_app):
    app.include(component)


@app.function(image=image.add_local_file(str(PAYLOAD),str(MOUNT)),cpu=4,memory=8192,
              timeout=420,volumes={'/vol':volume},block_network=True)
def freeze(through_wave):
    """Publish only a deterministic selection with full native provenance."""
    volume.reload()
    raw = MOUNT.read_bytes()
    original = json.loads((PRIOR/'selection.json').read_text())
    bundle = json.loads(raw)
    pool = selection(OUTPUT,original,bundle,sha256(raw).hexdigest(),through_wave)
    write_json(OUTPUT/f'audit-through-wave-{through_wave}.json',pool['audit'])
    path = OUTPUT/'selection.json'
    if pool['audit']['launchable']:
        if path.exists() and json.loads(path.read_text())!=pool:
            raise ValueError('A different training selection is already frozen')
        write_json(path,pool)
        selected = {row['example_id'] for row in pool['rows'] if row['bucket']!='replay'}
        write_json(OUTPUT/'verified-fixtures.json',dict(
            candidate_sha256=sha256(raw).hexdigest(),
            rows=[row for row in bundle['rows'] if row['example_id'] in selected],
            alternates=[row for row in bundle['alternates'] if row['example_id'].removesuffix(':alt') in selected]))
        identity = sha256(path.read_bytes()).hexdigest()
    else:
        identity = None
    volume.commit()
    keys = ('screened_questions','eligible_pairs','selected_pairs','eligible_skills','selected_skills',
            'selected_styles','selected_budgets','selected_modes','schema_families','replay_draws')
    return dict(identity=identity,**{k:pool['audit'][k] for k in keys})


def storage():
    return modal.Volume.from_name('sqlgen-sft-data',environment_name='main')


def stored(name):
    return json.loads(b''.join(storage().read_file(str(OUTPUT.relative_to('/vol')/name))))


def mining(wave, lanes, limit=0):
    judges = [ScreeningJudge(lane=i,lanes=lanes,wave=wave,limit=limit) for i in range(lanes)]
    receipts = [judge.ready.spawn() for judge in judges]
    work = [mine.spawn(judge.screen,ready.get(),lane,lanes,wave,limit)
            for lane,(judge,ready) in enumerate(zip(judges,receipts,strict=True))]
    print('SCALE_MINING_CALLS',wave,[c.object_id for c in work],flush=True)
    results = [call.get() for call in work]
    print('SCALE_MINED',wave,json.dumps([{k:r[k] for k in ('lane','rows','pairs','modes')} for r in results]),flush=True)
    return results


@app.local_entrypoint()
def main(stage: str='all', lanes: int=4):
    """Run a smoke, complete mining, or resume frozen training/evaluation."""
    if stage not in ('smoke','all','resume','evaluate','wave1','mining') or not 1<=lanes<=4:
        raise ValueError('Expected a stage and at most four mining lanes')
    if stage=='smoke':
        results = mining(0,1,32)
        if not results[0]['pairs']:
            raise ValueError('The native smoke did not produce a verified minimal repair')
        return
    if stage in ('all','wave1','mining'):
        if stage!='wave1':
            mining(0,lanes)
            proof = freeze.remote(0)
            print('SCALE_SELECTION',json.dumps(proof),flush=True)
        else:
            proof = {}
        if not proof.get('identity'):
            mining(1,lanes)
            proof = freeze.remote(1)
            print('SCALE_SELECTION',json.dumps(proof),flush=True)
        if stage=='mining' or not proof['identity']:
            return
    elif stage=='resume':
        raw = b''.join(storage().read_file(str(OUTPUT.relative_to('/vol')/'selection.json')))
        if not json.loads(raw)['audit']['launchable']:
            raise ValueError('Cannot resume without the selection coverage gate')
        proof = dict(identity=sha256(raw).hexdigest())

    judge = Judge()
    ready = judge.ready.spawn()
    if stage=='evaluate':
        trained = stored('arms/local_dpo/training.json')
    else:
        train = train_scaled.spawn(proof['identity'])
        print('SCALE_TRAIN_CALL',train.object_id,flush=True)
        trained = train.get()
        print('SCALE_TRAINED',trained['steps'],trained['checkpoints'],flush=True)
    ready.get()
    jobs = [(judge.score,trained,Path(path).stem,lane)
            for path in trained['checkpoints'] for lane in range(2)]
    for result in evaluate_scaled.starmap(jobs,order_outputs=False):
        print('SCALE_EVALUATION',json.dumps(result),flush=True)
