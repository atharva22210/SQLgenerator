"""Inference-only recovery check on previously all-wrong Shop SQL prompts."""
from hashlib import sha256
import json
from pathlib import Path
import time

import modal

from RL.baseline_goldilocks.common import digest,volume,write_json
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.settings import BASELINE
from RL.preference_sql.validation import read_baseline
from .evaluate import load_sampler
from .mining import sample
from .settings import LEARN_OUT

app=modal.App('sqlgen-shop-sql-recovery')
LOCAL='/tmp/sqlgen-shop-recovery/panel.json'
PAYLOAD=Path('/mnt/sqlgen-shop-recovery-panel.json')
OUT=LEARN_OUT/'shop-recovery-v1'
MODELS=('preference','chosen_only')


def key(row):
    return row['example'],row['budget']


@app.function(image=runtime.add_local_file(LOCAL,str(PAYLOAD)),gpu='A10',cpu=(2,4),memory=16384,timeout=1000,
              startup_timeout=360,volumes={'/vol':volume},retries=1,single_use_containers=True,scaledown_window=2)
def evaluate(score,reference_digest,model_name):
    volume.reload()
    raw=PAYLOAD.read_bytes()
    spec=json.loads(raw)
    manifest=(BASELINE/'manifest.json').read_bytes()
    if spec['validation_sha256']!=reference_digest or sha256(manifest).hexdigest()!=reference_digest:
        raise ValueError('Shop subset differs from frozen GRPO validation')
    full=json.loads(manifest)['panel']
    shop=[r for r in full if r['source']=='shop_sql']
    step8=read_baseline('pilot_08',full)
    unsolved={key(r) for r in step8 if r['source']=='shop_sql' and all(a['reward']==0 for a in r['answers'])}
    old_grpo={tuple(k) for k in spec['cohorts']['grpo_step120']}
    if unsolved!={tuple(k) for k in spec['cohorts']['opd_step8']} or len(old_grpo)!=242:
        raise ValueError('Previously unsolved cohort changed')
    panel=[r for r in shop if key(r) in unsolved|old_grpo]
    if panel!=spec['panel'] or len(panel)!=270 or spec['samples']!=8 or spec['temperature']!=1.0:
        raise ValueError('Unexpected Shop recovery panel or controls')
    training=json.loads((LEARN_OUT/'arms'/model_name/'training.json').read_text())
    ctrl=spec['checkpoints'][model_name]
    checkpoint=Path(ctrl['checkpoint'])
    if training['identity']!=ctrl['identity'] or training['milestones'][-1]!=str(checkpoint) or training['steps']!=15:
        raise ValueError('Expected the corrected final mined preference checkpoint')
    identity=dict(panel=sha256(raw).hexdigest(),checkpoint=digest(checkpoint),model=model_name)
    dest=OUT/model_name
    marker=dest/'identity.json'
    if marker.is_file() and json.loads(marker.read_text())!=identity:
        raise ValueError('Existing Shop shards use another checkpoint')
    write_json(marker,identity)
    volume.commit()
    llm,_=load_sampler(checkpoint,training['identity'])
    deadline=time.monotonic()+13*60
    def check():
        if time.monotonic()>deadline:
            raise TimeoutError('Shop recovery evaluation timed out')
    rows=[]
    for offset in range(0,len(panel),32):
        rows.extend(sample(llm,score,panel[offset:offset+32],dest/f'part-{offset:04}.json',check))
        print('SHOP_RECOVERY_PROGRESS',model_name,len(rows),len(panel),flush=True)
    outcome=dict(identity,groups=len(rows),complete=sum(all(a['reward'] in (0,1) for a in r['answers']) for r in rows))
    write_json(dest/'finished.json',outcome)
    volume.commit()
    return outcome
