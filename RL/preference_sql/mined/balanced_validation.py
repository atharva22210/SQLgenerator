"""Evaluate the mined preference checkpoint on a source-balanced frozen GRPO panel."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import time

import modal

from RL.baseline_goldilocks.common import digest,volume,write_json
from RL.hyperparameter_search.gpu import evaluate as greedy_evaluate
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.settings import BASELINE
from .evaluate import load_sampler
from .mining import sample
from .settings import LEARN_OUT

app=modal.App('sqlgen-balanced-mined-validation')
MOUNTED=Path('/mnt/sqlgen-balanced-validation-panel.json')
PRIOR=Path('/mnt/sqlgen-balanced-validation-prior.json')
OUT=LEARN_OUT/'balanced-validation-v1'


def key(row):
    return row['example'],row['budget']


def validate_controls(reference_digest):
    raw=MOUNTED.read_bytes()
    spec=json.loads(raw)
    whole=(BASELINE/'manifest.json').read_bytes()
    if sha256(whole).hexdigest()!=reference_digest or spec['baseline_manifest_sha256']!=reference_digest:
        raise ValueError('Validation panel differs from the frozen GRPO release')
    full=json.loads(whole)['panel']
    shop={r['example'] for r in full if r['source']=='shop_sql'}
    gretel=sorted({r['example'] for r in full if r['source']=='unused_filtered_gretel'})
    if len(shop)!=83 or len(gretel)!=167 or spec['sample_seed']!=42:
        raise ValueError('Unexpected source counts or sampling seed')
    chosen=shop|set(Random(42).sample(gretel,len(shop)))
    panel=[r for r in full if r['example'] in chosen]
    if spec['panel']!=panel or Counter(r['source'] for r in panel)!={'shop_sql':332,'unused_filtered_gretel':332}:
        raise ValueError('Sources, prompts, or generation seeds differ from the balanced panel')
    if spec['samples']!=8 or spec['temperature']!=1.0:
        raise ValueError('Unexpected sampling controls')
    old=PRIOR.read_bytes()
    if sha256(old).hexdigest()!=spec['reuse_manifest_sha256']:
        raise ValueError('Prior Shop rollout manifest changed')
    earlier=json.loads(old)
    lookup={key(r):r for r in panel}
    if (earlier['samples']!=spec['samples'] or earlier['temperature']!=spec['temperature'] or
            any(lookup.get(key(r))!=r or r['source']!='shop_sql' for r in earlier['panel'])):
        raise ValueError('Prior Shop rollouts used different prompts or seeds')
    old_out=LEARN_OUT/'shop-recovery-v1'/'preference'
    finished=json.loads((old_out/'finished.json').read_text())
    if finished['panel']!=spec['reuse_manifest_sha256'] or finished['checkpoint']!=spec['checkpoint_sha256']:
        raise ValueError('Saved Shop scores belong to another checkpoint or panel')
    old_records=[row for file in sorted(old_out.glob('part-*.json')) for row in json.loads(file.read_text())]
    if len(old_records)!=spec['reused_groups'] or list(map(key,old_records))!=list(map(key,earlier['panel'])):
        raise ValueError('Prior Shop rollout shards are incomplete')
    return sha256(raw).hexdigest(),spec,{key(r):r for r in old_records}


@app.function(image=runtime.add_local_file('/tmp/sqlgen-balanced-mined-validation/panel.json',str(MOUNTED))
              .add_local_file('/tmp/sqlgen-shop-recovery/panel.json',str(PRIOR)),
              gpu='A10',cpu=(2,4),memory=16384,timeout=1450,startup_timeout=360,volumes={'/vol':volume},
              retries=1,single_use_containers=True,scaledown_window=2)
def evaluate(score,reference_digest,lane):
    volume.reload()
    identity,spec,reused=validate_controls(reference_digest)
    panel=spec['panel'][lane::2]
    dest=OUT/f'lane-{lane}'
    finished=dest/'finished.json'
    if finished.exists():
        result=json.loads(finished.read_text())
        if result['panel_sha256']!=identity:
            raise ValueError('Unexpected cached evaluation panel')
        return result
    training=json.loads((LEARN_OUT/'arms/preference/training.json').read_text())
    checkpoint=Path(spec['checkpoint'])
    if training['identity']!=spec['training_identity'] or training['milestones'][-1]!=str(checkpoint) or digest(checkpoint)!=spec['checkpoint_sha256']:
        raise ValueError('Expected the saved mined DPO step-15 checkpoint')
    llm,_=load_sampler(checkpoint,training['identity'])
    deadline=time.monotonic()+20*60
    def check():
        if time.monotonic()>deadline:
            raise TimeoutError('Balanced validation reached its time cap')
    pending=[r for r in panel if key(r) not in reused]
    rows=dict(reused)
    for offset in range(0,len(pending),32):
        part=sample(llm,score,pending[offset:offset+32],dest/f'part-{offset:04}.json',check)
        rows.update((key(row),row) for row in part)
        print('BALANCED_VALIDATION_PROGRESS',lane,min(offset+32,len(pending)),len(pending),flush=True)
    write_json(dest/'sampled.json',[rows[key(r)] for r in panel])
    volume.commit()
    greedy=dest/'greedy.json'
    if not greedy.exists():
        # The preceding sampled shards remain durable if the greedy pass is preempted.
        greedy_rows=[]
        for offset in range(0,len(panel),64):
            check()
            path=dest/f'greedy-part-{offset:04}.json'
            if path.exists():
                part=json.loads(path.read_text())
            else:
                part=greedy_evaluate(llm,panel[offset:offset+64],score,detailed=True)
                write_json(path,part)
                volume.commit()
            greedy_rows.extend(part)
            print('BALANCED_GREEDY_PROGRESS',lane,len(greedy_rows),len(panel),flush=True)
        if list(map(key,greedy_rows))!=list(map(key,panel)):
            raise ValueError('Greedy results do not match the frozen panel')
        write_json(greedy,greedy_rows)
    result=dict(panel_sha256=identity,checkpoint_sha256=spec['checkpoint_sha256'],sampled=len(panel),new_sampled=len(pending))
    write_json(finished,result)
    volume.commit()
    return result
