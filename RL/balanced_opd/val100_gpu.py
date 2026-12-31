"""GPU-only sampler for the frozen 100-question comparison."""

from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import time

import modal

from RL.baseline_goldilocks.common import volume
from RL.full_cycle.gpu import initialize, refresh, runtime, write_json
from .evaluation import pair_report, sample_panel

app=modal.App('sqlgen-balanced-opd-val100-gpu')
RUN=Path('/vol/sft/runs/sft1-balanced-opd-v3')
OUT=RUN/'val100-v1'
PAYLOAD=Path('/mnt/balanced-val100.json')
LOCAL_PAYLOAD=os.environ.get('SQLGEN_BALANCED_OPD_VAL100_PAYLOAD','/tmp/sqlgen-balanced-val100.json')
SEED=821052


def summarize(left,right):
    def collect(rows):
        completed=[r for r in rows if r['final_state']!='unresolved']
        answers=[a for r in completed for a in r['answers']]
        return dict(parseability=mean(a['parseable'] for a in answers),
                    truncation=mean(a['truncated'] for a in answers))
    summary=pair_report(left,right)
    if not summary['paired_scored']:
        return summary
    pairs=[(a,b) for a,b in zip(left,right,strict=True)
           if a['final_state']!='unresolved' and b['final_state']!='unresolved']
    for i,key in enumerate(('before','after')):
        stats=summary[key]
        stats.update(collect([pair[i] for pair in pairs]))
        stats['pass_at_8']=stats['solved']/len(pairs)
        stats['all_wrong']=len(pairs)-stats['solved']
        stats['all_correct']=stats['solved']-stats['mixed']
    return summary


@app.function(image=runtime.add_local_file(LOCAL_PAYLOAD,str(PAYLOAD)),gpu='A10',
              volumes={'/vol':volume},timeout=1100,retries=0,cpu=(2,4),memory=16384)
def evaluate(score,identity,deadline):
    import torch
    data=PAYLOAD.read_bytes()
    if sha256(data).hexdigest()!=identity:
        raise ValueError('Verifier and sampler use different prompt manifests')
    spec=json.loads(data)
    panel=spec['panel']
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=OUT/'manifest.json'
    if manifest.exists() and manifest.read_bytes()!=data:
        raise ValueError('Cached evaluation uses another manifest')
    result_path=OUT/'metrics.json'
    if result_path.exists():
        if not manifest.is_file():
            raise ValueError('Completed validation is missing its manifest')
        return json.loads(result_path.read_text())
    manifest.write_bytes(data)

    def check():
        if time.time()+30>=deadline:
            raise TimeoutError('Validation comparison hit its time cap')

    llm,student=initialize()
    if refresh(llm,student)!=123:
        raise ValueError('Original SFT-1 sampler parameters differ')
    base=sample_panel(llm,score,panel,8,OUT/'base.json',check)
    print('BASE_COMPLETE',flush=True)

    checkpoint=RUN/'step-08.pt'
    experiment=json.loads((RUN/'result.json').read_text())
    if experiment['checkpoint']!=str(checkpoint) or experiment['selected_step']!=8:
        raise ValueError('Requested checkpoint differs from the retention-selected checkpoint')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    if state['update']!=8 or state['settings']!=experiment['settings']:
        raise ValueError('Checkpoint metadata does not match the training run')
    student.load_state_dict(state['model'])
    del state
    if refresh(llm,student)!=123:
        raise ValueError('Distilled sampler parameters differ')
    distilled=sample_panel(llm,score,panel,8,OUT/'step08.json',check)
    comparison=dict(overall=summarize(base,distilled),sources={},budgets={})
    for field in ('source','budget'):
        for value in sorted({r[field] for r in panel}):
            comparison[field+'s'][value]=summarize([r for r in base if r[field]==value],
                                                   [r for r in distilled if r[field]==value])
    result=dict(sampled=len(panel),rollouts_per_condition=800,selection_seed=SEED,
                checkpoint=str(checkpoint),comparison=comparison)
    write_json(OUT/'metrics.json',result)
    volume.commit()
    return result
