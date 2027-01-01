"""Mine fresh SQL after a short, natural step-8 thinking prefix."""

import json

import modal

from RL.baseline_goldilocks.common import volume, write_json
from RL.full_cycle.plan import CAPS
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.mined.evaluate import load_sampler
from RL.preference_sql.settings import INITIAL
from .settings import OUT, SAMPLES, CONDITIONED_LOCAL, CONDITIONED_PAYLOAD

app=modal.App('sqlgen-contrast-rpo-conditioned-mining')


@app.function(image=runtime.add_local_file(CONDITIONED_LOCAL,str(CONDITIONED_PAYLOAD)),gpu='A10',cpu=(2,4),memory=16384,
              timeout=1300,startup_timeout=420,volumes={'/vol':volume},retries=0,single_use_containers=True)
def resample(score, receipt, lane, lanes, stage):
    """Target positive-budget training cells without a usable natural pair."""
    from vllm import SamplingParams

    volume.reload()
    bundle=json.loads(CONDITIONED_PAYLOAD.read_bytes())
    if stage not in ('conditioned','refined') or bundle['candidate_sha256']!=receipt['candidate_sha256']:
        raise ValueError('Conditional mining has a different audited candidate set')
    deck=bundle['panel']
    panel=deck[lane::lanes]
    dest=OUT/stage/f'lane-{lane:02}'
    print('CONTRAST_CONDITIONED_PLAN',lane,len(panel),len(deck),flush=True)
    llm,_=load_sampler(INITIAL)
    fields=('reward','reason','fixture_reasons','fixture_rewards','both_wrong','truncated','formatted',
            'adherent','reasoning_tokens')
    for offset in range(0,len(panel),32):
        path=dest/f'part-{offset:04}.json'
        batch=panel[offset:offset+32]
        if not path.exists():
            kwargs=[SamplingParams(n=SAMPLES,seed=p['seed']+(223000 if stage=='refined' else 123000),temperature=1.,
                                   max_tokens=CAPS[p['budget']]-len(p['prefix']),
                                   stop_token_ids=[0],detokenize=False) for p in batch]
            outputs=llm.generate([dict(prompt_token_ids=p['ids']+p['prefix']) for p in batch],kwargs,use_tqdm=False)
            tasks=[(f'{i}/{sample.index}',p['example'],p['budget'],p['prefix']+list(sample.token_ids))
                   for i,(p,r) in enumerate(zip(batch,outputs,strict=True)) for sample in r.outputs]
            judged={}
            for start in range(0,len(tasks),32):
                grades,_=score.remote(tasks[start:start+32])
                judged.update((g['key'],g) for g in grades)
            records=[dict(example=p['example'],budget=p['budget'],source=p['source'],
                          original_thinking_sentence=p['original_thinking_sentence'],answers=[]) for p in batch]
            for key,eid,budget,ids in tasks:
                i,j=map(int,key.split('/'))
                result=judged[key]
                records[i]['answers'].append(dict(ids=ids,sample_mode='natural_prefix',
                                                   **{k:result[k] for k in fields}))
            write_json(path,records)
            volume.commit()
        print('CONTRAST_CONDITIONED',lane,min(offset+32,len(panel)),len(panel),flush=True)
    result=dict(lane=lane,candidate_sha256=receipt['candidate_sha256'],rows=len(panel))
    write_json(dest/'finished.json',result)
    volume.commit()
    return result
