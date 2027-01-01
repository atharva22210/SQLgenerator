"""Mine authentic step-8 completions across the four original prompts."""
from hashlib import sha256
import json
import time

import modal

from RL.baseline_goldilocks.common import TOKENIZER, volume, write_json
from RL.full_cycle.plan import CAPS
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.stream import generate
from RL.preference_sql.mined.evaluate import load_sampler
from RL.preference_sql.settings import INITIAL
from .settings import LOCAL, OUT, PAYLOAD, SAMPLES

app=modal.App('sqlgen-contrast-rpo-mine')


@app.function(image=runtime.add_local_file(LOCAL,str(PAYLOAD)),gpu='A10',cpu=(2,4),memory=16384,
              timeout=1500,startup_timeout=420,retries=0,volumes={'/vol':volume},single_use_containers=True)
def mine(score, receipt, lane, lanes):
    """Save each batch with exact token IDs and both verifier outcomes."""
    volume.reload()
    raw=PAYLOAD.read_bytes()
    if sha256(raw).hexdigest()!=receipt['candidate_sha256']:
        raise ValueError('Mining has a different candidate manifest')
    spec=json.loads(raw)
    panel=spec['prompts'][lane::lanes]
    llm,_=load_sampler(INITIAL)
    destination=OUT/'mined'/f'lane-{lane:02}'
    fields=('ids','reward','reason','fixture_reasons','fixture_rewards','both_wrong',
            'truncated','formatted','adherent','reasoning_tokens')
    start=time.monotonic()
    count=0
    for offset in range(0,len(panel),32):
        if time.monotonic()-start>1300:
            raise TimeoutError('Mining time cap reached')
        chunk=panel[offset:offset+32]
        part=destination/f'part-{offset:04}.json'
        if not part.exists():
            generate(llm,chunk,0,score,limit=CAPS,samples=SAMPLES)
            write_json(part,[dict(example=r['example'],budget=r['budget'],source=r['source'],
                                 answers=[{k:a[k] for k in fields} for a in r['answers']]) for r in chunk])
            volume.commit()
        saved=json.loads(part.read_text())
        if [(r['example'],r['budget']) for r in saved]!=[(r['example'],r['budget']) for r in chunk]:
            raise ValueError('Reused mining shard has different prompts')
        count+=len(saved)
        print('CONTRAST_MINED',lane,count,len(panel),flush=True)
    result=dict(lane=lane,rows=count,candidate_sha256=receipt['candidate_sha256'])
    write_json(destination/'finished.json',result)
    volume.commit()
    return result
