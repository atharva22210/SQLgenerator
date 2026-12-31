"""Compare SFT-1 and the selected distillation checkpoint on locked RL prompts."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import shutil
from tempfile import TemporaryDirectory
import time

import modal

from RL.baseline_goldilocks.common import TOKENIZER, volume
from RL.full_cycle.gpu import POOL
from RL.full_cycle.plan import BUDGETS, cycle_plan
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.reward import judge_records
from RL.verifier.launch import image
from .val100_gpu import app as gpu_app, evaluate, LOCAL_PAYLOAD, PAYLOAD, SEED

app=modal.App('sqlgen-balanced-opd-val100')
app.include(gpu_app)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def draw(train,validation):
    """Choose each question once, with exact source and budget marginals."""
    frozen=cycle_plan(train,validation)
    variants={(r['example'],r['budget']):r for r in frozen['held']}
    rng=Random(SEED)
    panel=[]
    for source_index,source in enumerate(('shop_sql','unused_filtered_gretel')):
        ids=sorted(r['example_id'] for r in validation if r['source']==source)
        selected=rng.sample(ids,50)
        budgets=[budget for i,budget in enumerate(BUDGETS)
                 for _ in range(12+(i%2==source_index))]
        rng.shuffle(budgets)
        for question,budget in zip(selected,budgets,strict=True):
            panel.append(dict(variants[question,budget],split='validation',seed=SEED+len(panel)))
    rng.shuffle(panel)
    assert len({r['example'] for r in panel})==len(panel)==100
    assert set(Counter(r['budget'] for r in panel).values())=={25}
    assert set(Counter(r['source'] for r in panel).values())=={50}
    return dict(digest=frozen['digest'],seed=SEED,panel=panel)


@app.cls(image=image.add_local_file(LOCAL_PAYLOAD,str(PAYLOAD)),volumes={'/vol':volume},
         cpu=4,memory=8192,timeout=900,startup_timeout=480,block_network=True,
         scaledown_window=120,max_containers=1)
class Judge:
    @modal.enter()
    def load(self):
        from transformers import PreTrainedTokenizerFast
        from RL.external_source_profile.final_business.export import frozen_rows
        from RL.verifier.service import Limits,Verifier

        started=time.time()
        data=PAYLOAD.read_bytes()
        study=json.loads(data)
        validated=draw(rows(POOL),rows(POOL.with_name('validation.jsonl')))
        if study!=validated:
            raise ValueError('Local sample does not reproduce against frozen Modal validation')
        keys={r['example'] for r in study['panel']}
        fixtures=list(frozen_rows(keys))
        if {r['example_id'] for r in fixtures if r['verifier_split']=='validation'}!=keys:
            raise ValueError('Incomplete validation fixture coverage')
        self.cache=TemporaryDirectory()
        self.tokenizer=PreTrainedTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True)
        cache=Path(self.cache.name)/'validation'
        cache.mkdir()
        for row in fixtures:
            rel=Path(row['reference_cache'])
            if rel.parent!=Path('reference-cache/validation'):
                raise ValueError('Reference must be in the frozen validation cache')
            shutil.copyfile(POOL.parent/rel,cache/rel.name)
        self.engine=Verifier(fixtures,self.cache.name,Limits(workers=4,max_rows=20000))
        if set(self.engine.references)!={('validation',key) for key in keys}:
            raise ValueError(f'Incomplete native MySQL reference coverage: {self.engine.unavailable}')
        self.identity=sha256(data).hexdigest()
        self.stats=dict(registered=len(fixtures),fixtures=len(self.engine.fixtures),seconds=time.time()-started)

    @modal.method()
    def ready(self):
        return self.identity,self.stats

    @modal.method()
    def score(self,records,split='validation'):
        if split!='validation':
            raise ValueError('This comparison only scores validation rows')
        return judge_records(self.engine,self.tokenizer,records,split)

    @modal.exit()
    def close(self):
        if hasattr(self,'engine'):
            self.engine.close()
        if hasattr(self,'cache'):
            self.cache.cleanup()


@app.local_entrypoint()
def main():
    deadline=time.time()+17*60
    judge=Judge()
    identity,stats=judge.ready.remote()
    print('NATIVE_READY',json.dumps(stats),flush=True)
    job=evaluate.spawn(judge.score,identity,deadline)
    print('GPU_CALL',job.object_id,flush=True)
    try:
        result=job.get(timeout=max(1,deadline-time.time()))
    except modal.exception.TimeoutError:
        job.cancel(terminate_containers=True)
        raise
    print('VAL100_RESULT',json.dumps(result),flush=True)
