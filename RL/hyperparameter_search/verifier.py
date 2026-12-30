"""One warm MySQL registry for train and held-out scoring, isolated by split."""
import json
import time
import modal
from RL.baseline_goldilocks.common import TOKENIZER, volume
from RL.infrastructure_selection.part_a_inference.baseline import POOL
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.reward import judge_records
from RL.verifier.launch import image
from .plan import manifests

app = modal.App('sqlgen-hp-mysql')


@app.cls(image=image, volumes={'/vol':volume}, cpu=4, memory=12288, block_network=True,
         timeout=900, startup_timeout=2400, max_containers=1, scaledown_window=900, retries=0)
class Judge:
    @modal.enter()
    def setup(self):
        """Require a usable reference for every question before any GPU allocation."""
        from tempfile import TemporaryDirectory
        from transformers import PreTrainedTokenizerFast
        from RL.external_source_profile.final_business.export import frozen_rows
        from RL.verifier.service import Verifier, Limits
        t = time.monotonic()
        train, valid = [list(map(json.loads,p.read_text().splitlines()))
                        for p in (POOL,POOL.with_name('validation.jsonl'))]
        _,_,self.digest = manifests(train,valid)
        keys = {(r['verifier_split'],r['example_id']) for r in train+valid}
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER, local_files_only=True)
        self.cache = TemporaryDirectory()
        rows = list(frozen_rows({eid for _,eid in keys}))
        print('Loaded fixture inputs',len(rows),flush=True)
        self.engine = Verifier(rows,self.cache.name,Limits(workers=4,max_rows=20000))
        if set(self.engine.references)!=keys:
            raise ValueError(f'Incomplete reference coverage: {self.engine.coverage()["unavailable_reasons"]}')
        self.seconds = time.monotonic()-t

    @modal.method()
    def ready(self):
        return self.digest, self.seconds, len(self.engine.fixtures)

    @modal.method()
    def score(self, records, split='train'):
        return judge_records(self.engine,self.tokenizer,records,split)

    @modal.exit()
    def close(self):
        self.engine.close()
        self.cache.cleanup()
