"""One warm MySQL registry for train and held-out scoring, isolated by split."""
import json
from pathlib import Path
import shutil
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
    gretel_only: bool = modal.parameter(default=False)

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
        selected = train + valid
        if self.gretel_only:
            from RL.full_cycle.plan import cycle_plan

            self.digest = cycle_plan(train,valid,gretel_only=True)['digest']
            selected = [row for row in selected if row['source'] == 'unused_filtered_gretel']
        else:
            _,_,self.digest = manifests(train,valid)
        keys = {(row['verifier_split'],row['example_id']) for row in selected}
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER, local_files_only=True)
        self.cache = TemporaryDirectory()
        # Verifier accepts a result only when the fixture, SQL, server version,
        # and query limits match its cache key. Copy to scratch so a missing
        # compatible entry can be rebuilt without altering the frozen release.
        published_cache = POOL.parent/'reference-cache'
        if self.gretel_only:
            for row in selected:
                relative = Path(row['reference_cache'])
                target = Path(self.cache.name)/relative.relative_to('reference-cache')
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(POOL.parent/relative,target)
        elif published_cache.is_dir():
            shutil.copytree(published_cache,self.cache.name,dirs_exist_ok=True)
        rows = list(frozen_rows({eid for _,eid in keys}))
        print('Loaded fixture inputs',len(rows),flush=True)
        self.engine = Verifier(rows,self.cache.name,Limits(workers=4,max_rows=20000))
        coverage = self.engine.coverage()
        if set(self.engine.references)!=keys:
            raise ValueError(f'Incomplete reference coverage: {coverage["unavailable_reasons"]}')
        print('Typed reference cache',coverage['cache'],flush=True)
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
