"""Audit disjointness and grade only synthetic teacher checks and frozen RL eval."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import modal

from RL.baseline_goldilocks.common import TOKENIZER, volume
from RL.full_cycle.plan import cycle_plan
from RL.infrastructure_selection.part_a_inference.baseline import POOL
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.reward import judge_records
from RL.verifier.launch import image

from .settings import LOCAL_PAYLOAD, PAYLOAD

app = modal.App('sqlgen-balanced-opd-judge')


@app.cls(image=image.add_local_file(LOCAL_PAYLOAD,str(PAYLOAD)),
         volumes={'/vol':volume}, cpu=4, memory=8192, timeout=900, startup_timeout=480,
         block_network=True, max_containers=1, retries=0)
class Judge:
    @modal.enter()
    def setup(self):
        from transformers import PreTrainedTokenizerFast
        from RL.balanced_opd.dataset import Encoder, audit
        from RL.balanced_opd.build import lexical_overlaps
        from RL.external_source_profile.final_business.export import cached_references, frozen_rows
        from RL.external_source_profile.final_business.settings import ROOT
        from RL.verifier.policy import equal, typed_row
        from RL.verifier.service import Verifier, Limits

        started=time.time()
        payload=PAYLOAD.read_bytes()
        spec=json.loads(payload)
        train,held=[list(map(json.loads,p.read_text().splitlines()))
                    for p in (POOL,POOL.with_name('validation.jsonl'))]
        plan=cycle_plan(train,held)
        if spec['rl_digest']!=plan['digest'] or spec['verifier_digest']!=plan['first_digest']:
            raise ValueError('Frozen RL data differs from disjointness manifest')
        audit(spec['rows'],train+held,Encoder(TOKENIZER/'tokenizer.json'))
        if lexical_overlaps(spec['rows'],train+held):
            raise ValueError('A distillation question is too close to frozen RL')
        ids={r['example'] for r in spec['evaluation']}
        existing=list(frozen_rows(ids))
        if {r['example_id'] for r in existing}!=ids:
            raise ValueError('Incomplete frozen RL evaluation fixture coverage')
        self.tokenizer=PreTrainedTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True)
        self.cache=TemporaryDirectory()
        cache=Path(self.cache.name)
        for row in existing:
            relative=Path(row['reference_cache'])
            if relative.parent != Path('reference-cache')/row['verifier_split']:
                raise ValueError('Unexpected cache path')
            src=POOL.parent/relative
            if src.is_file():
                target=cache/row['verifier_split']/src.name
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src,target)
        reserved=[row for row in spec['rows'] if row['purpose'] in ('anchor','retention')]
        synthetic=[row for row in spec['rows'] if row['purpose'] in ('target','teacher_gate')]
        counterfactuals=spec['counterfactuals']
        if {row['example_id']+':counterfactual' for row in synthetic}!={row['example_id'] for row in counterfactuals}:
            raise ValueError('Counterfactual fixture identities differ from original prompts')
        for field in ('example_id','fixture','database_id','schema_fingerprint'):
            forbidden={row.get(field) for row in train+held if row.get(field)}
            if any(row.get(field) in forbidden for row in reserved+synthetic):
                raise ValueError(f'Distillation records overlap frozen RL {field}')
        validation=json.loads((ROOT/'screening-queue.json').read_text())
        if not validation['coverage_complete'] or validation['unresolved']:
            raise ValueError('Original screening did not close its provenance audit')
        archived=[]
        for shard in {r['screen_shard'] for r in reserved}:
            directory=ROOT/'screen'/shard
            archived.extend(dict(json.loads(line),screen_directory=str(directory))
                            for line in (directory/'accepted.jsonl').read_text().splitlines())
        certified={r['example_id']:r for r in archived}
        for row in reserved:
            source=certified[row['example_id']]
            for field in ('fixture','reference_sql','question','mysql_schema','final_validation','verifier_split'):
                if source[field]!=row[field]:
                    raise ValueError(f'Reserve differs from screened source in {field}')
        reference_rows=[dict(certified[r['example_id']],screen_split='train',split='train') for r in reserved]
        references=cached_references(reference_rows)
        for relative,record in references.values():
            dest=cache/relative.relative_to('reference-cache')
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(json.dumps(record))
        checks=synthetic+counterfactuals
        self.engine=Verifier(existing+reserved+checks,cache,Limits(workers=4,max_rows=20000))
        if len(self.engine.references)!=len(existing)+len(reserved)+len(checks):
            missing=Counter(self.engine.unavailable.values())
            raise ValueError(f'Incomplete execution references: {missing}')
        for row in reserved:
            entry=self.engine.references[('train',row['example_id'])]
            expected=references[row['example_id']][1]['result']
            if not equal(expected,entry['result'],entry['ordered'],entry['order_indices']):
                raise ValueError(f"Archived and current MySQL results disagree for {row['example_id']}")
        for row in checks:
            entry=self.engine.references[('train',row['example_id'])]
            oracle=dict(columns=len(row['expected'][0]),rows=[typed_row(r) for r in row['expected']])
            if not equal(oracle,entry['result'],entry['ordered'],entry['order_indices']):
                raise ValueError(f"Python and native MySQL result differ for {row['example_id']}")
            answer=dict(example_id=row['example_id'],rollout_id='mutation-audit',
                        response=f"<sql>\n{row['mutant']}\n</sql>")
            outcome=self.engine.verify_one(answer,'train')
            if outcome['reward']!=0 or outcome['execution_status']!='mismatched':
                raise ValueError(f"Expected an executable mutation with a different result for {row['example_id']}")
        self.identity=sha256(payload).hexdigest()
        self.summary=dict(checked_rl=len(train)+len(held),native_reserve=len(reserved),native_oracle=len(checks), mutations_rejected=len(checks),
                          fixtures=len(self.engine.fixtures),seconds=time.time()-started)

    @modal.method()
    def ready(self):
        return self.identity,self.summary

    @modal.method()
    def score(self,records,split='train'):
        return judge_records(self.engine,self.tokenizer,records,split)

    @modal.exit()
    def close(self):
        self.engine.close()
        self.cache.cleanup()
