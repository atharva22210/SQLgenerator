"""Native two-fixture supervision and isolated frozen validation."""
from collections import defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import modal

from RL.baseline_goldilocks.common import TOKENIZER, volume, write_json
from RL.infrastructure_selection.part_a_inference.baseline import POOL
from RL.preference_sql.settings import BASELINE
from RL.verifier.launch import image
from .settings import LOCAL, OUT, PAYLOAD

app = modal.App('sqlgen-contrast-rpo-judge')


@app.cls(image=image.add_local_file(LOCAL,str(PAYLOAD)), cpu=8, memory=14336, timeout=600,
         startup_timeout=850, block_network=True, volumes={'/vol':volume}, max_containers=1,
         retries=0, scaledown_window=900)
class Judge:
    mining_only: bool = modal.parameter(default=False)
    scope_json: str = modal.parameter(default='[]')

    @modal.enter()
    def setup(self):
        from transformers import PreTrainedTokenizerFast
        from RL.balanced_opd.dataset import Encoder, jsonl
        from RL.external_source_profile.final_business.export import frozen_rows
        from RL.full_cycle.plan import cycle_plan
        from RL.preference_sql.build import audit_pairs
        from RL.verifier import service
        from RL.verifier.policy import equal, typed_row

        volume.reload()
        raw=PAYLOAD.read_bytes()
        bundle=json.loads(raw)
        train,held=[jsonl(path) for path in (POOL,POOL.with_name('validation.jsonl'))]
        if cycle_plan(train,held)['digest']!=bundle['rl_digest'] or sha256((BASELINE/'manifest.json').read_bytes()).hexdigest()!=bundle['validation_sha']:
            raise ValueError('Frozen data differs from the checked release')
        rows=bundle['rows']
        twins=bundle['alternates']
        if self.mining_only:
            previous=json.loads((OUT/'native-audit.json').read_text())
            if previous['candidate_sha256']!=sha256(raw).hexdigest():
                raise ValueError('Scoped mining requires the verified candidate release')
            scope=set(json.loads(self.scope_json))
            rows=[r for r in rows if r['split']=='train' and r['bucket']!='replay'
                  and (not scope or r['example_id'] in scope)]
            if scope and {r['example_id'] for r in rows}!=scope:
                raise ValueError('A supplemental prompt was outside the verified training scope')
            relevant={r['example_id']+':alt' for r in rows}
            twins=[r for r in twins if r['example_id'] in relevant]
            held=[]
        else:
            audit_pairs(rows,train+held,Encoder(TOKENIZER/'tokenizer.json'))
        self.scratch=TemporaryDirectory()
        cache=Path(self.scratch.name)
        (cache/'validation').mkdir()
        for row in held:
            source=Path(row['reference_cache'])
            shutil.copyfile(POOL.parent/source,cache/'validation'/source.name)
        frozen=list(frozen_rows({r['example_id'] for r in held}))
        self.engine=service.Verifier(rows+twins+frozen,cache,service.Limits(workers=8,max_rows=20000))
        self.tokenizer=PreTrainedTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True)
        if len(self.engine.references)!=len(rows)+len(twins)+len(held):
            unavailable=sorted(self.engine.unavailable.items())
            raise ValueError(f'Missing native fixture references: {unavailable[:12]}')
        families=defaultdict(list)
        for row in rows+twins:
            identifier=row['example_id']
            result=self.engine.references['train',identifier]
            expected=row['expected']
            if row['family']=='date_restraint':
                expected=[(date.fromisoformat(v),) for (v,) in expected]
            oracle=dict(columns=len(expected[0]),rows=[typed_row(tuple(r)) for r in expected])
            if not equal(oracle,result['result'],result['ordered'],result['order_indices']):
                raise ValueError(f'Python and MySQL disagree for {identifier}')
            if row['bucket']=='contrast':
                families[row['family_id'],identifier.endswith(':alt')].append((identifier,result))
        witnesses=0
        for family in families.values():
            for identifier,expected in family:
                for other,actual in family:
                    if identifier!=other:
                        if equal(expected['result'],actual['result'],expected['ordered'],expected['order_indices']):
                            raise ValueError(f'MySQL failed to distinguish {identifier} and {other}')
                        witnesses+=1
        service.ROW_ERRORS=service.ROW_ERRORS|{1051,1583}
        if self.mining_only:
            self.receipt=previous
            print('CONTRAST_SCOPED_NATIVE_READY',len(rows)+len(twins),witnesses,flush=True)
            return
        self.receipt=dict(candidate_sha256=sha256(raw).hexdigest(), native_oracles=len(rows)+len(twins),
                          directional_witnesses=witnesses, frozen_references=len(frozen))
        saved=OUT/'candidates.json'
        if saved.is_file() and saved.read_bytes()!=raw:
            raise ValueError('This run path already contains different candidates')
        saved.parent.mkdir(parents=True,exist_ok=True)
        saved.write_bytes(raw)
        write_json(OUT/'native-audit.json',self.receipt)
        volume.commit()
        print('CONTRAST_NATIVE_READY',json.dumps(self.receipt),flush=True)

    @modal.method()
    def ready(self):
        return self.receipt

    @modal.method()
    def score(self, records, split='train'):
        from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.reward import judge_records
        first,elapsed=judge_records(self.engine,self.tokenizer,records,split)
        if split=='validation':
            return first,elapsed
        second,sibling_elapsed=judge_records(self.engine,self.tokenizer,
            [(k,eid+':alt',budget,ids) for k,eid,budget,ids in records],split)
        for a,b in zip(first,second,strict=True):
            if a['key']!=b['key']:
                raise ValueError('Fixture twin changed rollout identity')
            outcomes=(a['reward'],b['reward'])
            a.update(fixture_rewards=outcomes,both_wrong=outcomes==(0,0),
                     fixture_reasons=(a['reason'],b['reason']))
            a['reward']=None if None in outcomes else int(outcomes==(1,1))
        return first,elapsed+sibling_elapsed

    @modal.exit()
    def cleanup(self):
        if hasattr(self,'engine'):
            self.engine.close()
        if hasattr(self,'scratch'):
            self.scratch.cleanup()
