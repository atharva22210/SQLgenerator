"""Use paired native fixtures for authored references and every sampled answer."""
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import modal

from RL.baseline_goldilocks.common import TOKENIZER,volume,write_json
from RL.infrastructure_selection.part_a_inference.baseline import POOL
from RL.preference_sql.settings import BASELINE
from RL.verifier.launch import image
from .settings import ANCHOR_LOCAL,ANCHOR_OUT,ANCHOR_PAYLOAD,LOCAL,OUT,PAYLOAD

app=modal.App('sqlgen-mined-preference-verifier')


@app.cls(image=image.add_local_file(LOCAL,str(PAYLOAD)).add_local_file(ANCHOR_LOCAL,str(ANCHOR_PAYLOAD)),cpu=8,memory=14336,timeout=600,
         startup_timeout=850,block_network=True,volumes={'/vol':volume},max_containers=1,
         retries=0,scaledown_window=700)
class Judge:
    mode: str = modal.parameter(default='main')

    @modal.enter()
    def setup(self):
        from transformers import PreTrainedTokenizerFast
        from RL.balanced_opd.dataset import Encoder,jsonl
        from RL.full_cycle.plan import cycle_plan
        from RL.preference_sql.build import audit_pairs
        from RL.verifier import service
        from RL.verifier.policy import equal,typed_row

        volume.reload()
        if self.mode not in ('main','anchors','combined'):
            raise ValueError('Unknown mined verifier panel')
        candidate_path=ANCHOR_PAYLOAD if self.mode=='anchors' else PAYLOAD
        run=ANCHOR_OUT if self.mode=='anchors' else OUT
        raw=candidate_path.read_bytes()
        bundle=json.loads(raw)
        train,held=[jsonl(p) for p in (POOL,POOL.with_name('validation.jsonl'))]
        if (len(train),len(held))!=(1481,250) or cycle_plan(train,held)['digest']!=bundle['rl_digest']:
            raise ValueError('Wrong protected RL manifest')
        if sha256((BASELINE/'manifest.json').read_bytes()).hexdigest()!=bundle['validation_sha']:
            raise ValueError('Frozen validation digest changed')
        rows=bundle['rows']; twins=bundle['alternates']
        if self.mode=='combined':
            extra=ANCHOR_PAYLOAD.read_bytes()
            if (ANCHOR_OUT/'candidates.json').read_bytes()!=extra:
                raise ValueError('Retention extension differs from the verified mining input')
            ext=json.loads(extra)
            rows=rows+ext['rows']; twins=twins+ext['alternates']
        audit_pairs(rows,train+held,Encoder(TOKENIZER/'tokenizer.json'))
        self.scratch=TemporaryDirectory()
        cache=Path(self.scratch.name)
        for row in held:
            relative=Path(row['reference_cache'])
            if relative.parent!=Path('reference-cache/validation'):
                raise ValueError('Bad reference namespace')
            target=cache/'validation'/relative.name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(POOL.parent/relative,target)
        from RL.external_source_profile.final_business.export import frozen_rows
        frozen=list(frozen_rows({r['example_id'] for r in held}))
        self.tokenizer=PreTrainedTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True)
        self.engine=service.Verifier(rows+twins+frozen,cache,service.Limits(workers=8,max_rows=20000))
        if len(self.engine.references)!=len(rows)+len(twins)+250:
            raise ValueError(f'Incomplete reference coverage: {self.engine.unavailable}')
        for row in rows+twins:
            result=self.engine.references['train',row['example_id']]
            expected=row['expected']
            if row['family']=='date_restraint':
                expected=[(date.fromisoformat(value),) for (value,) in expected]
            oracle=dict(columns=len(expected[0]),rows=[typed_row(tuple(a)) for a in expected])
            if not equal(oracle,result['result'],result['ordered'],result['order_indices']):
                raise ValueError(f"Oracle mismatch in native MySQL for {row['example_id']}")
        service.ROW_ERRORS=service.ROW_ERRORS|{1051,1583}
        self.ready_record=dict(dataset_sha256=sha256(raw).hexdigest(),verified_candidates=len(rows),
            native_oracle_checks=len(rows)+len(twins),frozen_refs=len(frozen),fixture_databases=len(self.engine.fixtures))
        run.mkdir(parents=True,exist_ok=True)
        prior=run/'candidates.json'
        if prior.is_file() and prior.read_bytes()!=raw:
            raise ValueError('Prior mining shards use a different candidate set')
        if not prior.is_file():
            prior.write_bytes(raw)
        if self.mode!='combined':
            write_json(run/'native-audit.json',self.ready_record)
        volume.commit()
        print('MINED_NATIVE_READY',json.dumps(self.ready_record),flush=True)

    @modal.method()
    def ready(self):
        return self.ready_record

    @modal.method()
    def score(self, records, split='train'):
        from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.reward import judge_records
        before,seconds=judge_records(self.engine,self.tokenizer,records,split)
        if split=='validation':
            return before,seconds
        other,extra=judge_records(self.engine,self.tokenizer,[(k,eid+':alt',budget,ids) for k,eid,budget,ids in records],split)
        for a,b in zip(before,other,strict=True):
            if a['key']!=b['key']:
                raise ValueError('Mined results lost rollout identity')
            verdicts=(a['reward'],b['reward'])
            a['both_wrong']=verdicts==(0,0)
            a['fixture_rewards']=verdicts
            if None in verdicts:
                a['reward']=None
            else:
                a['reward']=int(verdicts==(1,1))
        return before,seconds+extra

    @modal.exit()
    def close(self):
        if hasattr(self,'engine'):
            self.engine.close()
        if hasattr(self,'scratch'):
            self.scratch.cleanup()
