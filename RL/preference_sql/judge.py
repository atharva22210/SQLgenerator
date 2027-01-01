"""Audit the training pairs in native MySQL and register the frozen holdout."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import modal

from RL.baseline_goldilocks.common import TOKENIZER,volume,write_json
from RL.full_cycle.plan import cycle_plan
from RL.infrastructure_selection.part_a_inference.baseline import POOL
from RL.verifier.launch import image
from .settings import BASELINE,CONFIG,LOCAL,OUT,PAYLOAD

app=modal.App('sqlgen-preference-native-verification')


def frozen_plan():
    train,validation=[list(map(json.loads,path.read_text().splitlines()))
                      for path in (POOL,POOL.with_name('validation.jsonl'))]
    return train,validation,cycle_plan(train,validation)


@app.function(image=image.add_local_file(LOCAL,str(PAYLOAD)),volumes={'/vol':volume},
              cpu=6,memory=10240,timeout=480,startup_timeout=480,block_network=True,retries=0)
def verify_training():
    """Return a training authorization receipt tied to the exact uploaded bytes."""
    from RL.balanced_opd.dataset import Encoder
    from RL.preference_sql.build import audit_pairs
    from RL.verifier.policy import equal,typed_row
    from RL.verifier.service import Limits,Verifier

    raw=PAYLOAD.read_bytes()
    dataset=json.loads(raw)
    train,held,plan=frozen_plan()
    if dataset['rl_digest']!=plan['digest'] or dataset['config']!=CONFIG:
        raise ValueError('Training data settings disagree with the frozen plan')
    if sha256((BASELINE/'manifest.json').read_bytes()).hexdigest()!=dataset['validation_sha256']:
        raise ValueError('Frozen validation changed after the static audit')
    rows=dataset['rows']
    twins=dataset['alternate_fixtures']
    if Counter(r['style'] for r in rows)!=CONFIG['style_counts'] or len(rows)!=len(twins):
        raise ValueError('Expected the complete balanced dataset and alternate fixtures')
    for row,twin in zip(rows,twins,strict=True):
        if twin['example_id']!=row['example_id']+':alt' or any(row[k]!=twin[k] for k in
                ('verifier_split','question','reference_sql','mutant','mysql_schema')):
            raise ValueError('Alternate fixture differs in SQL semantics')
        if row['fixture_inserts']==twin['fixture_inserts'] or row['verifier_split']!='train':
            raise ValueError('Training audit requires two separately populated fixtures')
    overlap=audit_pairs(rows,train+held,Encoder(TOKENIZER/'tokenizer.json'))
    receipt_path=OUT/'native-audit.json'
    identity=sha256(raw).hexdigest()
    if receipt_path.exists():
        cached=json.loads(receipt_path.read_text())
        if cached['dataset_sha256']==identity and cached['native_checked']==2*len(rows):
            return cached
        raise ValueError('An existing native audit identifies a different training set')
    checks=rows+twins
    with TemporaryDirectory() as scratch:
        engine=Verifier(checks,scratch,Limits(workers=8,max_rows=20000))
        try:
            if len(engine.references)!=len(checks):
                raise ValueError(f'Failed to register a training reference: {engine.unavailable}')
            for row in checks:
                verified=engine.references['train',row['example_id']]
                expected=dict(columns=len(row['expected'][0]),rows=[typed_row(tuple(r)) for r in row['expected']])
                if not equal(verified['result'],expected,verified['ordered'],verified['order_indices']):
                    raise ValueError(f"Python oracle and native result disagree: {row['example_id']}")
            items=[dict(example_id=r['example_id'],rollout_id=r['example_id'],response='<sql>\n'+r['mutant']+'\n</sql>')
                   for r in checks]
            native_failures=[]
            for start in range(0,len(items),64):
                batch=engine.verify_batch(items[start:start+64],'train')
                native_failures.extend((a['example_id'],a['failure_reason']) for a in batch
                                       if a['reward']!=0 or a['execution_status']!='mismatched')
            if native_failures:
                raise ValueError(f'Expected executable incorrect SQL: {native_failures}')
            record=dict(dataset_sha256=identity,native_checked=len(checks),mutations_rejected=len(checks),
                        fixture_databases=len(engine.fixtures),rl_rows_checked=overlap['protected_rows'],
                        frozen_validation_sha256=dataset['validation_sha256'])
        finally:
            engine.close()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'experiment.json').write_bytes(raw)
    write_json(receipt_path,record)
    volume.commit()
    print('NATIVE_PREFERENCE_AUDIT',json.dumps(record),flush=True)
    return record


@app.cls(image=image,volumes={'/vol':volume},cpu=8,memory=12288,timeout=900,
         startup_timeout=600,block_network=True,scaledown_window=600,max_containers=1,retries=0)
class ValidationJudge:
    scope: str = modal.parameter(default='all')

    @modal.enter()
    def setup(self):
        from transformers import PreTrainedTokenizerFast
        from RL.external_source_profile.final_business.export import frozen_rows
        from RL.verifier import service

        _,_,plan=frozen_plan()
        raw=(BASELINE/'manifest.json').read_bytes()
        manifest=json.loads(raw)
        if [dict(r,split='validation') for r in plan['held']]!=manifest['panel']:
            raise ValueError('Frozen validation manifest differs from the measured baseline')
        if self.scope not in ('all','shop_sql'):
            raise ValueError('Unknown validation source scope')
        ids={r['example'] for r in manifest['panel'] if self.scope=='all' or r['source']==self.scope}
        expected=250 if self.scope=='all' else 83
        fixtures=list(frozen_rows(ids))
        if len(fixtures)!=expected or {r['example_id'] for r in fixtures}!=ids:
            raise ValueError('Unexpected number of validation fixtures')
        self.scratch=TemporaryDirectory()
        cache=Path(self.scratch.name)/'validation'
        cache.mkdir()
        for row in fixtures:
            path=Path(row['reference_cache'])
            if row['verifier_split']!='validation' or path.parent!=Path('reference-cache/validation'):
                raise ValueError('Unexpected validation fixture namespace')
            shutil.copyfile(POOL.parent/path,cache/path.name)
        self.engine=service.Verifier(fixtures,self.scratch.name,service.Limits(workers=8,max_rows=20000))
        if set(self.engine.references)!={('validation',eid) for eid in ids}:
            raise ValueError('At least one frozen reference is unavailable')
        # The earlier matched validation replay categorized these only as
        # statement failures. MySQL setup failures keep their unavailable path.
        service.ROW_ERRORS=service.ROW_ERRORS|{1051,1583}
        self.tokenizer=PreTrainedTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True)
        self.identity=sha256(raw).hexdigest()

    @modal.method()
    def ready(self):
        return self.identity

    @modal.method()
    def score(self, records, split='validation'):
        from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.reward import judge_records
        if split!='validation':
            raise ValueError('Only held-out validation is registered here')
        return judge_records(self.engine,self.tokenizer,records,split)

    @modal.exit()
    def cleanup(self):
        if hasattr(self,'engine'):
            self.engine.close()
        if hasattr(self,'scratch'):
            self.scratch.cleanup()
