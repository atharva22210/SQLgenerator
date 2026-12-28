"""Freeze screened rows and verifier assets without touching model/source data."""
from array import array
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def _json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def _jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')


def freeze(root, accepted_records, tokenizer=None, *, profile=None, metadata=None):
    """Freeze validated records, their supplied fixtures and prompt-only binaries.

    ``root/frozen`` must not exist. ``accepted_records`` already contain native
    and screening evidence; this function preserves that evidence without
    relabeling it. Precomputed ``prompt_ids`` are reused byte-for-byte. Optional
    ``tokenizer`` only fills absent prompts with the original SFT encoder.
    ``profile`` is measured rollout/verifier evidence; GRPO readiness requires
    its explicit ``grpo_ready=True``, complete visible contamination coverage,
    and a checksum-verified typed reference cache for every accepted row.

    Each binary is little-endian uint32 token IDs with JSONL offset/length
    entries. References and INSERTs live only in reward records/fixture assets,
    never in the prompt binary. A failed profile still produces reviewable data.
    """
    root=Path(root);output=root/'frozen'
    if output.exists():raise FileExistsError('Frozen output already exists; use a new dataset label')
    rows=[dict(row) for row in accepted_records]
    supplement_path=root/'supplemental-overlap.json'
    supplement=json.loads(supplement_path.read_text()) if supplement_path.exists() else {}
    excluded=set(supplement.get('excluded_example_ids',[]))
    if any(row['example_id'] in excluded for row in rows):
        raise ValueError('Supplemental historical overlap must be excluded before freezing')
    ids=[row['example_id'] for row in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Repeated example_id in frozen records')
    source_ids=[str(row['source_id']) for row in rows]
    if len(source_ids)!=len(set(source_ids)):raise ValueError('Repeated source_id in frozen records')
    schema_splits={};database_splits={}
    for row in rows:
        split=row.get('verifier_split',row.get('split'))
        if split not in ('train','validation'):raise ValueError('Missing stable train/validation assignment')
        row['split']=split;row['verifier_split']=split
        for key,memo in ((row['schema_fingerprint'],schema_splits),(row['database_id'],database_splits)):
            if key in memo and memo[key]!=split:raise ValueError('Schema/database crosses frozen splits')
            memo[key]=split
        if 'prompt_ids' not in row:
            if tokenizer is None:raise ValueError('Missing prompt IDs and no original tokenizer supplied')
            from RL.data_preparation.final_export import prompt_record
            row.update(prompt_record(row,tokenizer))
        if any(not isinstance(n,int) or isinstance(n,bool) or n<0 or n>=2**32 for n in row['prompt_ids']):
            raise ValueError('Prompt IDs must be uint32 integers')
        if row.get('context_eligible') is False:raise ValueError('Over-context row cannot be frozen')
    output.mkdir(parents=True)
    # Locate native typed references by their explicit identity rather than
    # reconstructing private verifier cache keys or rerunning a database query.
    accepted_by_key={(r['verifier_split'],r['example_id']):r for r in rows}
    caches={}
    for path in sorted((root/'references').glob('*/*.json')):
        value=json.loads(path.read_text());identity=value.get('identity',{})
        key=(identity.get('split'),identity.get('example_id'))
        if key not in accepted_by_key:continue
        row=accepted_by_key[key]
        if identity.get('reference_sql')!=row['reference_sql']:continue
        expected=row.get('final_validation',{}).get('strength',{}).get('identity',{})
        if expected.get('fixture') and identity.get('fixture')!=expected['fixture']:continue
        actual=hashlib.sha256(json.dumps(value['result'],sort_keys=True).encode()).hexdigest()
        if actual!=value.get('result_sha256'):raise ValueError('Native typed-reference checksum mismatch')
        target=output/'reference-cache'/key[0]/path.name
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes());target.chmod(0o444)
        caches[key]=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                         result_sha256=actual,identity=identity)
    fixtures={}
    for row in rows:
        # Content-addressed fixture files are immutable snapshots of provided
        # bytes. Same schema with different INSERTs gets a different key.
        text=row['mysql_schema']+'\n'+';\n'.join(row.get('fixture_inserts',[]))+'\n'
        identity=hashlib.sha256(text.encode()).hexdigest()
        path=output/'fixtures'/(identity+'.sql')
        if identity not in fixtures:
            path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text);path.chmod(0o444)
            fixtures[identity]=dict(path=str(path),sha256=identity,bytes=path.stat().st_size)
        row['frozen_fixture']=fixtures[identity]
        if (row['verifier_split'],row['example_id']) in caches:
            row['reference_cache']=caches[(row['verifier_split'],row['example_id'])]
        row['rl_training_started']=False
    summaries={}
    for split in ('train','validation'):
        chosen=[row for row in rows if row['split']==split]
        _jsonl(output/(split+'.jsonl'),chosen)
        binary=array('I');index=[];prompts=[];references=[]
        if binary.itemsize!=4:raise RuntimeError('Platform uint32 array unavailable')
        for row in chosen:
            tokens=row['prompt_ids'];index.append(dict(example_id=row['example_id'],offset=len(binary),length=len(tokens)))
            binary.extend(tokens)
            prompts.append(dict(example_id=row['example_id'],source_id=row['source_id'],
                messages=row.get('messages'),prompt_ids=tokens,prompt_tokens=len(tokens)))
            references.append(dict(example_id=row['example_id'],reference_sql=row['reference_sql'],
                fixture=row['frozen_fixture'],schema_fingerprint=row['schema_fingerprint'],
                reference_cache=row.get('reference_cache',row.get('reference_result_cache')),
                native_validation=row.get('native_validation',row.get('execution_validation',row.get('native')))))
        if sys.byteorder!='little':binary.byteswap()
        with (output/(split+'.prompt_ids.bin')).open('wb') as stream:binary.tofile(stream)
        _jsonl(output/(split+'.prompt_index.jsonl'),index)
        _jsonl(output/(split+'.prompts.jsonl'),prompts)
        _jsonl(output/(split+'.references.jsonl'),references)
        summaries[split]=dict(rows=len(chosen),prompt_tokens=sum(len(r['prompt_ids']) for r in chosen),
            difficulty=dict(Counter(r.get('difficulty','unknown') for r in chosen)),
            operations=dict(Counter(k for r in chosen for k,v in r.get('operation_flags',{}).items() if v)))
    overlap_path=root/'overlap-report.json'
    overlap=json.loads(overlap_path.read_text()) if overlap_path.exists() else {}
    visible_complete=supplement.get('coverage_complete',overlap.get('coverage_complete',False))
    ready=bool((profile or {}).get('grpo_ready') is True and visible_complete is True and rows and len(caches)==len(rows))
    report=dict(status='grpo_ready' if ready else 'frozen_not_grpo_ready',grpo_ready=ready,
        rows=len(rows),typed_reference_caches=len(caches),splits=summaries,profile=profile or {},metadata=metadata or {},
        contamination_coverage_complete=visible_complete,
        supplemental_overlap=dict(path=str(supplement_path),excluded_examples=len(excluded),
            recovered_files=supplement.get('recovery_completed_files'),unresolved_files=len(supplement.get('unresolved',[]))) if supplement else None,
        pretraining_overlap_coverage=overlap.get('global_pretraining_coverage','unavailable'),
        readiness_policy='Requires explicit measured profile grpo_ready, complete visible-text scan, and verified typed caches for every accepted row; original pretraining corpus coverage remains unavailable.',
        binary_format=dict(dtype='uint32',byte_order='little',offset_unit='tokens',prompt_only=True),
        split_policy='Preserved connected schema/database assignment; identities cannot cross splits.',
        fixture_policy='Provided source DDL and INSERTs only; immutable content-addressed snapshot.',
        no_model_weights_modified=True,rl_training_started=False)
    _json(output/'manifest.json',report)
    artifacts={str(p.relative_to(output)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
               for p in sorted(output.rglob('*')) if p.is_file()}
    _json(output/'completion.json',dict(status=report['status'],artifacts=artifacts,rl_training_started=False))
    return report
