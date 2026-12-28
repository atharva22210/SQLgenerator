"""Adapt saved evidence and merge frozen pools, without executing SQL or JEV.

Aliases are accepted only when the underlying saved decisions/hashes agree.
Normalization must never manufacture a successful check from an absent field.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from .hard_extension_v2_export import features, schema_fingerprint, normalized
from .final_export import read_jsonl, save_json, save_jsonl, load_student_configuration, prompt_record

FLAGGED='nvidia:REC-04392B43-55847'
RUBRIC='sql_mechanisms_v2: hard=correlation/window/set-operation/or >=4 mechanisms; medium=nontrivial and >=2 mechanisms; otherwise easy'


def normalize_evidence(row):
    """Map generated approved/differ fields to shared accepted/output_different.

    An explicit failure overrides aliases. The raw JEV decision, both result
    digests and the mutant SQL remain in the row for inspection.
    """
    row=dict(row);sem=dict(row.get('semantic_validation',{}));native=row.get('execution_validation',{})
    mutation=dict(row.get('mutation_validation',{}));generated=row.get('source')=='generated_sql_first'
    if generated:
        a=sem.get('response',{}).get('answers',{}).get('overall',{})
        good=(row.get('accepted') is True and sem.get('status')=='approved'
              and sem.get('response',{}).get('model')=='jev-1.16.0'
              and a.get('choice')=='correct' and a.get('confidence',0)>=.8
              and a.get('probabilities',{}).get('correct',0)>=.8)
        if sem.get('accepted') is False:good=False
        sem['accepted']=good
        left=native.get('reference_result_sha256');right=mutation.get('mutant_result_sha256')
        witness=(mutation.get('status')=='passed' and mutation.get('meaningful') is True
            and mutation.get('reference_and_mutant_differ') is True
            and bool(mutation.get('mutant_sql')) and bool(left) and bool(right) and left!=right
            and native.get('result_rows',0)>0)
        if mutation.get('output_different') is False:witness=False
        mutation['output_different']=witness
        row['evidence_adapter']='generated_approved_and_distinct_saved_result_hashes_v1'
    if sem.get('accepted') is not True:raise ValueError('semantic_evidence_failed_or_missing')
    if native.get('execution_status')!='passed' or native.get('adequate_populated_fixture') is not True:
        raise ValueError('native_population_evidence_failed_or_missing')
    if mutation.get('output_different') is not True or not (mutation.get('mutant_sql') or mutation.get('mutation_sql')):
        raise ValueError('mutation_evidence_failed_or_missing')
    row.update(semantic_validation=sem,mutation_validation=mutation)
    return row


def merge(root, output):
    """Freeze one prompt-tokenized train file; copy held-out files byte-for-byte."""
    root=Path(root);output=Path(output)
    if output.exists():raise FileExistsError('Preserve all earlier freezes')
    base=root/'finalization-20261226-v1/spiderman-15min-v1/frozen-verified'
    extension=root/'hard-extension-20261227-v2'
    original=read_jsonl(base/'train.jsonl');validation=read_jsonl(base/'validation.jsonl')
    assert len(original)==2020 and len(validation)==253
    held=validation+read_jsonl(base/'external_eval/official.jsonl')+read_jsonl(root/'finalization-20261226-v1/external_static.jsonl')
    held_db={str(r['database_id']).casefold() for r in held if r.get('database_id')}
    held_schema=set();unparsed=0
    for r in held:
        try:
            key=schema_fingerprint(r)
            if key:held_schema.add(key)
        except Exception:unparsed+=1
    old_wrong={r['example_id'] for r in read_jsonl(root/'audit/jev-v1/results.jsonl')
        if r.get('response',{}).get('answers',{}).get('overall',{}).get('choice')=='incorrect'}
    original_q={normalized(r['question']) for r in original}
    tasks={(r['schema_fingerprint'],r['sql_fingerprint']) for r in original}
    queries={normalized(r['reference_sql']) for r in original};seen_ids={r['example_id'] for r in original}
    incoming=read_jsonl(extension/'recovery/records.jsonl')+read_jsonl(extension/'generation/records.jsonl')
    assert Counter(r['source'] for r in incoming)=={'nvidia':129,'generated_sql_first':660}
    accepted=[];rejected=[]
    tokenizer,ceilings=load_student_configuration(root.parent.parent/'sft/sft-prep-20261206-v1/tokenizer')
    for raw in sorted(incoming,key=lambda r:r['example_id']):
        try:
            if raw['example_id']==FLAGGED:raise ValueError('manual_temporal_filter_ranking_ambiguity')
            if raw['example_id'] in old_wrong:raise ValueError('previous_incorrect_judgment')
            row=normalize_evidence(raw)
            if row.get('original_split')!='train' or row.get('dialect')!='mysql':raise ValueError('not_mysql_train')
            if row.get('schema_fingerprint') in held_schema or (row.get('database_id') and str(row['database_id']).casefold() in held_db):
                raise ValueError('heldout_database_or_schema')
            key=(row['schema_fingerprint'],row['sql_fingerprint'])
            if row['example_id'] in seen_ids or key in tasks or normalized(row['question']) in original_q or normalized(row['reference_sql']) in queries:
                raise ValueError('duplicate_existing_or_extension_task')
            f=features(row['reference_sql'])
            if not f['eligible_medium_hard']:raise ValueError('insufficient_structural_complexity')
            row=prompt_record(row,tokenizer,ceilings)
            if not row['context_eligible']:raise ValueError('over_context_no_truncation')
            row.update(structural_features=f,source_difficulty_before_merge=row.get('difficulty'),difficulty=f['difficulty'],
                split='train',pool='execution_ready',reward_verification_mode='native_mysql_result_comparison')
            accepted.append(row);tasks.add(key);seen_ids.add(row['example_id']);original_q.add(normalized(row['question']));queries.add(normalized(row['reference_sql']))
        except ValueError as exc:rejected.append(dict(example_id=raw['example_id'],reason=str(exc),record=raw))
    combined=[]
    for r in original:
        f=features(r['reference_sql']);combined.append(dict(r,source_difficulty_before_merge=r.get('difficulty'),difficulty=f['difficulty'],structural_features=f))
    combined+=accepted
    assert len(combined)<=2808 and len({r['example_id'] for r in combined})==len(combined)
    assert not ({r['schema_fingerprint'] for r in combined}&{r['schema_fingerprint'] for r in validation})
    output.mkdir(parents=True)
    save_jsonl(output/'train.jsonl',combined);save_jsonl(output/'extension.jsonl',accepted);save_jsonl(output/'quarantined.jsonl',rejected)
    shutil.copyfile(base/'validation.jsonl',output/'validation.jsonl')
    shutil.copytree(base/'external_eval',output/'external_eval')
    def dist(records):return dict(total=len(records),sources=dict(Counter(r['source'] for r in records)),difficulty=dict(Counter(features(r['reference_sql'])['difficulty'] for r in records)))
    report=dict(status='frozen_merged_execution_ready',training=dist(combined),original=dist(original),extension=dist(accepted),
        validation=dist(validation),filtering=dict(incoming=len(incoming),reasons=dict(Counter(r['reason'] for r in rejected))),
        rubric=RUBRIC,validation_and_test_bytes_preserved=True,unparsed_heldout_schemas=unparsed,
        new_SQL_executions=0,new_JEV_calls=0,new_generation=0,original_path=str(base),
        limitations=['JEV probabilities are uncalibrated screening proxies.','Finite fixture mutation checks do not prove universal correctness.',
                    'Full pretraining and paraphrase contamination coverage remains incomplete.','Generated data uses eight procedural SQL-first families.'],
        training_started=False,model_weights_modified=False)
    save_json(output/'report.json',report)
    hashes={str(p.relative_to(output)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in output.rglob('*') if p.is_file()}
    for relative in ['validation.jsonl',*[str(p.relative_to(base)) for p in (base/'external_eval').glob('*.jsonl')]]:
        assert (base/relative).read_bytes()==(output/relative).read_bytes()
    save_json(output/'completion.json',dict(status=report['status'],artifacts=hashes))
    return report
