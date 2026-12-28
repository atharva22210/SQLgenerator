"""SpiderMan-only, deadline-bounded screening and export; no policy training."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
from .jev_audit import MODEL, QUESTIONS, api, state_for, decision, validate
from .final_export import read_jsonl, save_json, save_jsonl, supplemental_contamination, load_student_configuration, finalize


def finish(root, commit=lambda:None):
    """Reuse six-aspect judgments; screen new rows overall, detail uncertain/QC.

    Explicit acceptance uses the same .8 confidence/probability gates. Missing
    checks remain quarantine. This worker can complete after the laptop closes.
    """
    started=time.monotonic();root=Path(root);base=root/'finalization-20261226-v1'
    out=base/'spiderman-15min-v1';out.mkdir(parents=True,exist_ok=True)
    frozen=out/'frozen'
    if (frozen/'completion.json').exists():return json.loads((frozen/'report.json').read_text())
    candidates=[r for r in read_jsonl(base/'candidates.jsonl') if r['source']=='spiderman']
    assert len(candidates)==2862
    old={r['example_id']:r for r in read_jsonl(root/'audit/jev-v1/results.jsonl')}
    deadline=started+480;results=[]
    save_json(out/'settings.json',dict(model=MODEL,overall_question=QUESTIONS['overall'],
        confidence_threshold=.8,probability_threshold=.8,workers=16,
        candidate_count=len(candidates),detailed_qc_fraction=.1,scope='SpiderMan only',
        no_training=True,source_sql_unchanged=True))
    commit()

    def one(row):
        path=out/'semantic-cases'/(hashlib.sha256(row['example_id'].encode()).hexdigest()+'.json')
        if path.exists():return json.loads(path.read_text())
        if row['example_id'] in old:
            previous=old[row['example_id']]
            value=dict(example_id=row['example_id'],source='spiderman',accepted=previous['decision']=='accepted_proxy',
                verdict=previous['response']['answers']['overall']['choice'],
                protocol='original_six_aspect_cache',response=previous['response'],decision=previous['decision'],
                cached_original=True)
        elif time.monotonic()>deadline:
            value=dict(example_id=row['example_id'],source='spiderman',accepted=False,
                verdict='not_reviewed',protocol='deadline_quarantine')
        else:
            try:
                state=state_for(row,root)
                first=api('systemone',dict(model=MODEL,state=state,questions={'overall':QUESTIONS['overall']}))
                a=first['answers']['overall'];label=a['choice']
                strong=(a['confidence']>=.8 and a['probabilities'][label]>=.8)
                qc=int(hashlib.sha256(row['example_id'].encode()).hexdigest(),16)%10==0
                detailed=(not strong or label=='insufficient_context' or (label=='correct' and qc))
                response=first;protocol='overall_v1';extra_tokens=0
                if detailed and time.monotonic()<deadline:
                    response=validate(api('systemone',dict(model=MODEL,state=state,questions=QUESTIONS)))
                    accepted=decision(response)=='accepted_proxy';protocol='overall_then_detailed_v1'
                    extra_tokens=first.get('usage',{}).get('input_tokens',0)
                else:accepted=label=='correct' and strong
                value=dict(example_id=row['example_id'],source='spiderman',accepted=accepted,
                    verdict=response['answers']['overall']['choice'],protocol=protocol,
                    response=response,first_pass=first if detailed else None,extra_input_tokens=extra_tokens)
            except Exception as exc:
                value=dict(example_id=row['example_id'],source='spiderman',accepted=False,
                    verdict='not_reviewed',protocol='infrastructure_quarantine',error_type=type(exc).__name__)
        save_json(path,value);return value

    with ThreadPoolExecutor(max_workers=16) as pool:
        futures=[pool.submit(one,r) for r in candidates]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results)%100==0:
                commit();print('Spider semantic',len(results),'/',len(candidates),flush=True)
    results.sort(key=lambda r:r['example_id']);save_jsonl(out/'semantics.jsonl',results)
    tokens=sum(r.get('response',{}).get('usage',{}).get('input_tokens',0)+r.get('extra_input_tokens',0)
               for r in results if not r.get('cached_original'))
    summary=dict(total=len(results),accepted=sum(r['accepted'] for r in results),
        protocols=dict(Counter(r['protocol'] for r in results)),
        verdicts=dict(Counter(r['verdict'] for r in results)),new_input_tokens=tokens,
        estimated_new_API_USD=tokens*.021/1e6,seconds=time.monotonic()-started)
    save_json(out/'semantic-summary.json',summary);commit()
    print(json.dumps(summary),flush=True)
    history=supplemental_contamination(candidates,[Path('/vol/sft/distillation'),Path('/vol/sft/evaluations'),Path('/vol/sft/runs')],max_seconds=60,max_bytes=128*1024*1024)
    save_json(out/'supplemental-contamination.json',history);commit()
    # Native checks run independently and retain successful legacy cache entries.
    executions=[];native_path=None
    while time.monotonic()-started<720:
        for path in [out/'executions.jsonl',base/'spiderman-executions.jsonl',base/'executions.jsonl']:
            if path.exists():
                executions=read_jsonl(path);native_path=str(path);break
        if native_path:break
        time.sleep(5)
    tokenizer,ceilings=load_student_configuration(Path('/vol/sft/sft-prep-20261206-v1/tokenizer'))
    official=read_jsonl(base/'official.jsonl')
    report=finalize(candidates,results,executions,frozen,tokenizer,ceilings=ceilings,official=official,
        contamination=history,validation_target=250,metadata=dict(scope='SpiderMan-only 15-minute finish',
            semantic_summary=summary,native_results=native_path,elapsed_seconds=time.monotonic()-started,
            native_unfinished_quarantined=native_path is None,preparation=json.loads((base/'preparation.json').read_text())))
    commit();return report
