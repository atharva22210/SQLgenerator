"""Freeze reviewable RL pools without changing questions, SQL or model weights.

Semantic acceptance and native execution are separate inputs. A passed SELECT
on empty or irrelevant tables is not enough to label an example execution-ready.
This module never generates reasoning traces or supplies reference SQL as input.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

from .validation import fingerprint, normalized_question


def read_jsonl(path):
    """Read JSONL records; callers must bound inputs to the final candidate pool."""
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def save_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in records))
    temporary.replace(path)


def semantic_accepted(result):
    """Require explicit acceptance from the screening stage, never a missing label.

    Single-question and legacy six-question protocols stay distinguishable in
    each row's semantic_validation. The screening stage owns threshold policy.
    An explicit False must override any generic correct verdict.
    """
    if result is None:
        return False
    if 'accepted' in result:
        return result['accepted'] is True
    if result.get('decision') in ('accepted_proxy', 'accepted', 'semantically_reliable'):
        return True
    return result.get('semantic_status') in ('accepted_proxy', 'semantically_reliable')


def classify_pool(row, semantic, execution):
    """Return pool/reason, distinguishing failed execution from absent fixtures."""
    if row.get('original_split') != 'train':
        return None, 'official_evaluation_preserved'
    if row.get('source') == 'logiccat':
        return None, 'logiccat_temporarily_excluded'
    if row.get('dialect', '').casefold() != 'mysql':
        return None, 'non_mysql'
    if row.get('validation', {}).get('static_status') != 'passed':
        return None, 'static_validation_missing_or_failed'
    if not semantic_accepted(semantic):
        return None, 'semantic_rejected_uncertain_or_missing'
    status = (execution or {}).get('execution_status', 'not_checked')
    if status.endswith('_failed') or status in ('failed', 'error', 'infrastructure_error'):
        return None, 'execution_failed_or_unresolved'
    adequate = (execution or {}).get('adequate_populated_fixture') is True
    if status == 'passed' and adequate:
        return 'execution_ready', 'native_mysql_passed_with_adequate_populated_fixture'
    if (status == 'passed_empty_database'
            or (status == 'passed' and (execution or {}).get('adequate_populated_fixture') is False)):
        return 'judge_only', 'no_adequate_executable_fixture'
    # Supplied but unchecked fixtures are not silently downgraded to judge-only.
    return None, 'execution_or_population_validation_incomplete'


def connected_database_split(records, validation_target=300, seed=42):
    """Assign connected database/schema families globally, not separately by pool.

    A database can expose several slightly different schemas; a schema may occur
    in multiple sources. Unioning both keys prevents either case crossing train
    and validation. Missing database IDs do not merge all synthetic sources.
    """
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    seen = {}
    for i, row in enumerate(records):
        keys = [('schema', row['schema_fingerprint'])]
        if row.get('database_id'):
            keys.append(('database', row['source'], str(row['database_id']).casefold()))
        for key in keys:
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[find(i)].append(row)
    ordered = sorted(groups.values(), key=lambda rs: fingerprint(str(seed)+':'+min(r['example_id'] for r in rs)))
    validation_ids, count = set(), 0
    for group in ordered:
        n = len(group)
        if count+n < len(records) and abs(count+n-validation_target) < abs(count-validation_target):
            validation_ids.update(r['example_id'] for r in group)
            count += n
    train, validation = [], []
    for row in records:
        (validation if row['example_id'] in validation_ids else train).append(row)
    train.sort(key=lambda r:r['example_id']); validation.sort(key=lambda r:r['example_id'])
    assert not ({r['schema_fingerprint'] for r in train} & {r['schema_fingerprint'] for r in validation})
    train_db = {(r['source'], str(r['database_id']).casefold()) for r in train if r.get('database_id')}
    val_db = {(r['source'], str(r['database_id']).casefold()) for r in validation if r.get('database_id')}
    assert not train_db & val_db
    return train, validation


def prompt_record(row, tokenizer, ceilings=None, context=4096):
    """Use the existing role/header encoder and student user text, with no answer leak.

    Default zero-budget prompt remains usable immediately. Optional positive
    budgets require ceilings read from the selected SFT export, not invented
    reasoning traces. Token IDs end at the Assistant header; SQL is reward data.
    """
    from pretraining_experiments.sft_data_analysis.tokenize import prompt_ids
    from pretraining_experiments.qwen_sql_teacher.core import student_user
    original = dict(schema=row['mysql_schema'], question=row['question'])
    caps = {'zero': 0, **(ceilings or {})}
    variants = {}
    for budget, ceiling in caps.items():
        if budget == 'zero':
            user = 'Thinking budget: zero (no thinking block).\n\n'+student_user(original)
        else:
            user = student_user(original, budget, caps)
        messages = [dict(role='user', content=user)]
        ids = prompt_ids(tokenizer, messages)
        variants[budget] = dict(messages=messages, prompt_ids=ids, prompt_tokens=len(ids),
            reasoning_token_ceiling=ceiling, context_remaining=context-len(ids))
    body = '<budget>zero</budget>\n<sql>\n'+row['reference_sql']+'\n</sql>'
    reference_ids = tokenizer.encode(body, add_special_tokens=False)+[tokenizer.eos_token_id]
    zero = variants['zero']
    out = dict(row, messages=zero['messages'], prompt_ids=zero['prompt_ids'],
        prompt_variants=variants, prompt_tokens=zero['prompt_tokens'],
        reference_sql_tokens=len(tokenizer.encode(row['reference_sql'], add_special_tokens=False)),
        schema_tokens=len(tokenizer.encode(row['mysql_schema'], add_special_tokens=False)),
        question_tokens=len(tokenizer.encode(row['question'], add_special_tokens=False)),
        reference_response_tokens=len(reference_ids),
        reference_response_format='<budget>zero</budget>\\n<sql>\\nREFERENCE_SQL\\n</sql> + true EOS',
        context_eligible=zero['prompt_tokens']+len(reference_ids)<=context,
        prompt_format='sqlgen-sft-role-content-budget-assistant-eos',
        generated_reasoning_supplied=False)
    return out


def describe(values):
    """Linear-interpolation quantiles, without a NumPy dependency at import time."""
    values = sorted(values)
    if not values:
        return dict(count=0)
    def quantile(p):
        position = (len(values)-1)*p
        lower = int(position); upper = min(lower+1, len(values)-1)
        return values[lower]+(values[upper]-values[lower])*(position-lower)
    return dict(count=len(values), min=values[0], max=values[-1], mean=sum(values)/len(values),
        total=sum(values), median=quantile(.5), p90=quantile(.9), p95=quantile(.95), p99=quantile(.99))


def distribution(records):
    return dict(rows=len(records), sources=dict(Counter(r['source'] for r in records)),
        difficulty=dict(Counter(r.get('difficulty', 'unknown') for r in records)),
        reward_modes=dict(Counter(r['reward_verification_mode'] for r in records)),
        token_lengths={name:describe([r[name] for r in records]) for name in
            ('prompt_tokens','reference_sql_tokens','reference_response_tokens','schema_tokens','question_tokens')})


def load_student_configuration(tokenizer_directory, threshold_manifest=None):
    """Load the unchanged 32K BPE and optional measured SFT budget ceilings.

    The shared loader checks the exact vocabulary fingerprint. Omitting a budget
    manifest exports only zero prompts; it never substitutes legacy numeric caps
    for the selected checkpoint's newer thresholds.
    """
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    tokenizer=load_tokenizer(tokenizer_directory)
    ceilings={}
    if threshold_manifest is not None:
        manifest=json.loads(Path(threshold_manifest).read_text())
        values=manifest.get('thresholds',{})
        if not all(isinstance(values.get(k),int) and not isinstance(values[k],bool)
                   for k in ('low','medium','high')):
            raise ValueError('Expected the measured SFT low/medium/high thresholds')
        if not 0<values['low']<values['medium']<values['high']<=4096:
            raise ValueError('Invalid measured reasoning token ceilings')
        ceilings={k:values[k] for k in ('low','medium','high')}
    return tokenizer,ceilings


def historical_questions(value):
    """Extract visible task questions, including user messages; ignore token IDs."""
    if isinstance(value, dict):
        for key in ('question','sql_prompt'):
            if isinstance(value.get(key), str):
                yield value[key]
        for key in ('prompt','user','user_content','content'):
            text = value.get(key)
            if isinstance(text, str) and 'Question:' in text:
                question = text.rsplit('Question:',1)[1].split('\n\nAssistant:',1)[0].strip()
                if question:
                    yield question
        for key, child in value.items():
            if key not in ('input_ids','prompt_ids','labels','response_ids','token_ids') and isinstance(child,(dict,list)):
                yield from historical_questions(child)
    elif isinstance(value, list):
        for child in value:
            if isinstance(child,(dict,list)):
                yield from historical_questions(child)


def supplemental_contamination(candidates, directories, max_seconds=180, max_bytes=256_000_000):
    """Bound an extra SFT/distillation/eval text scan and disclose exact coverage.

    The existing Gretel question/schema checks remain authoritative inputs.
    This supplemental scan excludes exact reasonably specific question matches.
    It does not certify pretraining disjointness or decode token-only corpora.
    """
    by_question = defaultdict(list)
    for row in candidates:
        q = normalized_question(row['question'])
        if len(q.split())>=8:
            by_question[fingerprint(q)].append(row['example_id'])
    started = time.monotonic(); examined = []; skipped = Counter(); matching = defaultdict(list)
    scanned_bytes = 0; hit_limit = False
    for directory in directories:
        directory = Path(directory)
        if not directory.exists():
            skipped['directory_unavailable'] += 1
            continue
        for path in sorted(directory.rglob('*')):
            if time.monotonic()-started>max_seconds or scanned_bytes>=max_bytes:
                hit_limit=True;break
            if not path.is_file() or path.suffix not in ('.json','.jsonl','.parquet'):
                continue
            size=path.stat().st_size
            if size>32_000_000 or scanned_bytes+size>max_bytes:
                skipped['oversized_or_byte_budget']+=1;continue
            questions=[]
            try:
                if path.suffix=='.parquet':
                    import pyarrow.parquet as pq
                    parquet=pq.ParquetFile(path)
                    columns=[c for c in parquet.schema_arrow.names if c in
                        ('question','sql_prompt','messages','prompt','user','user_content')]
                    if not columns:
                        skipped['no_text_task_columns']+=1;continue
                    for batch in parquet.iter_batches(batch_size=256,columns=columns):
                        questions.extend(historical_questions(batch.to_pylist()))
                elif path.suffix=='.jsonl':
                    with path.open() as stream:
                        for line in stream:
                            if line.strip():questions.extend(historical_questions(json.loads(line)))
                else:
                    questions=list(historical_questions(json.loads(path.read_text())))
            except (ValueError, OSError):
                skipped['unreadable_or_nonstandard_json']+=1;continue
            scanned_bytes+=size
            hits=set()
            for question in questions:
                hits.update(by_question.get(fingerprint(normalized_question(question)),[]))
            for example_id in hits:
                matching[example_id].append(str(path))
            examined.append(dict(path=str(path),bytes=size,questions=len(questions),matching_candidates=len(hits)))
        if hit_limit:break
    return dict(candidate_count=len(candidates),candidate_ids_sha256=fingerprint('\n'.join(sorted(r['example_id'] for r in candidates))),
        matching_examples=dict(matching),files=examined,scanned_bytes=scanned_bytes,
        skipped=dict(skipped),time_or_byte_limit_reached=hit_limit,seconds=time.monotonic()-started,
        method='Exact normalized specific questions in visible saved text; original Gretel checks reused separately.',
        limitations=['Full pretraining SynSQL/StarCoder records are unavailable in this workspace.',
            'Token-only historical files were not decoded; their available source text is covered separately.',
            'Paraphrases, renamed schemas and unmounted corpora may still overlap.'])


def finalize(candidates, semantics, executions, output, tokenizer, *, ceilings=None,
             official=(), contamination=None, validation_target=300, metadata=None):
    """Freeze new RL JSONL pools and reports from already completed validations.

    Inputs are lists of dicts keyed by example_id; tokenizer is the unchanged
    project's custom BPE object. output must be a new directory, preventing
    accidental overwrite of prior experiments. No source data or weights change.
    """
    output=Path(output)
    if output.exists():raise FileExistsError('Final dataset output already exists; use a new label')
    sem={r['example_id']:r for r in semantics};exe={r['example_id']:r for r in executions}
    if len({r['example_id'] for r in candidates}) != len(candidates):
        raise ValueError('Duplicate candidate IDs')
    overlap=(contamination or {}).get('matching_examples',{})
    accepted=[];quarantine=[];reasons=Counter();seen_tasks={}
    official_ids={r['example_id'] for r in official}
    official_tasks={(r.get('schema_fingerprint'),r.get('sql_fingerprint')) for r in official
        if r.get('schema_fingerprint') and r.get('sql_fingerprint')}
    official_questions={fingerprint(normalized_question(r['question'])) for r in official
        if isinstance(r.get('question'),str) and len(normalized_question(r['question']).split())>=8}
    for original in sorted(candidates,key=lambda r:r['example_id']):
        row=dict(original);key=(row.get('schema_fingerprint'),row.get('sql_fingerprint'))
        reason=None
        if row['example_id'] in official_ids or key in official_tasks:
            reason='official_evaluation_overlap'
        elif fingerprint(normalized_question(row['question'])) in official_questions:
            reason='official_specific_question_overlap'
        elif row['example_id'] in overlap:
            reason='supplemental_historical_exact_question_overlap'
        elif key in seen_tasks:
            reason='duplicate_schema_reference_task'
        if reason is None:
            pool,reason=classify_pool(row,sem.get(row['example_id']),exe.get(row['example_id']))
            if pool:
                row.update(reward_verification_mode='native_mysql_result_comparison' if pool=='execution_ready' else 'judge_only_pending_verifier_validation',
                    pool=pool,semantic_validation=sem[row['example_id']],execution_validation=exe.get(row['example_id'],{}),
                    rl_training_started=False)
                row=prompt_record(row,tokenizer,ceilings)
                if row['context_eligible']:
                    accepted.append(row);seen_tasks[key]=row['example_id'];continue
                reason='over_custom_tokenizer_context_no_truncation'
        reasons[reason]+=1;quarantine.append(dict(reason=reason,record=row))
    training,validation=connected_database_split(accepted,validation_target)
    output.mkdir(parents=True)
    for split,records in [('train',training),('validation',validation)]:
        for row in records:row['split']=split
        save_jsonl(output/(split+'.jsonl'),records)
        for pool in ('execution_ready','judge_only'):
            save_jsonl(output/pool/(split+'.jsonl'),[r for r in records if r['pool']==pool])
        save_jsonl(output/'spiderman_only'/(split+'.jsonl'),[r for r in records if r['source']=='spiderman'])
    save_jsonl(output/'quarantined.jsonl',quarantine)
    save_jsonl(output/'external_eval'/'official.jsonl',list(official))
    for source in sorted({r['source'] for r in official}):
        save_jsonl(output/'external_eval'/(source+'.jsonl'),[r for r in official if r['source']==source])
    report=dict(status='frozen_for_initial_rl_review',training=distribution(training),validation=distribution(validation),
        pools={pool:dict(train=distribution([r for r in training if r['pool']==pool]),
                       validation=distribution([r for r in validation if r['pool']==pool])) for pool in ('execution_ready','judge_only')},
        filtering=dict(input=len(candidates),quarantined=len(quarantine),reasons=dict(reasons)),
        official_evaluation_counts=dict(Counter(r['source'] for r in official)),
        contamination=contamination or {},metadata=metadata or {},
        split_policy='Globally connected source/database and exact-schema families; seed42; no official evaluation enters training.',
        semantics='Model screening proxy; thresholds and protocols retained per record; not independently proven label accuracy.',
        judge_only_policy='Do not use judge rewards until verifier precision/calibration has been validated.',
        no_model_weights_modified=True,rl_training_started=False)
    save_json(output/'report.json',report)
    artifacts={str(p.relative_to(output)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
               for p in sorted(output.rglob('*')) if p.is_file()}
    save_json(output/'completion.json',dict(status=report['status'],files=artifacts,rl_training_started=False))
    return report
