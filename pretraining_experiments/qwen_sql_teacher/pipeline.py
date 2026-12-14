"""Resumable generation, conditional execution filtering, and two-step tokenization.

Each durable stage binds its inputs by checksum. Nothing overwrites the old SFT
bundle. A ready training manifest is published ONLY after explicit thresholds.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.parquet as pq

from pretraining_experiments.sft_data_analysis.analyze import CONTEXT, TOKENIZER_SHA256, describe
from pretraining_experiments.sft_data_analysis.chat import digest
from pretraining_experiments.sft_data_analysis.tokenize import FORMAT, SCHEMA, encode_conversations, validate_encoded
from .core import Config, PROMPT_VERSION, STYLE_INSTRUCTIONS, fingerprint, parse_response, select_response, student_user


def atomic_json(path, value):
    """Replace a complete JSON document; partial writes never look committed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def atomic_parquet(path, records, schema=None):
    """Write one complete shard before publishing its checksum in a journal."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    pq.write_table(pa.Table.from_pylist(records, schema=schema), temporary, compression='zstd')
    temporary.replace(path)
    return dict(bytes=path.stat().st_size, sha256=digest(path), rows=len(records))


def verify(path, metadata):
    """Reject accidental input/shard replacement rather than silently resume it."""
    if path.stat().st_size != metadata['bytes'] or digest(path) != metadata['sha256']:
        raise ValueError(f'Checksum differs: {path}')


def prepare_job(bundle, output_name, config):
    """Freeze existing positive-reasoning tasks, domains and schema-family splits.

    bundle is the mounted original preparation folder. Return a new job folder
    below qwen_teacher/. Original low/medium/high files drive selection; raw
    fixture INSERTs are attached separately for execution, never teacher input.
    """
    config.validate()
    bundle = Path(bundle)
    if Path(output_name).name != output_name or output_name in ('', '.', '..'):
        raise ValueError('Output name must be one directory name')
    manifest_path = bundle/'splits-domain-v2/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['workspace'] != 'ansh251' or manifest['tokenizer_sha256'] != TOKENIZER_SHA256:
        raise ValueError('Unexpected workspace or student tokenizer')
    source = json.loads((bundle/'source-manifest.json').read_text())
    candidate = 'prepared/mysql-candidates.parquet'
    verify(bundle/candidate, source['files'][candidate])
    contexts = {str(r['id']): r['sql_context'] for r in pq.read_table(bundle/candidate, columns=['id','sql_context']).to_pylist()}
    rows, input_hashes = [], {}
    for split in ('train', 'val'):
        for budget in config.budgets:
            meta = manifest['files'][f'sql/{split}/{budget}.parquet']
            path = bundle/meta['path']
            if not path.resolve().is_relative_to(bundle.resolve()):
                raise ValueError('Input path escaped source bundle')
            verify(path, meta)
            input_hashes[meta['path']] = meta['sha256']
            columns = ['source_id','schema_group','split','budget','question','schema','sql','domain','sql_complexity']
            for row in pq.read_table(path, columns=columns).to_pylist():
                if row['split'] != split or row['budget'] != budget:
                    raise ValueError('Source row disagrees with bucket')
                row['source_id'] = str(row['source_id'])
                row['example_id'] = 'sql:' + split + ':' + budget + ':' + row['source_id']
                row['sql_context'] = contexts[row['source_id']]
                rows.append(row)
    if len({r['source_id'] for r in rows}) != len(rows):
        raise ValueError('Expected one original positive-reasoning group per task')
    for key in ('source_id','schema_group','domain'):
        if {r[key] for r in rows if r['split']=='train'} & {r[key] for r in rows if r['split']=='val'}:
            raise ValueError(f'Train/validation overlap in {key}')
    rows.sort(key=lambda r: fingerprint(['qwen-task-selection', config.seed, r['source_id']]))
    if config.limit_tasks:
        rows = rows[:config.limit_tasks]
    if not rows:
        raise ValueError('No eligible SQL tasks')
    code_hashes = {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}
    spec = dict(config=config.to_dict(), prompt_version=PROMPT_VERSION, generation_styles=STYLE_INSTRUCTIONS,
                selection_policy='teacher_targets_for_all_train_mysql_result_agreement_for_val',
                code_hashes=code_hashes,
                source_manifest_sha256=digest(manifest_path), input_hashes=input_hashes,
                candidates_sha256=source['files'][candidate]['sha256'], tokenizer_sha256=TOKENIZER_SHA256,
                rows_sha256=fingerprint(rows), tasks=len(rows))
    identity = fingerprint(spec)
    output = bundle/'qwen_teacher'/output_name
    if (output/'job.json').exists():
        old = json.loads((output/'job.json').read_text())
        if old['fingerprint'] != identity:
            raise ValueError('Job inputs/config/code changed; choose a new output name')
        verify(output/'inputs.parquet', old['inputs'])
        return output
    if output.exists() and any(output.iterdir()):
        raise ValueError('Incomplete job preparation; use a new output name')
    inputs = atomic_parquet(output/'inputs.parquet', rows)
    atomic_json(output/'job.json', dict(**spec, fingerprint=identity, inputs=inputs))
    return output


def load_job(output):
    """Read the frozen inputs and verify the prepared Parquet checksum."""
    output = Path(output)
    job = json.loads((output/'job.json').read_text())
    verify(output/'inputs.parquet', job['inputs'])
    return job, pq.read_table(output/'inputs.parquet').to_pylist()


def journal_batches(output):
    """Yield complete generated batches; missing/altered IDs fail closed."""
    output = Path(output)
    job, rows = load_job(output)
    size = job['config']['batch_size']
    for index, start in enumerate(range(0, len(rows), size)):
        expected = rows[start:start+size]
        path = output/'raw'/f'{index:06d}.json'
        batch = json.loads(path.read_text())
        if (batch['job_fingerprint'] != job['fingerprint'] or
                batch['example_ids'] != [r['example_id'] for r in expected] or
                len(batch['outputs']) != len(expected) or
                batch['outputs_sha256'] != fingerprint(batch['outputs'])):
            raise ValueError('Generation checkpoint differs from frozen job')
        yield index, expected, batch


def import_generations(output, source_output, checkpoint=lambda: None):
    """Reuse completed answers by question ID when changing queue/concurrency.

    A new batch layout cannot reuse old shard numbers directly. Verify every
    old answer against its frozen input and model/prompt settings, then retain
    its exact text under an independently checksummed reuse manifest. Never
    mutate the paused source run or assume the unfinished last batch completed.
    """
    output, source_output = Path(output), Path(source_output)
    if output.resolve() == source_output.resolve():
        raise ValueError('Rebatch into a separate output directory')
    target, rows = load_job(output)
    source, old_rows = load_job(source_output)
    for key in ('model','revision','seed','max_model_len','max_new_tokens'):
        if target['config'][key] != source['config'][key]:
            raise ValueError('Cannot reuse answers after changing '+key)
    for key in ('prompt_version','generation_styles'):
        if target[key] != source[key]:
            raise ValueError('Cannot reuse answers after changing '+key)
    reuse = output/'reused'
    if (reuse/'manifest.json').exists():
        saved = json.loads((reuse/'manifest.json').read_text())
        if saved['job_fingerprint'] != target['fingerprint'] or saved['source_fingerprint'] != source['fingerprint']:
            raise ValueError('Reuse manifest refers to a different source/target')
        verify(reuse/'records.parquet',saved['file'])
        return saved
    by_id = {r['example_id']:r for r in rows}
    selected = []
    size = source['config']['batch_size']
    for path in sorted((source_output/'raw').glob('*.json')):
        index = int(path.stem)
        expected = old_rows[index*size:(index+1)*size]
        batch = json.loads(path.read_text())
        if (batch['job_fingerprint'] != source['fingerprint'] or
                batch['example_ids'] != [r['example_id'] for r in expected] or
                len(batch['outputs']) != len(expected) or
                batch['outputs_sha256'] != fingerprint(batch['outputs'])):
            raise ValueError('Source generation checkpoint failed verification')
        for row,value in zip(expected,batch['outputs']):
            key = row['example_id']
            if key in by_id:
                if row != by_id[key]:
                    raise ValueError('Source/target inputs differ for '+key)
                selected.append(dict(example_id=key,output_json=json.dumps(value,ensure_ascii=False)))
    if len({r['example_id'] for r in selected}) != len(selected):
        raise ValueError('Duplicate reused question ID')
    file = atomic_parquet(reuse/'records.parquet',selected,
                          pa.schema([('example_id',pa.string()),('output_json',pa.string())]))
    report = dict(job_fingerprint=target['fingerprint'],source_fingerprint=source['fingerprint'],
                  source_path=str(source_output),reused_rows=len(selected),file=file)
    atomic_json(reuse/'manifest.json',report);checkpoint()
    return report


def generate(output, generator, checkpoint=lambda: None):
    """Generate missing batches once, preserving exact text and stop metadata.

    generator(rows) returns one {text,finish_reason,prompt_tokens,output_tokens}
    dictionary per input row. It sees all metadata, but teacher_messages builds
    the actual answer-free prompt. A failed batch is regenerated whole; already
    committed batches are not regenerated. No rewriting or sampling retries.
    """
    output = Path(output)
    job, rows = load_job(output)
    size = job['config']['batch_size']
    reused = {}
    if (output/'reused/manifest.json').exists():
        meta = json.loads((output/'reused/manifest.json').read_text())
        if meta['job_fingerprint'] != job['fingerprint']:
            raise ValueError('Reused answers refer to another job')
        verify(output/'reused/records.parquet',meta['file'])
        reused = {r['example_id']:json.loads(r['output_json'])
                  for r in pq.read_table(output/'reused/records.parquet').to_pylist()}
    for index, start in enumerate(range(0, len(rows), size)):
        path = output/'raw'/f'{index:06d}.json'
        if path.exists():
            continue
        batch_rows = rows[start:start+size]
        pending = [r for r in batch_rows if r['example_id'] not in reused]
        started = time.monotonic()
        fresh = generator(pending) if pending else []
        if len(fresh) != len(pending):
            raise ValueError('Teacher returned wrong number of responses')
        by_id = dict(zip([r['example_id'] for r in pending],fresh))
        values = [reused[r['example_id']] if r['example_id'] in reused else by_id[r['example_id']] for r in batch_rows]
        atomic_json(path, dict(job_fingerprint=job['fingerprint'],
            example_ids=[r['example_id'] for r in batch_rows], outputs=values,
            outputs_sha256=fingerprint(values), seconds=time.monotonic()-started,
            generated_rows=len(pending),reused_rows=len(batch_rows)-len(pending),
            new_output_tokens=sum(v.get('output_tokens',0) for v in fresh)))
        checkpoint()
        print(json.dumps({'generated': min(start+size,len(rows)), 'total':len(rows)}), flush=True)
    batches = list(journal_batches(output))
    seconds = sum(b['seconds'] for _,_,b in batches)
    tokens = sum(v.get('output_tokens',0) for _,_,b in batches for v in b['outputs'])
    new_tokens = sum(b.get('new_output_tokens',sum(v.get('output_tokens',0) for v in b['outputs'])) for _,_,b in batches)
    report = dict(complete=True, job_fingerprint=job['fingerprint'], rows=len(rows),
                  generation_seconds=seconds, output_tokens=tokens,new_output_tokens=new_tokens,
                  new_generations=sum(b.get('generated_rows',len(b['outputs'])) for _,_,b in batches),
                  reused_generations=sum(b.get('reused_rows',0) for _,_,b in batches),
                  output_tokens_per_second=new_tokens/seconds if seconds else None)
    atomic_json(output/'generation.json', report)
    checkpoint()
    return report


def compare(output, executor, checkpoint=lambda: None):
    """Execute only validation pairs across all original groups, with resume.

    executor(context,old_sql,new_sql) returns the actual MySQL result comparison.
    No training response is filtered by agreement with its old SQL.
    """
    output = Path(output)
    totals = Counter()
    for index, rows, batch in journal_batches(output):
        path = output/'comparisons'/f'{index:06d}.json'
        if path.exists():
            saved = json.loads(path.read_text())
            if (saved['raw_sha256'] != batch['outputs_sha256'] or
                    saved['results_sha256'] != fingerprint(saved['results'])):
                raise ValueError('Comparison journal refers to different raw generations')
        else:
            results = {}
            for row, value in zip(rows,batch['outputs']):
                if row['split'] != 'val':
                    continue
                if value.get('finish_reason') != 'stop':
                    results[row['example_id']] = dict(status='incomplete_generation', equal=False)
                    continue
                try:
                    _, query, _ = parse_response(value['text'])
                except ValueError as error:
                    results[row['example_id']] = dict(status='teacher_response_error', equal=False, reason=str(error))
                    continue
                result = executor(row['sql_context'], row['sql'], query)
                if result['status'] == 'infrastructure_error':
                    raise RuntimeError('MySQL infrastructure failed; resume instead of dropping this batch')
                results[row['example_id']] = result
            saved = dict(raw_sha256=batch['outputs_sha256'], results=results,
                         results_sha256=fingerprint(results))
            atomic_json(path, saved)
            checkpoint()
        totals.update(r['status'] for r in saved['results'].values())
    report = dict(complete=True, statuses=dict(totals))
    atomic_json(output/'execution.json', report)
    checkpoint()
    return report


def measure(output, tokenizer, checkpoint=lambda: None):
    """Filter by ORIGINAL group, then tokenize retained text without assigning bins.

    Saves reasoning_ids, sql_ids, assistant_body_ids and counts using the exact
    student tokenizer. These are length-analysis artifacts, NOT final training
    inputs: no numeric thresholds/budget instructions have been chosen yet.
    """
    output = Path(output)
    decisions, retained, lengths, files = [], [], [], {}
    for index, rows, batch in journal_batches(output):
        comparison_path = output/'comparisons'/f'{index:06d}.json'
        saved = json.loads(comparison_path.read_text())
        if (saved['raw_sha256'] != batch['outputs_sha256'] or
                saved['results_sha256'] != fingerprint(saved['results'])):
            raise ValueError('Comparison/generation checksum mismatch')
        chunk = []
        for row,value in zip(rows,batch['outputs']):
            decision,messages = select_response(row,value,saved['results'].get(row['example_id']))
            if messages:
                reasoning, query, _ = parse_response(value['text'])
                ids = {name:tokenizer.encode(text,add_special_tokens=False) for name,text in
                       [('reasoning',reasoning),('sql',query),('assistant_body',value['text'])]}
                decision['reasoning_tokens'] = len(ids['reasoning'])
                record = dict(row, assistant_body=value['text'], teacher_sql=query,
                              reasoning_tokens=len(ids['reasoning']),
                              **{name+'_ids':value for name,value in ids.items()})
                chunk.append(record)
                lengths.append(record['reasoning_tokens'])
                retained.append(record)
            decisions.append(decision)
        if chunk:
            name = f'part-{index:06d}.parquet'
            files[name] = atomic_parquet(output/'analysis'/name, chunk)
        atomic_json(output/'decisions'/f'{index:06d}.json', decisions[-len(rows):])
        checkpoint()
    if not retained:
        raise ValueError('No responses retained; inspect decisions before continuing')
    groups = defaultdict(Counter)
    weak = Counter()
    for d in decisions:
        groups[d['split']+'/'+d['original_group']][d['reason']] += 1
        if d['retained'] and d.get('comparison',{}).get('both_empty'):
            weak['retained_both_empty'] += 1
        if d['retained'] and d.get('comparison',{}).get('both_all_null'):
            weak['retained_both_all_null'] += 1
    stats = describe(lengths)
    train_stats = describe([x['reasoning_tokens'] for x in retained if x['split']=='train'])
    suggestions = (dict(low_max=round(train_stats['p33.333']), medium_max=round(train_stats['p66.667']),
                        high_observed_max=train_stats['max'],source='retained_train_only')
                   if train_stats['count'] else None)
    report = dict(stage='measured_awaiting_user_thresholds', ready=False, thresholds=None,
        tokenizer_sha256=TOKENIZER_SHA256, tasks=len(decisions), retained=len(retained),
        dropped=len(decisions)-len(retained), reasons=dict(Counter(d['reason'] for d in decisions)),
        retention_by_original_group={k:dict(v) for k,v in groups.items()}, weak_agreement=dict(weak),
        reasoning_tokens=stats, train_reasoning_tokens=train_stats,
        suggested_quantiles_only=suggestions,
        per_original_group={s+'/'+g:describe([x['reasoning_tokens'] for x in retained if x['split']==s and x['budget']==g])
                            for s in ('train','val') for g in ('low','medium','high')},
        files=files, job_fingerprint=load_job(output)[0]['fingerprint'],
        note='Length quantiles are suggestions, never adopted automatically. No final training dataset is ready.')
    atomic_json(output/'analysis/manifest.json', report)
    checkpoint()
    return report


def finalize(output, tokenizer, low_max, medium_max, high_max, checkpoint=lambda: None):
    """Assign NEW bins and write loader-compatible assistant-masked SFT shards.

    Call only with explicitly chosen thresholds. The Qwen reasoning/query body
    stays byte-for-byte identical; we prepend the new budget marker and supply
    the corresponding student-visible ceiling. Never truncate overlength rows.
    Selection is NOT rerun on new bins: the original-group policy stays frozen.
    """
    if not 0 < low_max < medium_max < high_max <= CONTEXT:
        raise ValueError('Need 0 < low < medium < high <= student context')
    output = Path(output)
    ceilings = dict(low=low_max, medium=medium_max, high=high_max)
    target = output/'tokenized'
    spec = output/'analysis/manifest.json'
    stats = json.loads(spec.read_text())
    if stats['stage'] != 'measured_awaiting_user_thresholds' or stats['thresholds'] is not None:
        raise ValueError('Measure before selecting final thresholds')
    identity = dict(thresholds=ceilings, analysis_sha256=digest(spec))
    if (target/'thresholds.json').exists():
        if json.loads((target/'thresholds.json').read_text()) != identity:
            raise ValueError('Final thresholds changed; use a separate job output')
    else:
        atomic_json(target/'thresholds.json',identity)
    if (target/'manifest.json').exists():
        completed = json.loads((target/'manifest.json').read_text())
        if completed['source_analysis_sha256'] != identity['analysis_sha256']:
            raise ValueError('Completed export refers to different analysis')
        for relative,meta in completed['files'].items():
            verify(target/relative,meta)
        return completed
    buckets,files,drops = {},{},Counter()
    for index,(name,meta) in enumerate(sorted(stats['files'].items())):
        path = output/'analysis'/name
        verify(path,meta)
        grouped = defaultdict(list)
        for row in pq.read_table(path).to_pylist():
            n = row['reasoning_tokens']
            if not 1 <= n <= high_max:
                drops['reasoning_outside_new_thresholds'] += 1; continue
            budget = 'low' if n <= low_max else 'medium' if n <= medium_max else 'high'
            body = '<budget>'+budget+'</budget>\n'+row['assistant_body']
            messages = [dict(role='user',content=student_user(row,budget,ceilings)),dict(role='assistant',content=body)]
            encoded = encode_conversations(tokenizer,[messages])[0]
            if encoded['sequence_length'] > CONTEXT:
                drops['over_student_context'] += 1; continue
            validate_encoded(encoded,tokenizer.eos_token_id)
            record = dict(example_id='qwen:'+row['split']+':'+budget+':'+row['source_id'],
                          source_id=row['source_id'],source_group=row['schema_group'],
                          split=row['split'],kind='sql',budget=budget,**encoded)
            grouped['sql/'+row['split']+'/'+budget].append(record)
        for bucket,records in grouped.items():
            relative = bucket+f'/part-{index:06d}.parquet'
            files[relative] = atomic_parquet(target/relative,records,SCHEMA)
            meta = buckets.setdefault(bucket,dict(files=[],rows=0))
            meta['files'].append(relative);meta['rows'] += len(records)
        checkpoint()
    if not all(any(b.startswith('sql/'+split+'/') for b in buckets) for split in ('train','val')):
        raise ValueError('Chosen thresholds must leave usable train AND validation examples')
    # This is intentionally a SQL-only manifest. Existing chat and abstention
    # tokenized buckets remain available in the original tokenized bundle.
    report = dict(ready=True,format=FORMAT,labels_shifted=False,tokenizer_sha256=TOKENIZER_SHA256,
        eos_token_id=tokenizer.eos_token_id,thresholds=ceilings,buckets=buckets,files=files,
        excluded=dict(drops),source_analysis_sha256=digest(spec),sql_only=True)
    atomic_json(target/'manifest.json',report)
    checkpoint()
    return report
