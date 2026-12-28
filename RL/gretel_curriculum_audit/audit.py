"""Conservative, bounded source audit; results are evidence, never a new dataset."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time


def audit_existing(files, max_seconds=420):
    """Filter raw TRAIN against all visible historical identity/text records.

    ``files`` is the measured inventory, not a manually chosen training subset.
    Source IDs exclude complete SFT pools, so an unobserved checkpoint draw
    cannot be mistaken for a novel task. Static parsing never earns a native
    execution label. A time bound and every skipped file are reported explicitly.
    """
    import numpy as np
    import pyarrow.parquet as pq
    import sqlglot
    from sqlglot import exp
    from tokenizers import Tokenizer
    from data.ingest_mysql_benchmarks import validate_sql
    from RL.data_preparation.validation import normalized_question, schema_definitions, validate

    started = time.monotonic()
    bundle = Path('/vol/sft/sft-prep-20261206-v1')
    source = bundle/'sources/gretel/train.parquet'
    raw = pq.read_table(source).to_pylist()
    raw_ids = {str(r['id']) for r in raw}
    pool = pq.read_table(bundle/'prepared/mysql-candidates.parquet').to_pylist()
    pool_ids = {str(r['id']) for r in pool}
    pool_questions = {normalized_question(r['sql_prompt']) for r in pool}
    known_ids, known_questions = set(pool_ids), set(pool_questions)
    coverage, skipped, errors = [], [], []

    def collect(value):
        # Only source_id and task text fields count; numeric optimizer/update
        # IDs are not Gretel source identities. Token arrays are never traversed.
        if isinstance(value, dict):
            key = value.get('source_id')
            if key is not None and str(key) in raw_ids:
                known_ids.add(str(key))
            for field in ('question','sql_prompt'):
                text = value.get(field)
                if isinstance(text,str): known_questions.add(normalized_question(text))
            for field in ('prompt','user','user_content','content'):
                text = value.get(field)
                if isinstance(text,str) and 'Question:' in text:
                    known_questions.add(normalized_question(text.rsplit('Question:',1)[1].split('\n\nAssistant:',1)[0].strip()))
            for key, child in value.items():
                if isinstance(child,(dict,list)) and key not in ('input_ids','prompt_ids','labels','response_ids','token_ids','logits'):
                    collect(child)
        elif isinstance(value,list):
            for child in value:
                if isinstance(child,(dict,list)): collect(child)

    for item in files:
        path = Path(item['path'])
        if '/sources/' in str(path) or '/rl_data/' in str(path):
            # Raw candidates and current RL are not SFT exposure. Gretel test is
            # held out separately below; other raw upstream corpora are disclosed.
            continue
        if time.monotonic()-started > max_seconds:
            skipped.append(dict(path=str(path),reason='time_limit')); continue
        suffix = path.suffix
        if suffix not in ('.parquet','.json','.jsonl'): continue
        try:
            before = len(known_ids)
            records = 0
            if suffix == '.parquet':
                cols = [c for c in item.get('columns',[]) if c in ('source_id','id','question','sql_prompt','messages','prompt','user','user_content','content')]
                if not cols:
                    skipped.append(dict(path=str(path),reason='no_identity_or_text_columns')); continue
                for batch in pq.ParquetFile(path).iter_batches(batch_size=512,columns=cols):
                    rows=batch.to_pylist();records+=len(rows)
                    for row in rows:
                        if 'id' in row and str(row['id']) in raw_ids: known_ids.add(str(row['id']))
                    collect(rows)
            else:
                if item['bytes'] > 32_000_000:
                    skipped.append(dict(path=str(path),reason='json_over_32mb')); continue
                if suffix == '.json':
                    collect(json.loads(path.read_text()));records=1
                else:
                    with path.open() as stream:
                        for line in stream:
                            if line.strip(): collect(json.loads(line));records+=1
            coverage.append(dict(path=str(path),records=records,new_source_ids=len(known_ids)-before))
        except Exception as error:
            errors.append(dict(path=str(path),error=str(error)))

    test = pq.read_table(bundle/'sources/gretel/test.parquet',columns=['id','sql_prompt']).to_pylist()
    test_ids={str(r['id']) for r in test}
    test_questions={normalized_question(r['sql_prompt']) for r in test}
    tokenizer=Tokenizer.from_file(str(bundle/'tokenizer/tokenizer.json'))
    funnel=Counter(raw_train=len(raw));reasons=Counter();accepted=[]
    for index,row in enumerate(raw):
        source_id=str(row['id'])
        if source_id in pool_ids: continue
        funnel['absent_from_original_45000_sft_pool']+=1
        if source_id in known_ids: continue
        funnel['absent_from_all_scanned_historical_source_ids']+=1
        q=normalized_question(row['sql_prompt'])
        if q in known_questions: continue
        funnel['absent_from_all_scanned_exact_normalized_questions']+=1
        if source_id in test_ids or q in test_questions: continue
        funnel['absent_from_official_gretel_test_id_and_question']+=1
        if time.monotonic()-started > max_seconds:
            reasons['candidate_time_limit']+=1; continue
        try:
            parts,tables=validate_sql(row['sql_context'],row['sql'])
            funnel['readonly_and_guarded_mysql_static']+=1
            definitions,inserts,schema=schema_definitions(row['sql_context'])
            populated={n.this.this.name.casefold() if isinstance(n.this,exp.Schema) else n.this.name.casefold()
                       for n in inserts if n.expression.expressions}
            if not set(schema).issubset(populated):
                reasons['missing_supplied_population_for_some_tables']+=1; continue
            funnel['all_tables_have_supplied_literal_insert_tuples']+=1
            ddl=';\n'.join(n.meta['source_sql'] for n in definitions)+';'
            schema_tokens=len(tokenizer.encode(ddl).ids)
            columns=sum(len(c) for c in schema.values())
            if len(schema)>2 or columns>12 or schema_tokens>512:
                reasons['schema_over_two_tables_or_twelve_columns_or_512_tokens']+=1;continue
            funnel['short_schema_2tables_12columns_512tokens']+=1
            item=dict(example_id='gretel-audit:'+source_id,question=row['sql_prompt'],
                      mysql_schema=row['sql_context'],reference_sql=row['sql'],validation={})
            checked=validate(item)
            funnel['scope_qualified_and_static_native_syntax_screen']+=1
            accepted.append(dict(source_id=source_id,source_index=index,schema_tokens=schema_tokens,
                                 schema_characters=len(ddl),tables=len(schema),columns=columns,
                                 fixture_tuples=sum(len(n.expression.expressions) for n in inserts),
                                 difficulty=checked['difficulty'],complexity_score=checked['complexity_score'],
                                 source_sql_complexity=row.get('sql_complexity'),
                                 question=row['sql_prompt'],schema=ddl,reference_sql=row['sql'],
                                 context_sha256=hashlib.sha256(row['sql_context'].strip().encode()).hexdigest()))
        except Exception as error:
            reasons[str(error)[:150]]+=1
        if index%1000==0: print(json.dumps(dict(index=index,accepted=len(accepted),seconds=time.monotonic()-started)),flush=True)

    def stats(values):
        if not values:return dict(count=0)
        return dict(count=len(values),min=min(values),median=float(np.median(values)),
                    p90=float(np.percentile(values,90)),max=max(values))
    accepted.sort(key=lambda r:hashlib.sha256(r['source_id'].encode()).hexdigest())
    return dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                raw_columns=pq.ParquetFile(source).schema_arrow.names,
                original_sft_pool_rows=len(pool),original_sft_pool_unique_ids=len(pool_ids),
                all_scanned_historical_ids=len(known_ids),all_scanned_questions=len(known_questions),
                official_test_rows=len(test),funnel=dict(funnel),rejections=dict(reasons),
                difficulty=dict(Counter(r['difficulty'] for r in accepted)),
                source_complexity=dict(Counter(r['source_sql_complexity'] for r in accepted)),
                sizes={key:stats([r[key] for r in accepted]) for key in ('schema_tokens','schema_characters','tables','columns','fixture_tuples','complexity_score')},
                accepted_source_ids=[r['source_id'] for r in accepted],samples=accepted[:30],
                coverage=coverage,skipped=skipped,errors=errors,seconds=time.monotonic()-started,
                native_verified=0,static_only=len(accepted),
                limitations=['Native MySQL execution not run; static acceptance is not server or semantic verification.',
                  'All recognized historical source IDs and exact normalized questions were excluded, including evaluation records.',
                  'Exact normalized question exclusion is stronger than question-plus-schema exclusion, but transformed/paraphrased tasks may remain.',
                  'Weights, flat token binaries, oversized JSON, and unavailable pretraining source manifests are not decoded.',
                  'Supplied INSERT tuples do not prove that all relevant rows are useful or the natural-language reference is correct.'])


def audit_schema_overlap(previous, max_seconds=240):
    """Measure schema reuse for already accepted IDs, without repeating filtering.

    Schema identity preserves table/column names and MySQL type names and ignores
    column order. This is the same structural signature used by RL validation;
    it is stricter than renamed-schema similarity. All 45k original SFT sources
    are covered through the original optional-zero train and validation files.
    """
    import pyarrow.parquet as pq
    from RL.data_preparation.validation import schema_definitions, lower_identifiers

    started=time.monotonic();bundle=Path('/vol/sft/sft-prep-20261206-v1')
    errors=[];historical=set();historical_ddl=set();rows=0
    def signature(text):
        definitions,_,schema=schema_definitions(text)
        structural=repr(sorted((name,sorted(cols.items())) for name,cols in schema.items()))
        # DDL identity additionally preserves column order and constraints.
        # Identifier case and table declaration order do not create novelty.
        ddl=';'.join(sorted(lower_identifiers(node).sql(dialect='mysql',comments=False) for node in definitions))
        return hashlib.sha256(structural.encode()).hexdigest(),hashlib.sha256(ddl.encode()).hexdigest()
    if 'historical_schema_keys' in previous:
        historical=set(previous['historical_schema_keys'])
        historical_ddl=set(previous['historical_ddl_keys'])
        rows=previous['original_sft_schema_rows']
    else:
        for split in ('train','val'):
            path=bundle/f'splits-v1/sql_optional_zero/{split}.parquet'
            for batch in pq.ParquetFile(path).iter_batches(batch_size=512,columns=['schema']):
                for row in batch.to_pylist():
                    try:
                        structural,ddl=signature(row['schema'])
                        historical.add(structural);historical_ddl.add(ddl)
                    except Exception as error: errors.append(str(error))
                    rows+=1
    accepted=set(previous['accepted_source_ids'])
    compared=0;overlap=[];unique=[];postoffset=[];exact_ddl_overlap=[]
    original=pq.read_table(bundle/'sources/gretel/train.parquet',columns=['id','sql_context']).to_pylist() if accepted else []
    for index,row in enumerate(original):
        source_id=str(row['id'])
        if source_id not in accepted:continue
        if time.monotonic()-started>max_seconds:break
        try:
            key,ddl=signature(row['sql_context'])
        except Exception as error:
            errors.append(str(error));continue
        compared+=1
        if ddl in historical_ddl:exact_ddl_overlap.append(source_id)
        if key in historical:overlap.append(source_id)
        else:
            unique.append(source_id)
            if index>=67804:postoffset.append(source_id)
    return dict(original_sft_schema_rows=rows,original_sft_unique_schema_signatures=len(historical),
                candidate_count=len(accepted),compared=compared,same_schema_as_sft=len(overlap),
                same_normalized_ddl_as_sft=len(exact_ddl_overlap),
                schema_disjoint=len(unique),schema_disjoint_after_historical_ingestion_offset=len(postoffset),
                schema_disjoint_source_ids=unique,postoffset_schema_disjoint_source_ids=postoffset,
                same_schema_source_ids=overlap,errors=errors,seconds=time.monotonic()-started,
                historical_schema_keys=sorted(historical),historical_ddl_keys=sorted(historical_ddl),
                complete=compared==len(accepted) and rows==45000 and not errors,
                signature='Sorted table names and sorted column-name/MySQL-type pairs; same signature as RL validator.',
                limitation='No renamed-schema or semantic similarity test; missing historical corpus sources remain uncovered.')
