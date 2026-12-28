"""Bounded selection from the existing Gretel shortlist, without new examples.

The scan indexes candidate questions rather than the historical corpus. This
keeps memory proportional to the 10k shortlist while checking visible text.
Lexical similarity is a conservative screen, never semantic deduplication.
"""
from collections import Counter, defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import re
import time
import unicodedata

from .export import _json as save_json, _jsonl as save_jsonl

TOKEN_FIELDS = {'input_ids','prompt_ids','labels','response_ids','token_ids','logits'}
TEXT_FIELDS = {'question','sql_prompt'}
IDENTITY_FIELDS = {'source_id','id','provided_schema_source_id'}
SCAN_COLUMNS = IDENTITY_FIELDS | TEXT_FIELDS | {'messages','prompt','user','user_content','content'}


def normalize(text):
    """Case/Unicode/punctuation normalization; words and numbers remain distinct."""
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def literal_template(text):
    """Catch literal-only rewrites, e.g. 'above 10' versus 'above 20'."""
    text = re.sub(r"'[^']*'|\"[^\"]*\"|\b\d+(?:\.\d+)?\b", ' LITERAL ', text)
    return normalize(text)


def shingles(text):
    words = normalize(text).split()
    # Three-word shingles preserve local wording; single short questions still
    # receive a retrievable key and are checked with exact normalized matching.
    return frozenset(' '.join(words[i:i+3]) for i in range(max(1,len(words)-2)))


class CandidateOverlap:
    """Index candidate text and mark exact, literal-template, and lexical hits.

    Threshold is Jaccard >= .80 over word trigrams, with >= 4 shared trigrams.
    Full inverted indexing has no probabilistic MinHash false negatives for
    that rule. Paraphrases and semantic equivalence remain outside its scope.
    """
    def __init__(self, candidates):
        self.exact=defaultdict(set); self.templates=defaultdict(set)
        self.index=defaultdict(set); self.parts={}; self.hits={}; self.seen=set()
        for source_id,question in candidates.items():
            self.exact[normalize(question)].add(source_id)
            self.templates[literal_template(question)].add(source_id)
            parts=shingles(question);self.parts[source_id]=parts
            for part in parts:self.index[part].add(source_id)

    def observe(self, question, path):
        """Record evidence for candidate matches against one historical question."""
        key=normalize(question)
        if not key or key in self.seen:return
        self.seen.add(key)
        for reason,ids in (('normalized_question',self.exact.get(key,())),
                           ('literal_template',self.templates.get(literal_template(question),()))):
            for source_id in ids:
                self.hits.setdefault(source_id,dict(reason=reason,path=str(path),question=question[:500]))
        words = key.split()
        parts = frozenset(' '.join(words[i:i+3]) for i in range(max(1,len(words)-2)))
        size = len(parts)
        if size < 4:
            return
        # Jaccard >= 4/5 needs at least ceil(4*size/5) shared historical
        # trigrams. It therefore shares at least one member of any prefix of
        # size-ceil(4*size/5)+1 trigrams. Try the rarest trigrams first to avoid
        # walking large postings for generic phrases such as "what is the".
        minimum = max(4,(4*size+4)//5)
        rare = sorted(parts,key=lambda part:len(self.index.get(part,())))
        candidates = set()
        for part in rare[:size-minimum+1]:
            candidates.update(self.index.get(part,()))
        for source_id in candidates-self.hits.keys():
            other = self.parts[source_id]
            if 5*len(other)<4*size or 5*size<4*len(other):
                continue
            shared = len(parts&other)
            union = size+len(other)-shared
            if shared>=4 and 5*shared>=4*union:
                self.hits[source_id]=dict(reason='word_trigram_jaccard',similarity=shared/union,
                                         path=str(path),question=question[:500])


def historical_values(value):
    """Yield IDs/questions recursively; token tensors never become task text."""
    if isinstance(value,dict):
        for key in IDENTITY_FIELDS:
            if value.get(key) is not None:yield 'id',str(value[key])
        for key in TEXT_FIELDS:
            if isinstance(value.get(key),str):yield 'question',value[key]
        for key in ('prompt','user','user_content','content'):
            text=value.get(key)
            if isinstance(text,str) and 'Question:' in text:
                yield 'question',text.rsplit('Question:',1)[1].split('\n\nAssistant:',1)[0].strip()
        for key,child in value.items():
            if key not in TOKEN_FIELDS and isinstance(child,(dict,list)):
                yield from historical_values(child)
    elif isinstance(value,list):
        for child in value:
            if isinstance(child,(dict,list)):yield from historical_values(child)


def operation_flags(sql):
    """Measure SQL AST operations; source difficulty labels do not imply features."""
    import sqlglot
    from sqlglot import exp
    tree=sqlglot.parse_one(sql,read='mysql')
    kinds={'join':exp.Join,'group_by':exp.Group,'having':exp.Having,'window':exp.Window,
           'subquery':exp.Subquery,'cte':exp.CTE,'set_operation':exp.SetOperation,
           'order_by':exp.Order,'limit':exp.Limit,'aggregate':exp.AggFunc,'filter':exp.Where}
    return {name:bool(tree.find(cls)) for name,cls in kinds.items()}


def diverse_order(records):
    """Round-robin actual SQL-operation/difficulty strata deterministically."""
    groups=defaultdict(list)
    for row in records:
        flags=tuple(k for k,v in row['operation_flags'].items() if v)
        groups[(row['difficulty'],flags)].append(row)
    queues=[]
    for key in sorted(groups):
        queues.append(deque(sorted(groups[key],key=lambda r:hashlib.sha256(r['source_id'].encode()).hexdigest())))
    output=[]
    while queues:
        rest=[]
        for queue in queues:
            output.append(queue.popleft())
            if queue:rest.append(queue)
        queues=rest
    return output


def scan_visible(candidates, files, root, deadline_epoch):
    """Scan available historical and current-RL text, recording every coverage gap.

    Raw upstream corpora are not exposure except explicit test/validation files.
    Source IDs are checked independently of wording. The bounded deadline is a
    resource limit; uncovered files remain visible in the returned report.
    """
    import pyarrow.parquet as pq
    overlap=CandidateOverlap(candidates);ids=set(candidates);id_hits={}
    coverage=[];skipped=[];errors=[]
    paths={item['path']:item for item in files}
    # Current RL may have appeared since the cached inventory. Discover its
    # text artifacts without touching binaries or the output being assembled.
    visible_rl=Path('/vol/rl_data')
    if visible_rl.exists():
        for path in visible_rl.rglob('*'):
            if path.is_file() and path.suffix in ('.json','.jsonl','.parquet') and root not in path.parents:
                paths.setdefault(str(path),dict(path=str(path),bytes=path.stat().st_size))
    ordered=sorted(paths.values(),key=lambda r:(0 if r['path'].endswith('.parquet') else 1,r['path']))
    for item in ordered:
        path=Path(item['path'])
        if root==path or root in path.parents:continue
        if path.suffix not in ('.json','.jsonl','.parquet'):continue
        if '/sources/' in str(path) and not any(k in path.name.casefold() for k in ('test','val','dev')):continue
        if time.time()>=deadline_epoch:
            skipped.append(dict(path=str(path),reason='scan_deadline'));continue
        if not path.exists():
            skipped.append(dict(path=str(path),reason='not_mounted'));continue
        count=0
        def consume(value):
            nonlocal count
            for kind,text in historical_values(value):
                count+=1
                if kind=='id' and text in ids:id_hits.setdefault(text,str(path))
                elif kind=='question':overlap.observe(text,path)
        try:
            if path.suffix=='.parquet':
                parquet=pq.ParquetFile(path)
                columns=[c for c in parquet.schema_arrow.names if c in SCAN_COLUMNS]
                if not columns:
                    skipped.append(dict(path=str(path),reason='no_identity_or_text_columns'));continue
                for batch in parquet.iter_batches(batch_size=1024,columns=columns):
                    consume(batch.to_pylist())
                    if time.time()>=deadline_epoch:raise TimeoutError('partial_file_deadline')
            elif path.suffix=='.jsonl':
                with path.open() as stream:
                    for n,line in enumerate(stream):
                        if line.strip():consume(json.loads(line))
                        if n%1024==0 and time.time()>=deadline_epoch:raise TimeoutError('partial_file_deadline')
            else:
                if path.stat().st_size>32_000_000:
                    skipped.append(dict(path=str(path),reason='json_over_32mb'));continue
                consume(json.loads(path.read_text()))
            coverage.append(dict(path=str(path),identity_and_question_values=count))
        except Exception as error:errors.append(dict(path=str(path),error=str(error)))
    return overlap,id_hits,dict(coverage=coverage,skipped=skipped,errors=errors,
        unique_historical_questions=len(overlap.seen),source_id_hits=id_hits,text_hits=overlap.hits,
        methodology='Exact source IDs; NFKC/case/punctuation normalized questions; quoted/numeric literal templates; full word-trigram inverted index, Jaccard >=0.80 and >=4 shared trigrams.',
        semantic_deduplication=False,global_pretraining_coverage='unavailable: original full pretraining source text/manifests are not mounted; flat token binaries and model weights are not decoded')


def prepare(root:Path, deadline_epoch:float):
    """Write <=3500 candidates with a 200-row stratified pilot as their prefix.

    ``root`` is a new RL output folder; all mounted sources remain unchanged.
    ``deadline_epoch`` is the caller's hard wall-clock stop. Tokenization reuses
    the original SFT zero-budget role/header encoder; answers remain reward data.
    No execution or model sampling occurs here.
    """
    import pyarrow.parquet as pq
    from RL.data_preparation.validation import validate
    from RL.data_preparation.final_export import load_student_configuration,prompt_record,connected_database_split
    started=time.time();root=Path(root);root.mkdir(parents=True,exist_ok=True)
    cache=Path(os.environ.get('RL_GRETEL_AUDIT_CACHE',Path(__file__).resolve().parents[1]/'gretel_curriculum_audit'))
    previous=json.loads((cache/'audit.json').read_text())
    shortlist=json.loads((cache/'schema-overlap.json').read_text())
    schema_index=json.loads((cache/'schema-index.json').read_text())
    inventory=json.loads((cache/'inventory.json').read_text())
    allowed=set(shortlist['postoffset_schema_disjoint_source_ids'])
    bundle=Path('/vol/sft/sft-prep-20261206-v1')
    source=bundle/'sources/gretel/train.parquet'
    raw=[r for r in pq.read_table(source).to_pylist() if str(r['id']) in allowed]
    questions={str(r['id']):r['sql_prompt'] for r in raw}
    # Reserve enough time for parsing/tokenization and publish the pilot early.
    scan_deadline=min(deadline_epoch-90,started+150)
    overlap,id_hits,report=scan_visible(questions,inventory['files'],root,scan_deadline)
    report['cached_historical_audit']={k:previous[k] for k in ('source_sha256','all_scanned_historical_ids','all_scanned_questions','coverage','skipped','errors')}
    report['cached_schema_overlap']={k:v for k,v in shortlist.items() if not k.endswith('_source_ids')}
    rejected=Counter();records=[];historical_schemas=set(schema_index['historical_schema_keys'])
    seen_questions=set();seen_templates=set()
    for row in raw:
        if time.time()>deadline_epoch-30:rejected['preparation_deadline']+=1;continue
        sid=str(row['id']);q=normalize(row['sql_prompt']);template=literal_template(row['sql_prompt'])
        if sid in id_hits:rejected['historical_source_id']+=1;continue
        if sid in overlap.hits:rejected[overlap.hits[sid]['reason']]+=1;continue
        if q in seen_questions or template in seen_templates:rejected['within_candidate_normalized_or_literal_template']+=1;continue
        try:
            record=validate(dict(example_id='gretel-final:'+sid,source='gretel',source_id=sid,
                original_split='train',dialect='mysql',question=row['sql_prompt'],
                mysql_schema=row['sql_context'],reference_sql=row['sql'],validation={}))
            if record['schema_fingerprint'] in historical_schemas:
                rejected['historical_schema_signature']+=1;continue
            # Missing synthetic database identities derive from the schema;
            # real qualified database names remain intact for the SQL guard.
            record['database_id']=record.get('database_id') or 'gretel_'+record['schema_fingerprint'][:20]
            record['operation_flags']=operation_flags(record['reference_sql'])
            record['original_context']=row['sql_context']
            record['source_revision']=previous['source_sha256']
            records.append(record);seen_questions.add(q);seen_templates.add(template)
        except Exception as error:rejected['static:'+str(error)[:120]]+=1
    # Union schemas and real database identities before assigning either side.
    # One database may have multiple schema versions; they must stay together.
    split_train,split_validation=connected_database_split(records,validation_target=round(.15*len(records)))
    for record in split_train:record['verifier_split']=record['split']='train'
    for record in split_validation:record['verifier_split']=record['split']='validation'
    ordered=diverse_order(records)
    # Apply the identical lexical rule within the new pool. A candidate index
    # over accepted rows prevents sibling literal/wording variants from crossing
    # splits, even if their exact schema signatures differ.
    kept=[]; local_parts={}; local_index=defaultdict(set)
    for record in ordered:
        parts=shingles(record['question']); possible=Counter()
        for part in parts:
            for old in local_index.get(part,()):possible[old]+=1
        duplicate=any(n>=4 and n/(len(parts)+len(local_parts[old])-n)>=.80
                      for old,n in possible.items())
        if duplicate:
            rejected['within_candidate_word_trigram_jaccard']+=1;continue
        sid=record['source_id'];local_parts[sid]=parts
        for part in parts:local_index[part].add(sid)
        kept.append(record)
    ordered=kept
    # Exactly 30 validation tasks in the pilot while retaining schema grouping.
    # Assignment is never changed to hit a quota: selection takes enough rows
    # from each already assigned population.
    train=[r for r in ordered if r['verifier_split']=='train']
    validation=[r for r in ordered if r['verifier_split']=='validation']
    pilot=diverse_order(train[:170]+validation[:30])
    if len(pilot)!=200:raise ValueError(f'Need 200 screened pilot rows, found {len(pilot)}')
    pilot_ids={r['source_id'] for r in pilot}
    ordered=pilot+[r for r in ordered if r['source_id'] not in pilot_ids]
    tokenizer,_=load_student_configuration(bundle/'tokenizer')
    candidates=[]
    for record in ordered[:3500]:
        if time.time()>deadline_epoch-5:break
        record=prompt_record(record,tokenizer)
        if record['context_eligible']:candidates.append(record)
    # Context exclusions can only affect later rows with these short schemas;
    # enforce the exact pilot invariant rather than silently shortening it.
    if len(candidates)<200 or {r['source_id'] for r in candidates[:200]}!=pilot_ids:
        raise ValueError('Pilot changed during context/tokenization filtering')
    save_jsonl(root/'candidates.jsonl',candidates);save_jsonl(root/'pilot.jsonl',candidates[:200])
    report.update(shortlist_rows=len(allowed),screened_rows=len(raw),eligible_before_cap=len(records),
                  rejections=dict(rejected),candidate_rows=len(candidates),pilot_rows=200,
                  candidate_distribution=dict(Counter(r['difficulty'] for r in candidates)),
                  pilot_distribution=dict(Counter(r['difficulty'] for r in candidates[:200])),
                  pilot_operations=dict(Counter(k for r in candidates[:200] for k,v in r['operation_flags'].items() if v)),
                  pilot_splits=dict(Counter(r['verifier_split'] for r in candidates[:200])),
                  elapsed_seconds=time.time()-started,
                  coverage_complete=not report['errors'] and not any(s['reason'] in ('scan_deadline','not_mounted','json_over_32mb') for s in report['skipped']))
    save_json(root/'overlap-report.json',report)
    return {k:report[k] for k in ('shortlist_rows','candidate_rows','pilot_rows','pilot_splits','pilot_operations','rejections','coverage_complete','elapsed_seconds')}
