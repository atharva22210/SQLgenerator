"""Train-only hard extension; fail closed on missing evidence and preserve base data."""
from collections import Counter
from pathlib import Path
import hashlib,json,time
from datetime import datetime,timezone
import sqlglot
from sqlglot import exp

ROOT=Path('/vol/rl_data/rl-mysql-20261226-v1/hard-extension-20261227-v2')
BASE=Path('/vol/rl_data/rl-mysql-20261226-v1/finalization-20261226-v1/spiderman-15min-v1/frozen-verified')
FREEZE=datetime(2026,12,26,18,59,tzinfo=timezone.utc).timestamp()
DEADLINE=datetime(2026,12,26,19,3,6,tzinfo=timezone.utc).timestamp()

def rows(path):
    if not path.exists():return []
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def digest(value):return hashlib.sha256(value.encode()).hexdigest()

def normalized(text):return ' '.join(str(text).casefold().split())

def features(sql):
    """Measure distinct structural mechanisms, not superficial SQL length."""
    tree=sqlglot.parse_one(sql,read='mysql')
    count=lambda cls:len(list(tree.find_all(cls)))
    aliases={t.alias_or_name.casefold() for t in tree.find_all(exp.Table)}
    correlated=0
    for sub in tree.find_all(exp.Subquery):
        local={t.alias_or_name.casefold() for t in sub.find_all(exp.Table)}
        correlated+=int(any(c.table.casefold() in aliases-local for c in sub.find_all(exp.Column) if c.table))
    def depth(node):
        best=0
        for query in node.find_all(exp.Query):
            n=0;parent=query.parent
            while parent is not None:
                n+=int(isinstance(parent,exp.Query));parent=parent.parent
            best=max(best,n)
        return best
    f=dict(joins=count(exp.Join),ctes=count(exp.CTE),subqueries=count(exp.Subquery),correlated_subqueries=correlated,
           windows=count(exp.Window),groups=count(exp.Group),having=count(exp.Having),set_operations=count(exp.SetOperation),
           nesting_depth=depth(tree))
    mechanisms=sum(bool(f[k]) for k in ('joins','ctes','subqueries','windows','groups','having','set_operations'))
    nontrivial=f['joins']>=2 or f['ctes'] or f['correlated_subqueries'] or f['windows'] or f['having'] or f['set_operations'] or (f['subqueries'] and f['groups'])
    f['eligible_medium_hard']=bool(nontrivial and mechanisms>=2)
    f['difficulty']='hard' if f['correlated_subqueries'] or f['windows'] or f['set_operations'] or mechanisms>=4 else 'medium' if f['eligible_medium_hard'] else 'easy'
    template=tree.copy().transform(lambda n:exp.Literal.string('?') if isinstance(n,exp.Literal) else n)
    f['ast_template_sha256']=digest(template.sql(dialect='mysql',comments=False))
    return f

def schema_fingerprint(row):
    if row.get('schema_fingerprint'):return row['schema_fingerprint']
    tables={}
    for node in sqlglot.parse(row.get('mysql_schema',''),read='mysql'):
        if isinstance(node,exp.Create) and node.kind=='TABLE' and isinstance(node.this,exp.Schema):
            tables[node.this.this.name.casefold()]={c.name.casefold():c.args['kind'].sql(dialect='mysql') for c in node.this.expressions if isinstance(c,exp.ColumnDef)}
    return digest(repr(sorted((t,sorted(c.items())) for t,c in tables.items()))) if tables else None

def freeze(volume):
    """Wait only to the fixed cut-off, then freeze fully validated available rows."""
    ROOT.mkdir(parents=True,exist_ok=True)
    status=ROOT/'freeze-controller.json'
    status.write_text(json.dumps({'state':'waiting','freeze_utc':'2026-12-26T18:59:00+00:00','hard_deadline_utc':'2026-12-26T19:03:06+00:00'}))
    volume.commit()
    while time.time()<FREEZE:
        time.sleep(min(10,FREEZE-time.time()))
    volume.reload()
    out=ROOT/'frozen'
    if (out/'completion.json').exists():return json.loads((out/'report.json').read_text())
    report=json.loads((BASE/'report.json').read_text())
    assert report['training']['rows']==2020 and report['validation']['rows']==253
    train=rows(BASE/'train.jsonl');val=rows(BASE/'validation.jsonl')
    external=rows(BASE/'external_eval/official.jsonl')
    held=val+[r for r in external if r.get('source')=='spiderman' and r.get('original_split')=='test']
    held+=rows(BASE.parents[1]/'external_static.jsonl')
    held_schema={schema_fingerprint(r) for r in held};held_schema.discard(None)
    held_db={str(r['database_id']).casefold() for r in held if r.get('database_id')}
    original_tasks={(r.get('schema_fingerprint'),r.get('sql_fingerprint')) for r in train}
    original_sql={normalized(r['reference_sql']) for r in train}
    original_question={normalized(r['question']) for r in train}
    incoming=rows(ROOT/'recovery/records.jsonl')+rows(ROOT/'generation/records.jsonl')
    accepted=[];quarantine=[];seen=set();templates=Counter();reasons=Counter()
    for row in sorted(incoming,key=lambda r:r['example_id']):
        why=None
        try:
            f=features(row['reference_sql'])
            sem=row.get('semantic_validation',{});execution=row.get('execution_validation',{});mutation=row.get('mutation_validation',row.get('mutation',{}))
            v=row.get('validation',{})
            semantic_ok=sem.get('accepted') is True
            native_ok=execution.get('execution_status')=='passed' and execution.get('adequate_populated_fixture') is True
            mutant_ok=mutation.get('output_different') is True
            task=(row.get('schema_fingerprint'),row.get('sql_fingerprint'))
            if row['example_id']=='nvidia:REC-04392B43-55847':why='manual_temporal_filter_ranking_ambiguity'
            elif row.get('dialect','').casefold()!='mysql':why='not_mysql'
            elif row.get('original_split')!='train':why='not_training_source'
            elif row.get('schema_fingerprint') in held_schema or (row.get('database_id') and str(row['database_id']).casefold() in held_db):why='held_out_database_or_schema'
            elif task in original_tasks or normalized(row['reference_sql']) in original_sql or normalized(row['question']) in original_question:why='original_training_task_overlap'
            elif not semantic_ok:why='missing_or_failed_semantic_validation'
            elif not native_ok:why='missing_or_failed_native_population_validation'
            elif not mutant_ok:why='missing_or_failed_meaningful_mutation_validation'
            elif not f['eligible_medium_hard']:why='insufficient_structural_complexity'
            elif task in seen:why='duplicate_schema_sql'
            elif templates[(row.get('schema_fingerprint'),f['ast_template_sha256'])]>=8:why='near_template_repetition_cap'
            if why is None:
                row=dict(row,structural_features=f,difficulty=f['difficulty'],split='train',extension_version='hard-extension-20261227-v2',reward_verification_mode='native_mysql_execution')
                accepted.append(row);seen.add(task);templates[(row.get('schema_fingerprint'),f['ast_template_sha256'])]+=1
        except Exception as e:why='invalid_export_record_'+type(e).__name__
        if why:reasons[why]+=1;quarantine.append({'reason':why,'record':row})
    out.mkdir(exist_ok=False)
    def dump(name,records):
        (out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    dump('extension.jsonl',accepted);dump('quarantined.jsonl',quarantine)
    report={'status':'frozen_validated_available_extension','extension_train_count':len(accepted),'original_train_count':2020,'original_validation_count':253,'combined_training_count':2020+len(accepted),'original_dataset_path':str(BASE),'original_files_unchanged':True,'incoming':len(incoming),'filter_reasons':dict(reasons),'sources':dict(Counter(r['source'] for r in accepted)),'difficulty':dict(Counter(r['difficulty'] for r in accepted)),'freeze_utc':datetime.now(timezone.utc).isoformat(),'deadline_met':time.time()<DEADLINE,'training_started':False,'model_weights_modified':False,'token_length_statistics':'Available original row fields preserved; tokenization not fabricated.','difficulty_note':'New labels are structural heuristics, not human judgments and not directly comparable to the prior dataset rubric.','validation_policy':'Original253 unchanged; extensiontrain-only; originalval and Spiderofficialtest whole DB/schema excluded.','cost_artifacts':[str(ROOT/'recovery/summary.json'),str(ROOT/'generation/summary.json')]}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'Takeaways.md').write_text('# Hard extension v2\n\nQuestion: can completed validated medium/hard records extend the frozen SpiderMan training pool?\n\nMeasured extension training rows: '+str(len(accepted))+'. Combined training: '+str(2020+len(accepted))+', excluding unchanged253validation.\n\nOnly rows with semantic acceptance, successful native execution on adequate populated fixtures, meaningful mutation rejection and nontrivial measured structural mechanisms were eligible. Pending/missing validations were quarantined.\n\nNo policy training or model weights changed. See report.json and per-record provenance. Judge labels remain proxies and finite fixture mutations do not prove universal equivalence.\n')
    files={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in out.iterdir() if p.is_file()}
    (out/'completion.json').write_text(json.dumps({'files':files,'freeze_utc':report['freeze_utc'],'extension_train_count':len(accepted),'training_started':False},indent=2)+'\n')
    status.write_text(json.dumps({'state':'complete','path':str(out),'extension_train_count':len(accepted),'freeze_utc':report['freeze_utc']}))
    volume.commit();return report
