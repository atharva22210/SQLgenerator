"""Screen provenance-checked FINCH rows and profile the original SFT-1."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gzip
import json
import shutil
import tarfile
from pathlib import Path
import time

import modal
import sqlglot
from sqlglot import exp

from RL.baseline_goldilocks.common import TOKENIZER, volume, write_json
from RL.data_preparation.final_export import load_student_configuration, prompt_record, save_jsonl
from RL.external_source_profile.business_pilot.run import matches_upstream
from RL.external_source_profile.business_pilot.sources import NAMES
from RL.external_source_profile.final_business.export import cached_references
from RL.external_source_profile.final_business.gpu import app as inference_app, generate
from RL.external_source_profile.final_business.prepare import CHECKPOINT_TRAINING_RELEASE
from RL.external_source_profile.final_business.profile import guarded_batch, metrics, parser_crash
from RL.external_source_profile.final_business.screen import mutations
from RL.external_source_profile.final_business.settings import BUDGETS, ROOT as BUSINESS
from RL.external_source_profile.prepare import overlap_report, read_rows
from RL.external_source_profile.scoring import parseable
from RL.gretel_rl_final.selection import normalize
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image

ROOT = Path('/vol/rl_data/finch-business-20261229-v1')
STAGED = ROOT/'staged'
PILOT_SHARDS = 8
PROFILE_SHARDS = 4
EXPANSION_SHARDS = 12
LEDGER_FIXTURE = 'finch-book_sql-book_sql-ledger-lossless'
MIXED_LEDGER_COLUMNS = {'quantity', 'rate'}
app = modal.App('sqlgen-finch-extension')
app.include(inference_app)
image = mysql_image.add_local_python_source('RL', 'SFT')
historical = modal.Volume.from_name('sqlgen-data', environment_name='main')
posttrain = modal.Volume.from_name('post-train-data', environment_name='main')
PATHS = {'/vol': volume, '/historical': historical, '/posttrain': posttrain}


def rl_overlap_paths():
    """Inventory record manifests, skipping repeated scored responses and caches."""
    names = {'train', 'validation', 'test', 'dev', 'official', 'heldout', 'candidates',
             'accepted', 'selected', 'pilot', 'profile-panel', 'panel', 'train-panel',
             'validation-panel', 'unresolved', 'results'}
    roots = [Path('/vol/rl_data'), Path('/historical/rl_data'), Path('/posttrain/rl_data'),
             Path('/vol/rl_experiments/external-source-profile-20261229-v1')]
    exclude = {'fixtures', 'fixture', 'reference-cache', 'references', 'generation', 'scored',
               'cases', 'records', 'strength', 'cache', 'raw'}
    paths = set()
    for root in roots:
        for path in root.rglob('*'):
            if ROOT in path.parents or exclude.intersection(path.parts):
                continue
            if path.suffix in ('.jsonl', '.json', '.parquet') and (
                    path.stem in names or path.parent.name in ('official', 'external_eval', 'queue', 'profile-panels')):
                paths.add(path)
    return sorted(paths)


@app.function(image=image, volumes=PATHS, cpu=4, memory=11000, timeout=850, scaledown_window=5)
def prepare(cutoff: float):
    """Run original historical and RL overlap rules before spending JEV calls."""
    volume.reload()
    started = time.time()
    bundle=ROOT/'staged-bundle.tar.gz'
    ready_by=min(cutoff,started+220)
    while not bundle.exists() and not (STAGED/'candidates.jsonl').exists() and time.time()<ready_by:
        time.sleep(5)
        volume.reload()
    if bundle.exists() and not (STAGED/'candidates.jsonl').exists():
        STAGED.mkdir(parents=True,exist_ok=True)
        with tarfile.open(bundle,'r:gz') as archive:
            members = [member for member in archive.getmembers()
                       if not any(part.startswith('._') for part in Path(member.name).parts)]
            archive.extractall(STAGED,members=members,filter='data')
    for archive in (ROOT/'large-fixtures').glob('*/*.csv.gz'):
        target=STAGED/'fixtures'/archive.parent.name/archive.stem
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp=target.with_suffix('.partial')
            with gzip.open(archive,'rb') as compressed, tmp.open('wb') as restored:
                shutil.copyfileobj(compressed,restored)
            tmp.replace(target)
    rows = read_rows(STAGED/'candidates.jsonl')
    rl_paths = rl_overlap_paths()
    needed = [BUSINESS/'frozen'/name for name in ('train.jsonl', 'validation.jsonl')]
    needed += [STAGED/'official-heldout.jsonl']
    coverage = overlap_report(rows, min(cutoff, started+790), include_holdouts=True,
                              extra_required=set(rl_paths+needed))
    manifest = json.loads((CHECKPOINT_TRAINING_RELEASE/'manifest.json').read_text())
    checked = {r['path'] for r in coverage['covered']}
    for budget in BUDGETS:
        members = [str(CHECKPOINT_TRAINING_RELEASE/name) for bucket, value in manifest['buckets'].items()
                   if bucket.startswith('sql/') and bucket.endswith('/'+budget) for name in value['files']]
        if not members or set(members)-checked:
            coverage['unresolved'].append(dict(reason='incomplete_original_budget', budget=budget))
    missing = set(map(str, rl_paths+needed))-checked
    seen = {}
    within = {}
    blocked = set(coverage['excluded_source_ids'])
    clean = []
    for row in rows:
        sid = row['source_id']
        if sid in blocked:
            continue
        question = normalize(row['question'])
        if question in seen:
            within[sid] = seen[question]
            continue
        clean.append(row)
        seen[question] = sid
    coverage.update(rl_paths=list(map(str, rl_paths)), missing_rl_paths=sorted(missing), within_pool=within,
                    coverage_complete=not (missing or coverage['unresolved']))
    write_json(ROOT/'overlap-audit.json', coverage)
    for phase, subset, shards in (
            ('pilot', [r for r in clean if r['split']=='train'][:200] +
             [r for r in clean if r['split']=='validation'][:40], PILOT_SHARDS),
            ('reserve', [r for r in clean if r['split']=='train'][200:], EXPANSION_SHARDS)):
        if not coverage['coverage_complete']:
            subset = []
        for shard in range(shards):
            save_jsonl(ROOT/'queue'/phase/f'{shard:02}.jsonl', subset[shard::shards])
    summary = dict(covered=len(checked), historical_questions=coverage['unique_historical_questions'],
                   rl_files=len(rl_paths), audited_candidates=len(rows), historical_or_rl_excluded=len(blocked),
                   within_pool_excluded=len(within), unresolved=coverage['unresolved'], missing_rl=sorted(missing),
                   coverage_complete=coverage['coverage_complete'],
                   clear_by_split=dict(Counter(r['split'] for r in clean)),
                   clear_by_source=dict(Counter(r['original_source'] for r in clean)),
                   seconds=time.time()-started)
    write_json(ROOT/'queue-summary.json', summary)
    volume.commit()
    print(json.dumps(summary), flush=True)
    return summary


def native_fixture(row, storage=STAGED):
    tree = sqlglot.parse_one(row['reference_sql'],read='mysql')
    unnamed = [node for node in tree.find_all(exp.Subquery) if not node.alias]
    for node in unnamed:
        node.set('alias',exp.TableAlias(this=exp.to_identifier('source_rows')))
    sql = tree.sql(dialect='mysql') if unnamed else row['reference_sql']
    return dict(row, reference_sql=sql, fixture_directory=str(storage/'fixtures'/row['fixture']),
                fixture_csv_encoding='json_cells_v1')


def same_source_answer(row, result):
    """Apply the existing typed SQLite-to-MySQL comparator to FINCH."""
    return matches_upstream(dict(row, source=NAMES[1]), result)


def judge_input(row):
    return dict(row, mysql_schema=row['prompt_schema'], fixture_inserts=[], fixture_directory=None,
                evidence=dict(fixture_preview=row['preview'], supplied_rows=row['fixture_rows'],
                              source_answer_excerpt=row['upstream_rows'][:12],
                              source_answer_size=len(row['upstream_rows']), excerpt_is_partial=True))


def ledger_correction(row):
    if row['original_source'] != 'book_sql':
        return None
    if 'master_txn_table' not in row['mysql_schema']:
        return row
    query = sqlglot.parse_one(row['reference_sql'],read='mysql')
    if {c.name.casefold() for c in query.find_all(exp.Column)} & MIXED_LEDGER_COLUMNS:
        return None
    result = dict(row, fixture=LEDGER_FIXTURE)
    for key in ('mysql_schema','prompt_schema'):
        ddl = sqlglot.parse_one(row[key],read='mysql')
        ddl.this.set('expressions',[node for node in ddl.this.expressions
                            if not isinstance(node,exp.ColumnDef) or node.name not in MIXED_LEDGER_COLUMNS])
        result[key]=ddl.sql(dialect='mysql')+';'
    result['columns'] -= len(MIXED_LEDGER_COLUMNS)
    result['preview'] = {table:dict(data,columns=[c for c in data['columns'] if c not in MIXED_LEDGER_COLUMNS],
                first_rows=[[cell for col,cell in zip(data['columns'],cells,strict=True)
                             if col not in MIXED_LEDGER_COLUMNS] for cells in data['first_rows']])
                        for table,data in row['preview'].items()}
    return result


@app.function(image=image, volumes={'/vol':volume},cpu=2,memory=2200,timeout=130,scaledown_window=5)
def restore_ledger():
    volume.reload()
    target=STAGED/'fixtures'/LEDGER_FIXTURE/'master_txn_table.csv'
    if not target.exists():
        archive=ROOT/'large-fixtures'/LEDGER_FIXTURE/'master_txn_table.csv.gz'
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_suffix('.partial')
        with gzip.open(archive,'rb') as compressed,tmp.open('wb') as restored:
            shutil.copyfileobj(compressed,restored)
        tmp.replace(target)
    volume.commit()


@app.function(image=image, volumes={'/vol': volume}, cpu=4, memory=8400,
              timeout=700, max_containers=16, scaledown_window=5,
              secrets=[modal.Secret.from_name('typesafe-jev')])
def screen(phase: str, shard: int, cutoff: float):
    """Reuse the shared JEV, fixture-strength and native MySQL check pipeline."""
    from RL.gretel_rl_final.validation import validate_records

    volume.reload()
    folder = ROOT/'screen-retry'/phase/f'{shard:02}'
    final = folder/'summary.json'
    if final.exists():
        return json.loads(final.read_text())
    queue_phase='pilot' if phase=='book-ledger' else phase
    queue=read_rows(ROOT/'queue'/queue_phase/f'{shard:02}.jsonl')
    if phase=='book-ledger':
        queue=[adjusted for row in queue if (adjusted:=ledger_correction(row)) is not None]
    rows=[native_fixture(row) for row in queue]
    if not rows:
        return dict(total=0, completed=0, accepted=0)
    result = validate_records(folder, rows, min(cutoff, time.time()+650),
        commit=lambda: None, judge_input=judge_input, reference_check=same_source_answer,
        persist_fixture_inserts=False, extra_judge_cache_roots=tuple(
            (BUSINESS/'screen').glob('*/gretel_final_validation/jev/cases')),
        mutations_for=mutations, fixture_root=ROOT)
    accepted = result['accepted']
    report = dict(result['report'], accepted_by_source=dict(Counter(r['original_source'] for r in accepted)),
                  accepted_by_split=dict(Counter(r['split'] for r in accepted)))
    save_jsonl(folder/'accepted.jsonl', accepted)
    write_json(final, report)
    volume.commit()
    print(json.dumps(dict(report, shard=shard, phase=phase)), flush=True)
    return report


def accepted_rows(phase):
    accepted = []
    for file in sorted((ROOT/'screen-retry'/phase).glob('*/accepted.jsonl')):
        accepted.extend(dict(row, screen_directory=str(file.parent), screen_split=row['verifier_split'])
                        for row in read_rows(file))
    return accepted


@app.function(image=image, volumes={'/vol': volume}, cpu=3, memory=4600, timeout=160, scaledown_window=5)
def panel():
    """Freeze a pilot training sample before looking at the model responses."""
    volume.reload()
    saved = ROOT/'panel-summary.json'
    if saved.is_file():
        previous = json.loads(saved.read_text())
        if previous['profile_prompts'] and list((ROOT/'generation').glob('*/batch-*.json')):
            return previous
    rows = accepted_rows('pilot')+accepted_rows('book-ledger')
    tokenizer, ceilings = load_student_configuration(TOKENIZER, CHECKPOINT_TRAINING_RELEASE/'manifest.json')
    rows.sort(key=lambda r: (r['original_source']!='book_sql', r['source_index']))
    pools = defaultdict(list)
    for row in rows:
        if row['split']=='train':
            pools[row['sql_template']].append(row)
    ordered = []
    for index in range(max(map(len,pools.values()),default=0)):
        ordered.extend(pool[index] for pool in pools.values() if index < len(pool))
    chosen = ordered[:64]
    fixtures = cached_references(chosen)
    for example_id, (path, data) in fixtures.items():
        write_json(ROOT/'pilot-frozen'/path, data)
    save_jsonl(ROOT/'pilot-frozen'/'train.jsonl',chosen)
    packed = []
    for i,row in enumerate(chosen):
        prompt = prompt_record(dict(row, mysql_schema=row['prompt_schema']), tokenizer, ceilings)
        packed.append(dict(example_id=row['example_id'],source='finch',split='train',occurrence=i,
                           prompt_variants=prompt['prompt_variants']))
    for shard in range(PROFILE_SHARDS):
        save_jsonl(ROOT/'profile-panels'/f'{shard:02}.jsonl',packed[shard::PROFILE_SHARDS])
    counts = dict(train_accepted=len(ordered), validation_accepted=sum(r['split']=='validation' for r in rows),
                  profile_prompts=len(chosen), profile_sources=dict(Counter(r['original_source'] for r in chosen)),
                  budget_ceilings={'zero':0, **ceilings})
    write_json(ROOT/'panel-summary.json',counts)
    volume.commit()
    print(json.dumps(counts),flush=True)
    return counts


def score_response(row, result, cap):
    """Compute parse, reasoning adherence and reward on the unmodified response."""
    try:
        parsed = parseable(row['response'])
    except (AttributeError, RecursionError) as error:
        if not parser_crash(error):
            raise
        parsed = False
        row['parseability_status'] = 'parser_unavailable'
    if (result['reward'] is None and result.get('extracted_sql')
            and result['failure_reason']=='mysql_unavailable_1525'):
        result.update(reward=0,execution_status='invalid',failure_reason='mysql_error_1525')
    present = row['thought_present']
    closed = row['thought_closed']
    row['budget_adherent'] = ((not present and not closed) if cap==0 else (
        present and closed and 0 < row['reasoning_tokens'] <= cap))
    row['under_token_ceiling'] = row['reasoning_tokens'] <= cap
    row.update(result,parseable=parsed)


@app.function(image=image, volumes={'/vol': volume}, cpu=4, memory=8500, timeout=550,
              max_containers=4, scaledown_window=5)
def score(shard: int, generation_cutoff: float=0):
    """Score saved greedy and temperature-1 outputs against typed references."""
    from RL.data_preparation.final_execution_launch import fixture_evidence
    from RL.verifier.service import Limits, Verifier

    volume.reload()
    destination = ROOT/'scored'/f'{shard:02}.json'
    if destination.exists():
        return len(json.loads(destination.read_text()))
    generated=ROOT/'generation'/f'{shard:02}'
    def groups_here():
        return [row for path in sorted(generated.glob('batch-*.json'))
                for row in json.loads(path.read_text())]
    groups = groups_here()
    if generation_cutoff:
        keys={r['example_id'] for r in read_rows(ROOT/'profile-panels'/f'{shard:02}.jsonl')}
    else:
        keys={r['example_id'] for r in groups}
    records = [r for r in read_rows(ROOT/'pilot-frozen'/'train.jsonl') if r['example_id'] in keys]
    if {r['example_id'] for r in records} != keys:
        raise ValueError('Saved rollouts do not match the frozen FINCH panel')
    ceilings = json.loads((ROOT/'panel-summary.json').read_text())['budget_ceilings']
    if not records:
        return 0
    verifier = Verifier(records, ROOT/'pilot-frozen'/'reference-cache',
                       Limits(workers=8,max_rows=20000),
                       fixture_evidence_fn=partial(fixture_evidence,approved_root=ROOT))
    try:
        while generation_cutoff and time.time()<generation_cutoff and not (generated/'completion.json').exists():
            time.sleep(4)
            volume.reload()
        if generation_cutoff:
            groups=groups_here()
        caps=[(g['example_id'],ceilings[g['budget']],r) for g in groups for r in (g['greedy'],*g['samples'])]
        for offset in range(0,len(caps),120):
            batch=caps[offset:offset+120]
            requests=[dict(example_id=key,response=row['response'],rollout_id=str(i))
                      for i,(key, _,row) in enumerate(batch)]
            results=guarded_batch(verifier,requests,'train')
            for request,(_,cap,row),result in zip(requests,batch,results,strict=True):
                if result['example_id']!=request['example_id'] or result['rollout_id']!=request['rollout_id']:
                    raise ValueError('Verifier changed response identity')
                score_response(row,result,cap)
    finally:
        verifier.close()
    write_json(destination,groups)
    volume.commit()
    return len(groups)


@app.function(image=image, volumes={'/vol': volume},cpu=2,memory=4500,timeout=130,scaledown_window=5)
def report():
    """Publish per-budget metrics and decide expansion on complete eight-rollout groups."""
    volume.reload()
    bins=defaultdict(list)
    for file in sorted((ROOT/'scored').glob('*.json')):
        for row in json.loads(file.read_text()):
            bins[row['budget']].append(row)
    panel_summary=json.loads((ROOT/'panel-summary.json').read_text())
    budget_results={}
    for budget in BUDGETS:
        groups=bins[budget]
        result=metrics(groups)
        for name,values in (('sampled',[r for g in groups for r in g['samples']]),
                            ('greedy',[g['greedy'] for g in groups])):
            for field in ('budget_adherent','under_token_ceiling'):
                result[name][field+'_rate']=sum(r[field] for r in values)/len(values) if values else None
        budget_results[budget]=result
    fully_scored=sum(value['scored_groups'] for value in budget_results.values())
    mixed=sum(value['mixed_groups'] for value in budget_results.values())
    planned=4*panel_summary['profile_prompts']
    processed=sum(len(group) for group in bins.values())
    signal=bool(fully_scored and mixed/fully_scored>=.30 and
                all(value['mixed_groups'] for value in budget_results.values()))
    result=dict(planned_groups=planned, processed_groups=processed, fully_scored_groups=fully_scored,
                mixed_groups=mixed, mixed_fraction=mixed/fully_scored if fully_scored else None,
                expand=bool(planned and processed==planned and signal),
                profile=budget_results, panel=panel_summary, temperature=1, rollouts_per_prompt=8)
    write_json(ROOT/'goldilocks-metrics.json',result)
    volume.commit()
    print(json.dumps({key:value for key,value in result.items() if key!='profile'}),flush=True)
    return result


@app.function(image=image, volumes={'/vol':volume},cpu=3,memory=6500,timeout=240,scaledown_window=5)
def freeze_if_ready():
    from .freeze import freeze

    volume.reload()
    result=freeze(ROOT,BUSINESS,accepted_rows('pilot')+accepted_rows('book-ledger')+accepted_rows('reserve'))
    write_json(ROOT/'release-decision.json',result)
    volume.commit()
    print(json.dumps(result),flush=True)
    return result


def wait_calls(calls, cutoff):
    output=[]
    for i, call in enumerate(calls):
        try:
            output.append(call.get(timeout=max(1,cutoff-time.time())))
        except Exception as error:
            print(f'Worker {i} stopped with {type(error).__name__}',flush=True)
    return output


@app.local_entrypoint()
def audit(deadline: float):
    prepare.remote(deadline)


@app.local_entrypoint()
def pilot(deadline: float, audit_first: bool=True):
    if audit_first and not prepare.remote(deadline-540)['coverage_complete']:
        return
    wait_calls([screen.spawn('pilot',i,deadline-405) for i in range(PILOT_SHARDS)],deadline-390)
    initial=panel.remote()
    if not initial['profile_prompts']:
        return
    generation=[generate.spawn(i,deadline-170,str(ROOT)) for i in range(PROFILE_SHARDS)]
    with ThreadPoolExecutor(max_workers=PROFILE_SHARDS) as pool:
        def finish(pair):
            shard,call=pair
            wait_calls([call],deadline-165)
            return wait_calls([score.spawn(shard)],deadline-65)
        list(pool.map(finish,enumerate(generation)))
    measured=report.spawn().get(timeout=max(1,deadline-30-time.time()))
    if measured['expand'] and time.time()+120<deadline:
        wait_calls([screen.spawn('reserve',i,deadline-110) for i in range(EXPANSION_SHARDS)],deadline-100)
        freeze_if_ready.spawn().get(timeout=max(1,deadline-time.time()))


@app.local_entrypoint()
def recover_ledger(deadline: float):
    restore_ledger.spawn().get(timeout=max(1,deadline-255-time.time()))
    wait_calls([screen.spawn('book-ledger',i,deadline-191) for i in range(PILOT_SHARDS)],deadline-185)
    summary=panel.spawn().get(timeout=max(1,deadline-180-time.time()))
    if not summary['profile_prompts']:
        return
    gpu_jobs=[generate.spawn(i,deadline-55,str(ROOT)) for i in range(PROFILE_SHARDS)]
    cpu_jobs=[score.spawn(i,deadline-51) for i in range(PROFILE_SHARDS)]
    wait_calls(gpu_jobs,deadline-48)
    wait_calls(cpu_jobs,deadline-18)
    measured=report.spawn().get(timeout=max(1,deadline-time.time()))
    if measured['expand'] and time.time()+110<deadline:
        wait_calls([screen.spawn('reserve',i,deadline-70) for i in range(EXPANSION_SHARDS)],deadline-60)
        freeze_if_ready.spawn().get(timeout=max(1,deadline-time.time()))
