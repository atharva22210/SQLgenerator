"""Create an audited, split-stable validation queue before using JEV or GPUs."""

from collections import Counter
from pathlib import Path
import json
import shutil

import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp

from RL.data_preparation.final_export import connected_database_split, save_jsonl
from RL.external_source_profile.business_pilot.sources import NAMES
from RL.external_source_profile.business_pilot.selection import order
from RL.external_source_profile.prepare import BUNDLE, overlap_report, read_rows
from RL.gretel_rl_final.selection import CandidateOverlap, operation_flags

from .settings import BUDGETS,ROOT
ORIGINAL_EXPERIMENT = Path('/vol/rl_experiments/external-source-profile-20261229-v1')
GRETEL_TEST = BUNDLE/'sources/gretel/test.parquet'
CHECKPOINT_TRAINING_RELEASE = BUNDLE/'qwen_teacher/qwen-coder7b-full-c200-plus-zero-v2/tokenized'


def label(row):
    """Keep projections and moderate designs in the mix without changing SQL."""
    flags = row.get('operation_flags') or operation_flags(row['reference_sql'])
    moderate = flags['join'] or flags['group_by'] or flags['having'] or flags['order_by']
    projection = not (flags['aggregate'] or flags['filter'] or moderate)
    return dict(row, operation_flags=flags, curriculum='projection' if projection else
                'moderate' if moderate else 'basic')


def identity_for_shop(row):
    from RL.data_preparation.validation import schema_definitions
    from pretraining_experiments.qwen_sql_teacher.core import fingerprint
    _,_,schema = schema_definitions(row['mysql_schema'])
    return dict(row, database_id='shop_sql_published',
                schema_fingerprint=fingerprint(sorted((name,sorted(cols.items()))
                                                       for name,cols in schema.items())))


def arrange(rows):
    """Interleave basic, moderate and projection cases in the screening queue."""
    pools = {group:sorted([r for r in rows if r['curriculum']==group],key=order)
             for group in ('projection','moderate','basic')}
    for index in range(max(map(len,pools.values()),default=0)):
        for group,position in [('basic',2*index),('moderate',index),
                               ('basic',2*index+1),('projection',index)]:
            if position < len(pools[group]):
                yield pools[group][position]


def dedup(rows):
    """Block exact tasks and the same lexical/template rule across both splits."""
    index = CandidateOverlap({r['source_id']:r.get('question_original',r['question']) for r in rows})
    kept = []
    reasons = {}
    tasks = set()
    for row in rows:
        sid = row['source_id']
        task = (row.get('schema_fingerprint'),row['reference_sql'].casefold())
        if sid in index.hits or task in tasks:
            reasons[sid] = index.hits.get(sid, {'reason':'same_schema_and_sql'})
            continue
        kept.append(row)
        tasks.add(task)
        index.observe(row.get('question_original',row['question']),sid)
    return kept,reasons


def queue(inputs, deadline):
    """Audit historical train/held-out pools, then reserve validation before scoring."""
    original = [label(r) for name in NAMES for r in read_rows(inputs/(name+'.jsonl'))]
    originals = [identity_for_shop(r) if r['source']==NAMES[1] else
                 dict(r,database_id=r.get('database_id') or r['schema_fingerprint']) for r in original]
    required = [GRETEL_TEST, inputs/'official/shop-validation.jsonl',inputs/'official/shop-test.jsonl']
    coverage_path = ROOT/'contamination-audit.json'
    prior = json.loads(coverage_path.read_text()) if coverage_path.exists() else {}
    pending = prior.get('unresolved',[])
    metadata_file = str(BUNDLE/'analysis/chat/train-lengths.parquet')
    repair = (prior.get('raw_candidates')==len(originals) and len(pending)==1
              and pending[0]['path']==metadata_file
              and pending[0]['reason']=="'int' object is not iterable")
    if repair:
        shutil.copyfile(coverage_path,ROOT/'contamination-audit-before-retry.json')
        supplemental = overlap_report(originals,deadline,include_holdouts=True,
                                      extra_required=required,only_paths={Path(metadata_file)})
        if len(supplemental['covered'])!=1 and not supplemental['unresolved']:
            raise ValueError('The previously unreadable analysis file was not rechecked')
        coverage = dict(prior, covered=prior['covered']+supplemental['covered'],
                        unresolved=supplemental['unresolved'],
                        hits=prior['hits']|supplemental['hits'],
                        exact_ids=prior['exact_ids']|supplemental['exact_ids'],
                        excluded_source_ids=sorted(set(prior['excluded_source_ids'])
                                                   |set(supplemental['excluded_source_ids'])),
                        recovered_analysis_files=supplemental['covered'])
    else:
        coverage = overlap_report(originals,deadline,include_holdouts=True,extra_required=required)
    # Explicitly require all four SQL budgets in the actual archived SFT-1 release.
    manifest = json.loads((CHECKPOINT_TRAINING_RELEASE/'manifest.json').read_text())
    files = {r['path'] for r in coverage['covered']}
    budget_coverage = {}
    for budget in BUDGETS:
        members = [str(CHECKPOINT_TRAINING_RELEASE/f) for name,bucket in manifest['buckets'].items()
                   if name.startswith('sql/') and name.endswith('/'+budget) for f in bucket['files']]
        budget_coverage[budget] = dict(files=len(members), scanned=sum(p in files for p in members))
        if not members or any(path not in files for path in members):
            coverage['unresolved'].append(dict(reason='incomplete_original_sft_budget', budget=budget,
                path=str(CHECKPOINT_TRAINING_RELEASE), required=True))
    coverage['original_sft1_budget_files'] = budget_coverage
    blocked = set(coverage['excluded_source_ids'])
    clean, duplicates = dedup(sorted([r for r in originals if r['source_id'] not in blocked],key=order))
    coverage.update(within_candidate_duplicates=duplicates, raw_candidates=len(originals),
                    eligible_unique=len(clean),quarantined_source_ids=sorted(
                        r['source_id'] for r in clean) if coverage['unresolved'] else [],
                    coverage_complete=not bool(coverage['unresolved']))
    if coverage['unresolved']:
        return [],coverage

    gre = [r for r in clean if r['source']==NAMES[0]]
    shop = [r for r in clean if r['source']==NAMES[1]]
    gt,gv = connected_database_split(gre,validation_target=650,seed=702)
    # Shop shares one physical database. Global question/template dedup above
    # makes disjoint question assignment possible without splitting the fixture.
    import random
    random.Random(703).shuffle(shop)
    shop_val,shop_train = shop[:175],shop[175:]
    chosen = []
    for rows,split,cap in [(gt,'train',4800),(gv,'validation',650),
                           (shop_train,'train',1000),(shop_val,'validation',175)]:
        for idx,row in enumerate(arrange(rows)):
            if idx>=cap:
                break
            chosen.append(dict(row,verifier_split=split))
    return chosen,coverage
