"""Freeze an outcome-independent split with all prompt variants and native caches."""

from array import array
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import sys

import sqlglot
from sqlglot import exp

from RL.baseline_goldilocks.common import TOKENIZER, write_json
from RL.data_preparation.final_export import (
    connected_database_split, load_student_configuration, prompt_record, save_jsonl,
)
from RL.external_source_profile.business_pilot.selection import order
from RL.external_source_profile.business_pilot.sources import NAMES
from RL.external_source_profile.prepare import read_rows
from RL.gretel_rl_final.selection import normalize
from RL.verifier.service import sha

from .prepare import BUDGETS, CHECKPOINT_TRAINING_RELEASE, ROOT, arrange

PROFILE_SHARDS = 12
TRAIN_TARGET = {NAMES[0]:1200,NAMES[1]:800}
VALIDATION_TARGET = {NAMES[0]:160,NAMES[1]:90}


def templates(row):
    """Return both a literal-masked question and a canonical SQL skeleton.

    The quote-free value masking catches variations such as France/Canada
    even when the natural-language question spells its values without quotes.
    """
    tree = sqlglot.parse_one(row['reference_sql'],read='mysql')
    question = row.get('question_original',row['question']).casefold()
    values = sorted({str(literal.this).casefold() for literal in tree.find_all(exp.Literal)
                     if literal.this is not None and str(literal.this)},key=len,reverse=True)
    for value in values:
        question = re.sub(r'(?<!\w)'+re.escape(value)+r'(?!\w)',' value ',question)
    for alias in list(tree.find_all(exp.Alias)):
        alias.replace(alias.this.copy())
    actual_table = {t.alias_or_name.casefold():t.name.casefold() for t in tree.find_all(exp.Table)}
    for column in tree.find_all(exp.Column):
        if column.table and column.table.casefold() in actual_table:
            column.set('table',exp.to_identifier(actual_table[column.table.casefold()]))
    for table in tree.find_all(exp.Table):
        table.set('alias',None)
    for node in list(tree.find_all(exp.Literal,exp.Null,exp.Boolean)):
        node.replace(exp.Placeholder())
    skeleton = tree.sql(dialect='mysql',comments=False).casefold()
    return normalize(question),skeleton


def assignments(candidates):
    """Fix Shop validation ownership from the queue, before reading any judgments.

    Treat question and SQL templates as connected components. The original
    Gretel database/schema split is carried forward unchanged.
    """
    shop = []
    mapping = {}
    for row in candidates:
        if row['source']!=NAMES[1]:
            mapping[row['example_id']] = row['verifier_split']
            continue
        question,query = templates(row)
        shop.append(dict(row,schema_fingerprint=question,database_id=query))
    train,val = connected_database_split(shop,validation_target=190,seed=704)
    mapping.update((r['example_id'],split) for split,rows in [('train',train),('validation',val)] for r in rows)
    assert not ({templates(row)[0] for row in train}&{templates(row)[0] for row in val})
    assert not ({templates(row)[1] for row in train}&{templates(row)[1] for row in val})
    return mapping


def unique_balanced(rows, target):
    """Favor a mix of shapes and cap repeated literal-only SQL templates."""
    kept = []
    counts = Counter()
    for row in arrange(rows):
        _,query = templates(row)
        key = (row['schema_fingerprint'],query)
        if counts[key]>=8:
            continue
        kept.append(row)
        counts[key]+=1
        if len(kept)>=target:
            break
    return kept


def choose(accepted, mapping):
    """Apply source quotas while preserving the independently assigned validation set."""
    bins = defaultdict(list)
    for row in accepted:
        split = mapping[row['example_id']]
        bins[row['source'],split].append(dict(row,screen_split=row['verifier_split'],
                                            verifier_split=split,split=split))
    train = [row for name in NAMES for row in unique_balanced(bins[name,'train'],TRAIN_TARGET[name])]
    all_val = {name:unique_balanced(bins[name,'validation'],250) for name in NAMES}
    validation = [row for name in NAMES for row in all_val[name][:VALIDATION_TARGET[name]]]
    if len(validation)<250:
        used = {row['example_id'] for row in validation}
        validation.extend([row for name in NAMES for row in all_val[name] if row['example_id'] not in used]
                          [:250-len(validation)])
    return train, validation


def verify_split(train,validation):
    """Fail closed if a source identity or its required grouping crosses splits."""
    left = {row['example_id'] for row in train}
    right = {row['example_id'] for row in validation}
    if len(left)!=len(train) or len(right)!=len(validation) or left&right:
        raise ValueError('Duplicate or crossed example identities')
    for source in NAMES:
        tr=[r for r in train if r['source']==source]
        va=[r for r in validation if r['source']==source]
        if source==NAMES[0]:
            keys = (lambda r:r['schema_fingerprint'],lambda r:r['database_id'].casefold())
        else:
            keys = (lambda r:templates(r)[0],lambda r:templates(r)[1])
        if any({fn(r) for r in tr}&{fn(r) for r in va} for fn in keys):
            raise ValueError('Database or template crossed the final split')


def source_schedule(train):
    """Represent an exact 3:2 nominal cycle with explicit replacement shortfalls."""
    rng = random.Random(60540)
    nominal = {}
    pools = {}
    if any(not [r for r in train if r['source']==name] for name in NAMES):
        raise ValueError('Both sources need verified training rows for a 60:40 schedule')
    for name in NAMES:
        ids = sorted(r['example_id'] for r in train if r['source']==name)
        draws = TRAIN_TARGET[name]
        rng.shuffle(ids)
        sequence = ids[:draws]
        remaining = max(0,draws-len(sequence))
        sequence.extend(rng.choice(ids) for _ in range(remaining))
        rng.shuffle(sequence)
        nominal[name] = sequence
        pools[name] = dict(unique_examples=len(ids), nominal_draws=draws,
                           repeat_draws=remaining, repeat_fraction=remaining/draws,
                           mean_presentations_per_unique=draws/len(ids))
    output=[]
    for idx in range(400):
        block=nominal[NAMES[0]][idx*3:idx*3+3]+nominal[NAMES[1]][idx*2:idx*2+2]
        rng.shuffle(block)
        output.extend(block)
    return dict(weights={NAMES[0]:0.6,NAMES[1]:0.4},unit='prompt groups', seed=60540,
                policy='Randomized blocks of three Gretel and two Shop draws. Shuffle unique rows '
                      'within each source first and draw extra rows with replacement only for the shortfall.',
                sources=pools,nominal_cycle_prompt_ids=output)


def cached_references(rows):
    """Read only each selected row's exact native typed reference cache."""
    from pretraining_experiments.qwen_sql_teacher.execution import MYSQL_MODE

    def load(row):
        strength=row['final_validation']['strength']['identity']
        limits=strength['limits']
        identity=dict(example_id=row['example_id'],split=row['screen_split'],
                      fixture=strength['fixture'], reference_sql=row['reference_sql'],
                      mysql_version=strength['mysql_version'],sql_mode=MYSQL_MODE,
                      **{k:limits[k] for k in ('query_ms','max_rows','max_bytes')},
                      comparator='typed_exact_numeric_order_groups_v2',policy='read_only_v1')
        original_key=sha(json.dumps(identity,sort_keys=True))
        path=Path(row['screen_directory'])/'references'/identity['split']/(original_key+'.json')
        value=json.loads(path.read_text())
        if value['identity']!=identity or value['result_sha256']!=sha(json.dumps(value['result'],sort_keys=True)):
            raise ValueError(f'Typed cache integrity failure for {row["example_id"]}')
        # A Shop question/template group can move split before model exposure.
        # Re-key only its namespace. Native reference evidence remains exact.
        identity['split']=row['split']
        key=sha(json.dumps(identity,sort_keys=True))
        relative=Path('reference-cache')/row['split']/(key+'.json')
        return row['example_id'],(relative,dict(value,identity=identity))
    with ThreadPoolExecutor(max_workers=16) as pool:
        return dict(pool.map(load,rows))


def pack_prompts(output, split, rows):
    """Write one packed binary and offset index per exact SFT thinking budget."""
    for budget in BUDGETS:
        binary=array('I')
        index=[]
        for row in rows:
            tokens=row['prompt_variants'][budget]['prompt_ids']
            index.append(dict(example_id=row['example_id'],offset=len(binary),length=len(tokens)))
            binary.extend(tokens)
        if sys.byteorder!='little':
            binary.byteswap()
        with (output/f'{split}.{budget}.prompt_ids.bin').open('wb') as stream:
            binary.tofile(stream)
        save_jsonl(output/f'{split}.{budget}.prompt_index.jsonl',index)


def freeze(inputs):
    """Freeze validated rows and expose only self-contained immutable fixtures."""
    root=ROOT/'frozen'
    if (root/'completion.json').exists():
        return json.loads((root/'completion.json').read_text())
    audit=json.loads((ROOT/'contamination-audit.json').read_text())
    if not audit['coverage_complete'] or audit['unresolved']:
        raise ValueError('Unresolved provenance: candidates remain quarantined')
    queue=[r for path in sorted((ROOT/'queue').glob('*.jsonl')) for r in read_rows(path)]
    planned=assignments(queue)
    write_json(ROOT/'planned-splits.json',planned)
    accepted=[dict(r,screen_directory=str(path.parent))
              for path in sorted((ROOT/'screen').glob('*/accepted.jsonl')) for r in read_rows(path)]
    train,val=choose(accepted,planned)
    verify_split(train,val)
    print(f'Final template and schema split selected {len(train)} training and {len(val)} validation rows.',
          flush=True)
    schedule=source_schedule(train)
    caches=cached_references(train+val)
    print(f'Verified {len(caches)} exact typed reference caches.',flush=True)
    tokenizer,ceilings=load_student_configuration(TOKENIZER,CHECKPOINT_TRAINING_RELEASE/'manifest.json')
    fixture_assets={}
    capabilities={}
    output={}
    root.mkdir(parents=True,exist_ok=True)
    for split,rows in [('train',train),('validation',val)]:
        output[split]=[]
        for row in rows:
            expected=caches[row['example_id']]
            write_json(root/expected[0],expected[1])
            fixture=row['fixture']
            if fixture not in fixture_assets:
                origin=inputs/'fixtures'/(fixture+'.jsonl.gz')
                relative=Path('fixtures')/origin.name
                (root/relative).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(origin,root/relative)
                fixture_assets[fixture]=dict(path=str(relative), sha256=hashlib.sha256(origin.read_bytes()).hexdigest(),
                                            mysql_schema=row['mysql_schema'])
            row={k:v for k,v in row.items() if k not in ('preview','upstream_rows','fixture_inserts','screen_directory')}
            native=row['mysql_schema']
            packed=prompt_record(dict(row,mysql_schema=row['prompt_schema']),tokenizer,ceilings)
            packed.update(mysql_schema=native,fixture_path=fixture_assets[fixture]['path'],
                          reference_cache=str(expected[0]))
            capabilities[packed['example_id']]=dict(split=split,source=row['source'],available=True,
                fixture=fixture_assets[fixture]['path'],cache=str(expected[0]),typed_cache_sha256=expected[1]['result_sha256'],
                mysql_version=expected[1]['identity']['mysql_version'])
            output[split].append(packed)
        save_jsonl(root/(split+'.jsonl'),output[split])
        pack_prompts(root,split,output[split])
    write_json(root/'fixtures.json',fixture_assets)
    write_json(root/'verifier-capabilities.json',capabilities)
    write_json(root/'source-sampling.json',schedule)
    write_json(root/'difficulty-bins.json',{s:{kind:[r['example_id'] for r in rows if r['curriculum']==kind]
                     for kind in ('projection','basic','moderate')} for s,rows in output.items()})
    shutil.copyfile(ROOT/'contamination-audit.json',root/'contamination-audit.json')
    shutil.copytree(ROOT/'official',root/'official',dirs_exist_ok=True)
    rng=random.Random(1286040)
    chosen=[]
    for name,desired in [(NAMES[0],77),(NAMES[1],51)]:
        pool=[r for r in output['train'] if r['source']==name]
        first=rng.sample(pool,min(desired,len(pool)))
        first.extend(rng.choice(pool) for _ in range(desired-len(first)))
        chosen.extend(first)
    rng.shuffle(chosen)
    # Reused example IDs remain separate sampled occurrences. Validation is
    # never sampled with replacement, and neither panel depends on model rewards.
    panel=[dict(example_id=r['example_id'],source=r['source'],split=s,occurrence=i,
                prompt_variants=r['prompt_variants'])
           for i,(s,r) in enumerate([('train',r) for r in chosen]+[('validation',r) for r in output['validation']])]
    for shard in range(PROFILE_SHARDS):
        save_jsonl(ROOT/'profile-panels'/f'{shard:02}.jsonl',panel[shard::PROFILE_SHARDS])
    summary=dict(train=len(train),validation=len(val),sources=schedule['sources'],
                 validation_sources=dict(Counter(r['source'] for r in val)),screen_accepted=len(accepted),
                 screen_accepted_by_source=dict(Counter(r['source'] for r in accepted)),
                 reference_caches=len(caches),fixtures=len(fixture_assets),thinking_budget_ceilings=ceilings,
                 official_splits_mounted=True,train_profile_occurrences=len(chosen),
                 validation_profile_occurrences=len(val),training_started=False,
                 targets=dict(gretel=1200,shop_up_to=800,validation=250),
                 split_policy=dict(gretel='database and schema disjoint',shop='question and SQL template components disjoint'))
    write_json(root/'completion.json',summary)
    return summary


def frozen_rows(ids):
    """Register profile fixtures from the frozen release in the existing MySQL verifier."""
    root=ROOT/'frozen'
    for split in ('train','validation'):
        for row in read_rows(root/(split+'.jsonl')):
            if row['example_id'] not in ids:
                continue
            with gzip.open(root/row['fixture_path'],'rt') as stream:
                inserts=[json.loads(line) for line in stream]
            yield dict(row,fixture_inserts=inserts)
