"""Preserve the approved business release and freeze any qualifying FINCH extension."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil

from RL.baseline_goldilocks.common import TOKENIZER, write_json
from RL.data_preparation.final_export import load_student_configuration, prompt_record, save_jsonl
from RL.external_source_profile.business_pilot.sources import NAMES
from RL.external_source_profile.final_business.export import cached_references, pack_prompts, verify_split
from RL.external_source_profile.final_business.prepare import CHECKPOINT_TRAINING_RELEASE
from RL.external_source_profile.prepare import read_rows

DRAWS = {NAMES[0]:1200, NAMES[1]:400, 'finch':400}


def schedule(rows):
    """Shuffle 400 blocks of three Gretel draws and one draw from each other source."""
    rng = random.Random(602020)
    draws = {}
    summary = {}
    for source, quota in DRAWS.items():
        ids = sorted(r['example_id'] for r in rows if r['source']==source)
        if not ids:
            raise ValueError('Missing an approved source')
        rng.shuffle(ids)
        selection = ids[:quota]
        repeats = quota - len(selection)
        selection.extend(rng.choice(ids) for _ in range(repeats))
        rng.shuffle(selection)
        draws[source] = selection
        summary[source] = dict(unique_examples=len(ids), draws=quota, repeat_draws=repeats,
                               repeat_rate=repeats/quota, mean_draws_per_example=quota/len(ids))
    cycle = []
    for index in range(400):
        block = draws[NAMES[0]][3*index:3*index+3] + [draws[NAMES[1]][index], draws['finch'][index]]
        rng.shuffle(block)
        cycle.extend(block)
    return dict(weights={k:v/2000 for k,v in DRAWS.items()}, unit='prompt groups', seed=602020,
                sources=summary, nominal_cycle_prompt_ids=cycle)


def freeze(root, business, admitted):
    """Publish a new manifest after split, reference, and mixture checks pass."""
    result = json.loads((root/'goldilocks-metrics.json').read_text())
    audit = json.loads((root/'overlap-audit.json').read_text())
    if not result['expand'] or not audit['coverage_complete']:
        raise ValueError('FINCH has not passed the original profile and provenance gates')
    unique = {r['example_id']:r for r in admitted}
    tr = sorted((r for r in unique.values() if r['split']=='train'),
                key=lambda r: (r['original_source']!='book_sql', r['source_index']))[:500]
    va = sorted((r for r in unique.values() if r['split']=='validation'),key=lambda r:r['source_index'])
    if len(tr)<400 or not va:
        return dict(frozen=False, train_verified=len(tr), validation_verified=len(va))
    if {r['original_database_id'] for r in tr} & {r['original_database_id'] for r in va}:
        raise ValueError('FINCH original database crosses the split')
    base = business/'frozen'
    target = root/'frozen'
    target.mkdir(exist_ok=True)
    if (target/'completion.json').is_file():
        return json.loads((target/'completion.json').read_text())
    tokenizer, budgets = load_student_configuration(TOKENIZER, CHECKPOINT_TRAINING_RELEASE/'manifest.json')
    references = cached_references(tr+va)
    fixtures = json.loads((base/'fixtures.json').read_text())
    capabilities = json.loads((base/'verifier-capabilities.json').read_text())
    combined = {}
    for split, group in (('train',tr),('validation',va)):
        combined[split] = read_rows(base/(split+'.jsonl'))
        for source_row in group:
            example_id = source_row['example_id']
            key = source_row['fixture']
            rel, reference = references[example_id]
            write_json(target/rel,reference)
            if key not in fixtures:
                filepath = Path('fixtures')/key
                shutil.copytree(Path(source_row['fixture_directory']),target/filepath,dirs_exist_ok=True)
                fixtures[key] = dict(path=str(filepath), encoding='json_cells_v1',mysql_schema=source_row['mysql_schema'])
            row = {k:v for k,v in source_row.items() if k not in ('preview','upstream_rows','screen_directory')}
            output = prompt_record(dict(row,mysql_schema=row['prompt_schema']),tokenizer,budgets)
            output.update(mysql_schema=row['mysql_schema'], fixture_directory=str(target/fixtures[key]['path']),
                          fixture_directory_path=fixtures[key]['path'], reference_cache=str(rel))
            capabilities[example_id] = dict(split=split,source='finch',available=True,
                fixture=fixtures[key]['path'],cache=str(rel),typed_cache_sha256=reference['result_sha256'],
                mysql_version=reference['identity']['mysql_version'])
            combined[split].append(output)
        save_jsonl(target/(split+'.jsonl'),combined[split])
        pack_prompts(target,split,combined[split])
    verify_split(combined['train'],combined['validation'])
    for folder in ('fixtures','reference-cache','official'):
        files = [p for p in (base/folder).rglob('*') if p.is_file()]
        def copy(path):
            output = target/path.relative_to(base)
            output.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,output)
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(copy,files))
    shutil.copyfile(root/'staged'/'official-heldout.jsonl', target/'official'/'finch-upstream-heldout.jsonl')
    shutil.copyfile(root/'overlap-audit.json',target/'overlap-audit.json')
    shutil.copyfile(root/'goldilocks-metrics.json',target/'finch-goldilocks-metrics.json')
    shutil.copyfile(base/'goldilocks-metrics.json',target/'gretel-shop-goldilocks-metrics.json')
    shutil.copyfile(root/'staged'/'ingestion.json',target/'finch-provenance.json')
    write_json(target/'source-sampling.json',schedule(combined['train']))
    write_json(target/'fixtures.json',fixtures)
    write_json(target/'verifier-capabilities.json',capabilities)
    write_json(target/'difficulty-bins.json',{split:{key:[r['example_id'] for r in rows if r['curriculum']==key]
                                for key in ('projection','basic','moderate')} for split,rows in combined.items()})
    summary=dict(frozen=True,train=dict(Counter(r['source'] for r in combined['train'])),
                 validation=dict(Counter(r['source'] for r in combined['validation'])),
                 predecessor=str(base),training_started=False)
    write_json(target/'completion.json',summary)
    return summary
