"""Publish the verified business examples for caller-selected sampling."""

from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import modal

from RL.baseline_goldilocks.common import digest, volume, write_json
from RL.external_source_profile.final_business.export import verify_split
from RL.external_source_profile.final_business.settings import BUDGETS, ROOT as PROVENANCE
from RL.external_source_profile.prepare import read_rows
from RL.verifier.service import sha
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image

DESTINATION = Path('/vol/rl_data/business-sample-pool-20261229-v1')
SPLITS = ('train', 'validation')
CEILINGS = dict(zip(BUDGETS, (0, 55, 79, 512), strict=True))

app = modal.App('sqlgen-business-sample-pool')
image = mysql_image.add_local_python_source('RL', 'SFT').add_local_file(
    Path(__file__).with_name('takeaways.md'), '/mnt/business-pool-takeaways.md')


def verify_prompts(source, split, rows, budget):
    """Check each uint32 token slice against its source row and archived budget.

    Index offsets are counted in tokens. All variants use the same example ID
    and split, so a sampler can choose a variant after choosing an example.
    """
    token_file = f'{split}.{budget}.prompt_ids.bin'
    index_file = f'{split}.{budget}.prompt_index.jsonl'
    index = read_rows(source/index_file)
    packed = array('I')
    packed.frombytes((source/token_file).read_bytes())
    if packed.itemsize != 4:
        raise ValueError('Expected uint32 prompt tokens')
    if sys.byteorder != 'little':
        packed.byteswap()
    if len(index) != len(rows):
        raise ValueError(f'Prompt index count mismatch for {split}/{budget}')
    end = 0
    for entry, row in zip(index, rows, strict=True):
        variant = row['prompt_variants'][budget]
        width = entry['length']
        if (entry['example_id'] != row['example_id'] or entry['offset'] != end
                or width != len(variant['prompt_ids'])
                or variant['reasoning_token_ceiling'] != CEILINGS[budget]
                or list(packed[end:end+width]) != variant['prompt_ids']):
            raise ValueError(f'Prompt encoding mismatch for {row["example_id"]}/{budget}')
        end += width
    if end != len(packed):
        raise ValueError(f'Unindexed token data for {split}/{budget}')
    return dict(binary=token_file, index=index_file, entries=len(rows), tokens=end)


def verify_row_assets(source, rows_by_split, capabilities, fixtures):
    """Return the exact validated assets referenced by the training registry."""
    all_rows = [row for split in SPLITS for row in rows_by_split[split]]
    if {row['example_id'] for row in all_rows} != set(capabilities):
        raise ValueError('Verifier capability manifest does not match the sample pool')
    if {row['fixture'] for row in all_rows} != set(fixtures):
        raise ValueError('Fixture manifest does not match the sample pool')
    caches = {}
    for split in SPLITS:
        for row in rows_by_split[split]:
            key = row['example_id']
            cap = capabilities[key]
            fixture = fixtures[row['fixture']]
            if (cap['split'] != split or row['verifier_split'] != split or cap['source'] != row['source']
                    or not cap['available'] or cap['cache'] != row['reference_cache']
                    or cap['fixture'] != row['fixture_path'] or fixture['path'] != row['fixture_path']
                    or fixture['mysql_schema'] != row['mysql_schema']):
                raise ValueError(f'Inconsistent verifier capability for {key}')
            path = Path(cap['cache'])
            if path in caches or path.parent != Path('reference-cache')/split:
                raise ValueError(f'Unexpected typed cache path for {key}')
            caches[path] = row, cap

    def check_cache(entry):
        path, (row, cap) = entry
        cached = json.loads((source/path).read_text())
        identity = cached['identity']
        if (identity['example_id'] != row['example_id'] or identity['split'] != cap['split']
                or identity['reference_sql'] != row['reference_sql']
                or identity['mysql_version'] != cap['mysql_version']
                or cached['result_sha256'] != cap['typed_cache_sha256']
                or cached['result_sha256'] != sha(json.dumps(cached['result'], sort_keys=True))
                or path.stem != sha(json.dumps(identity, sort_keys=True))):
            raise ValueError(f'Typed reference cache mismatch for {row["example_id"]}')

    with ThreadPoolExecutor(max_workers=16) as workers:
        list(workers.map(check_cache, caches.items()))

    assets = {}
    for fixture in fixtures.values():
        path = Path(fixture['path'])
        if path.parent != Path('fixtures') or path in assets:
            raise ValueError(f'Unexpected populated fixture path {path}')
        assets[path] = fixture['sha256']
    return set(caches), assets


def publish(source, target, takeaways):
    """Copy the audited source registry and publish the manifest last.

    The manifest is the completion marker. A failed copy can be safely retried
    before the marker is written. The earlier measurement artifacts retain their
    original experimental settings in their own release.
    """
    if (target/'dataset-manifest.json').is_file():
        return json.loads((target/'dataset-manifest.json').read_text())
    audit = json.loads((source/'contamination-audit.json').read_text())
    if not audit['coverage_complete'] or audit['unresolved']:
        raise ValueError('The source release has unresolved provenance')
    rows = {split: read_rows(source/f'{split}.jsonl') for split in SPLITS}
    verify_split(rows['train'], rows['validation'])
    fixtures = json.loads((source/'fixtures.json').read_text())
    capabilities = json.loads((source/'verifier-capabilities.json').read_text())
    caches, assets = verify_row_assets(source, rows, capabilities, fixtures)
    prompts = {split: {budget: verify_prompts(source, split, rows[split], budget)
                       for budget in BUDGETS} for split in SPLITS}

    files = {Path(f'{split}.jsonl') for split in SPLITS}
    files.update(Path(meta[field]) for budgets in prompts.values() for meta in budgets.values()
                 for field in ('binary', 'index'))
    files.update(Path(name) for name in ('fixtures.json', 'verifier-capabilities.json',
                                         'difficulty-bins.json', 'contamination-audit.json',
                                         'baseline-metrics.json', 'goldilocks-metrics.json'))
    files.update(caches)
    files.update(assets)
    official = {path.relative_to(source) for path in (source/'official').rglob('*') if path.is_file()}
    if not official:
        raise ValueError('Official held-out source files are missing')
    files.update(official)

    def copy_and_check(path):
        dest = target/path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/path, dest)
        expected = assets[path] if path in assets else digest(source/path)
        if digest(dest) != expected:
            raise ValueError(f'Published artifact hash mismatch for {path}')
        return str(path), expected

    with ThreadPoolExecutor(max_workers=16) as workers:
        checksums = dict(workers.map(copy_and_check, sorted(files)))

    shutil.copyfile(takeaways, target/'takeaways.md')
    manifest = dict(
        schema_version=1,
        source_release=str(source),
        splits={split: dict(path=f'{split}.jsonl', examples=len(rows[split]),
                            by_source=dict(Counter(row['source'] for row in rows[split])))
                for split in SPLITS},
        prompt_encoding=dict(dtype='uint32', byte_order='little', thinking_budgets=CEILINGS,
                             splits=prompts),
        fixtures=dict(manifest='fixtures.json', count=len(assets)),
        typed_references=dict(capability_manifest='verifier-capabilities.json', count=len(caches)),
        official_holdouts=sorted(map(str, official)),
        artifacts_sha256=checksums,
    )
    write_json(target/'dataset-manifest.json', manifest)
    return manifest


@app.function(image=image, volumes={'/vol': volume}, cpu=4, memory=7500, timeout=480)
def publish_volume():
    """Publish an immutable pool on the same private Modal volume."""
    volume.reload()
    manifest = publish(PROVENANCE/'frozen', DESTINATION, Path('/mnt/business-pool-takeaways.md'))
    volume.commit()
    return dict(path=str(DESTINATION), splits=manifest['splits'],
                thinking_budgets=manifest['prompt_encoding']['thinking_budgets'],
                fixtures=manifest['fixtures']['count'], typed_references=manifest['typed_references']['count'],
                verified_artifacts=len(manifest['artifacts_sha256']))


@app.local_entrypoint()
def main():
    print(json.dumps(publish_volume.remote(), indent=2))
