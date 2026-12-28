"""Bounded native/JEV screen and original SFT-1 inference on two business sources."""

from collections import Counter
from math import isclose
import json
import time

import modal

from RL.baseline_goldilocks.common import volume, write_json
from RL.external_source_profile.run import INPUT, app as pilot_app, cpu_image, generate, hydrate, score
from RL.external_source_profile.settings import OUT
from RL.verifier.policy import typed_row

from .sources import NAMES

app = modal.App('sqlgen-business-source-pilot')
app.include(pilot_app)
historical = modal.Volume.from_name('sqlgen-data', environment_name='main')
posttrain = modal.Volume.from_name('post-train-data', environment_name='main')


def matches_upstream(row, result):
    """Check scoped Shop SQLite answers against typed MySQL results.

    A declared SQLite DATE is returned as ISO text. Map MySQL DATE results to
    that representation and permit tiny floating-point drift. Preserve column
    width, duplicates, and explicit ordering. Gretel uses native MySQL gold.
    """
    if row['source'] != NAMES[1]:
        return True
    if result['columns'] != row['upstream_columns'] or len(result['rows']) != len(row['upstream_rows']):
        return False

    def normal(cells):
        return tuple(('str' if kind=='date' else kind, float(value) if kind=='number' else value)
                     for kind,value in cells)

    expected = [normal(typed_row(cells)) for cells in row['upstream_rows']]
    actual = [normal(cells) for cells in result['rows']]
    if not row['upstream_ordered']:
        expected.sort()
        actual.sort()
    return all(expected_kind==actual_kind and (
        isclose(a,b,rel_tol=1e-10,abs_tol=1e-8) if expected_kind=='number' else a==b)
        for left,right in zip(expected,actual,strict=True)
        for (expected_kind,a),(actual_kind,b) in zip(left,right,strict=True))


def judge_input(row):
    """Supply bounded fixture evidence and record the full result size explicitly."""
    cells = row.get('upstream_rows', [])
    preview = row['preview']
    if row['source'] == NAMES[0]:
        preview = [statement[:4000] for statement in preview]
    return dict(row, mysql_schema=row['prompt_schema'], fixture_inserts=[],
                evidence=dict(fixture_preview=preview, supplied_rows=row['fixture_rows'],
                              sqlite_answer_excerpt=cells[:16], sqlite_answer_rows=len(cells)
                              if row['source']==NAMES[1] else None, excerpt_is_partial=True))


@app.function(image=cpu_image, volumes={'/vol':volume,'/historical':historical,'/posttrain':posttrain},
              cpu=4, memory=8192, timeout=460, scaledown_window=2)
def choose(deadline: float):
    """Publish only the deduplicated pilot panels chosen before native/JEV review."""
    from .selection import select

    rows, distributions, coverage = select(INPUT, min(deadline,time.time()+390))
    summary = dict(distributions=distributions, covered_files=len(coverage['covered']),
                   manifests=len(coverage['manifests']), unresolved=coverage['unresolved'],
                   historical_questions=coverage['unique_historical_questions'],
                   excluded=len(coverage['excluded_source_ids']))
    for name, panel in rows.items():
        write_json(OUT/name/'candidates.json', panel)
    write_json(OUT/'business-pilot/overlap.json', coverage)
    write_json(OUT/'business-pilot/selection.json', summary)
    write_json(OUT/'business-pilot/ingestion.json', json.loads((INPUT/'ingestion.json').read_text()))
    volume.commit()
    print(json.dumps(summary), flush=True)
    return summary


@app.function(image=cpu_image, volumes={'/vol':volume}, cpu=4, memory=8192,
              timeout=480, scaledown_window=2, secrets=[modal.Secret.from_name('typesafe-jev')])
def screen_business(source: str, deadline: float):
    """Run all existing gates with full source rows and no generated fixtures."""
    from RL.gretel_rl_final.validation import validate_records

    volume.reload()
    folder = OUT/source
    candidates = json.loads((folder/'candidates.json').read_text())
    result = validate_records(folder, hydrate(candidates), min(deadline,time.time()+420),
                              volume.commit, judge_input=judge_input, reference_check=matches_upstream,
                              persist_fixture_inserts=False)
    accepted = {row['example_id'] for row in result['accepted']}
    panel = [row for row in candidates if row['example_id'] in accepted][:64]
    for index,row in enumerate(panel):
        row['profile_index'] = index
    write_json(folder/'panel.json', panel)
    reasons = Counter()
    for path in (folder/'gretel_final_validation/pilot/records').glob('*.json'):
        reasons[json.loads(path.read_text())['native'].get('reason','available')] += 1
    report = dict(result['report'], native_statuses=dict(reasons), selected_for_profile=len(panel))
    write_json(folder/'screen.json', report)
    volume.commit()
    print(json.dumps(dict(source=source,screen=report)), flush=True)
    return report


@app.local_entrypoint()
def main(deadline: float):
    """Cap each phase and keep incomplete overlap audits outside profiling."""
    if time.time() >= deadline-590:
        raise TimeoutError('Insufficient time for screening and profiling')
    selected = choose.remote(deadline-570)
    if selected['unresolved']:
        raise ValueError('Incomplete historical overlap coverage')
    screens = {source:screen_business.spawn(source,deadline-360) for source in NAMES}
    generation = {}
    for source,call in screens.items():
        try:
            result = call.get(timeout=max(1,deadline-355-time.time()))
        except TimeoutError:
            print(f'{source} screening timed out.',flush=True)
            continue
        if result['accepted'] < 32:
            print(f"{source} accepted {result['accepted']} candidates. Profile minimum is 32.",flush=True)
            continue
        generation[source] = generate.spawn(source,deadline-100)
    for source,call in generation.items():
        try:
            call.get(timeout=max(1,deadline-90-time.time()))
        except Exception as error:
            print(f'{source}: scoring saved groups after {type(error).__name__}',flush=True)
    reports = {source:score.spawn(source) for source in generation}
    for source,call in reports.items():
        try:
            call.get(timeout=max(1,deadline-time.time()))
        except TimeoutError:
            print(f'{source} scoring timed out.',flush=True)
