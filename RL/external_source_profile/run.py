"""Deadline-bounded, inference-only WikiSQL and Verified SQL Rewards pilot."""

from collections import Counter
from functools import cache
import gzip
import json
import os
from pathlib import Path
import time

import modal

from pretraining_experiments.qwen_sql_teacher.launch import mysql_image
from RL.baseline_goldilocks.common import CHECKPOINT, volume, write_json

from .generation import app as inference_app, generate
from .settings import OUT, SOURCE_NAMES

app = modal.App('sqlgen-external-source-profile')
app.include(inference_app)
SNAPSHOT = Path(os.environ.get('SQLGEN_EXTERNAL_INPUT_DIR', '/private/tmp/sqlgen-external-profile'))
INPUT = Path('/mnt/external-inputs')
cpu_image = (mysql_image.add_local_python_source('RL', 'SFT')
             .add_local_dir(SNAPSHOT/'bundle', str(INPUT))
             .add_local_file(SNAPSHOT/'token_mixture.py', '/root/training/token_mixture.py')
             .add_local_file(SNAPSHOT/'token_share_data.py', '/root/training/token_share_data.py'))
historical = modal.Volume.from_name('sqlgen-data', environment_name='main')
posttrain = modal.Volume.from_name('post-train-data', environment_name='main')


@cache
def fixture(key):
    """Decompress each selected upstream database only once per worker."""
    with gzip.open(INPUT/'fixtures'/(key+'.jsonl.gz'), 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def hydrate(rows):
    return [dict(row, fixture_inserts=fixture(row['fixture'])) for row in rows]


@app.function(image=cpu_image, volumes={'/vol':volume}, cpu=4, memory=8192, timeout=420, scaledown_window=2)
def baseline():
    from .prepare import BUNDLE
    from .training_baseline import replay

    result = replay(CHECKPOINT, BUNDLE)
    write_json(OUT/'sft1-training.json', result)
    volume.commit()
    print(json.dumps(result), flush=True)
    return result


@app.function(image=cpu_image, volumes={'/vol':volume, '/historical':historical, '/posttrain':posttrain},
              cpu=4, memory=8192, timeout=530, scaledown_window=2)
def select(deadline: float):
    from .prepare import prepare

    rows, stats, audit = prepare(INPUT, min(deadline, time.time()+460))
    write_json(OUT/'source-distributions.json', stats)
    write_json(OUT/'overlap.json', audit)
    failures = [r for r in audit['unresolved'] if r['required']]
    for source, candidates in rows.items():
        write_json(OUT/source/'candidates.json', candidates)
    volume.commit()
    result = dict(distributions=stats, covered_files=len(audit['covered']),
                  inspected_manifests=len(audit['manifests']), unresolved_files=len(audit['unresolved']),
                  required_failures=failures, selected={source:len(value) for source,value in rows.items()})
    print(json.dumps(result), flush=True)
    return result


@app.function(image=cpu_image, volumes={'/vol':volume, '/historical':historical, '/posttrain':posttrain},
              cpu=4, memory=8192, timeout=430, scaledown_window=2)
def audit_overlap(deadline: float):
    from .prepare import overlap_report, read_rows

    rows = [row for source in SOURCE_NAMES for row in read_rows(INPUT/(source+'.jsonl'))]
    audit = overlap_report(rows, min(deadline, time.time()+380))
    write_json(OUT/'overlap-complete.json', audit)
    selected = {}
    for name in SOURCE_NAMES:
        candidates = json.loads((OUT/name/'candidates.json').read_text())
        ids = {row['source_id'] for row in candidates}
        selected[name] = sorted(ids.intersection(audit['excluded_source_ids']))
    result = dict(selected_overlaps=selected, excluded=audit['excluded_source_ids'],
                  manifests=len(audit['manifests']), covered=len(audit['covered']),
                  required=sum(row['required'] for row in audit['covered']),
                  unique_questions=audit['unique_historical_questions'], unresolved=audit['unresolved'])
    volume.commit()
    print(json.dumps(result), flush=True)
    return result


@app.function(image=cpu_image, volumes={'/vol':volume}, cpu=4, memory=8192, timeout=650, scaledown_window=2,
              secrets=[modal.Secret.from_name('typesafe-jev')])
def screen(source: str, deadline: float):
    from RL.gretel_rl_final.validation import validate_records
    from RL.data_preparation.final_export import load_student_configuration, prompt_record
    from .prepare import BUNDLE
    from .scoring import judge_input, reference_matches
    from .sources import translated

    volume.reload()
    folder = OUT/source
    candidates = json.loads((folder/'candidates.json').read_text()) if source in SOURCE_NAMES else []
    if not candidates:
        return dict(total=0, accepted=0, acceptance_rate=None)
    if source == 'verified_sql_rewards':
        revisions = [(row, translated(row['upstream_sql'])) for row in candidates]
        changed = [(row, query) for row, query in revisions if query != row['reference_sql']]
        if changed:
            tokenizer, _ = load_student_configuration(BUNDLE/'tokenizer')
            old_report = folder/'screen.json'
            if old_report.exists() and not (folder/'screen-before-alias-fix.json').exists():
                write_json(folder/'screen-before-alias-fix.json', json.loads(old_report.read_text()))
            for row, query in changed:
                row.update(prompt_record(dict(row, reference_sql=query), tokenizer))
            write_json(folder/'candidates.json', candidates)
            print(f'Updated {len(changed)} translated SQL references on the same candidate panel', flush=True)
    checks = validate_records(folder, hydrate(candidates), min(deadline, time.time()+555),
                              volume.commit, judge_input=judge_input,
                              reference_check=reference_matches, persist_fixture_inserts=False)
    accepted_ids = {row['example_id'] for row in checks['accepted']}
    panel = [r for r in candidates if r['example_id'] in accepted_ids][:64]
    for idx, row in enumerate(panel):
        row['profile_index'] = idx
    write_json(folder/'panel.json', panel)
    native_reasons = Counter()
    for path in (folder/'gretel_final_validation/pilot/records').glob('*.json'):
        record = json.loads(path.read_text())
        native_reasons[record['native'].get('reason', 'available')] += 1
    report = dict(checks['report'], native_statuses=dict(native_reasons),
                  acceptance_rate=len(accepted_ids)/len(candidates), selected_for_profile=len(panel))
    write_json(folder/'screen.json', report)
    volume.commit()
    print(json.dumps(dict(source=source, screen=report)), flush=True)
    return report


@app.function(image=cpu_image, volumes={'/vol':volume}, cpu=4, memory=8192, timeout=240, scaledown_window=2)
def score(source: str):
    volume.reload()
    from RL.verifier.service import Limits, Verifier
    from .scoring import parseable, summarize_profiles

    folder = OUT/source
    groups = []
    for path in sorted(folder.glob('rollouts-*.json')):
        groups.extend(json.loads(path.read_text()))
    if not groups:
        return summarize_profiles(groups)
    panel = json.loads((folder/'panel.json').read_text())
    have = {g['example_id'] for g in groups}
    verifier = Verifier(hydrate([row for row in panel if row['example_id'] in have]),
                        folder/'references', Limits(workers=8, max_rows=20000))
    try:
        for offset in range(0, len(groups), 12):
            batch = groups[offset:offset+12]
            pairs = [(group['example_id'], r) for group in batch for r in [group['greedy'], *group['samples']]]
            judgments = verifier.verify_batch([
                dict(example_id=eid, rollout_id=str(i), response=r['response'])
                for i, (eid, r) in enumerate(pairs)], split='validation')
            for (_, result), verdict in zip(pairs, judgments, strict=True):
                result.update(verdict, parseable=parseable(result['response']))
    finally:
        verifier.close()
    report = summarize_profiles(groups)
    write_json(folder/'scored.json', groups)
    write_json(folder/'profile.json', report)
    volume.commit()
    print(json.dumps(dict(source=source, profile=report)), flush=True)
    return report


@app.local_entrypoint()
def main(deadline: float, phase: str = 'all', source: str = ''):
    """Run CPU checks and GPU inference only within the caller's hard deadline."""
    if time.time() >= deadline:
        raise ValueError('Pilot deadline passed')
    if source and (phase not in ('screen-profile', 'profile') or source not in SOURCE_NAMES):
        raise ValueError('A single source can be selected for a screening or profiling retry')
    selected_sources = (source,) if source else SOURCE_NAMES
    if phase == 'baseline':
        baseline.remote()
        return
    if phase == 'overlap':
        audit_overlap.remote(deadline-60)
        return
    if phase == 'all':
        before = baseline.spawn()
        selection = select.remote(deadline-490)
        print(json.dumps(dict(selection=selection)), flush=True)
        if selection['required_failures']:
            print('Training manifest coverage is incomplete; dependent screening deferred.', flush=True)
            before.get(timeout=max(1, deadline-time.time()))
            return
        checks = {source:screen.spawn(source, deadline-360) for source in SOURCE_NAMES}
    elif phase == 'screen-profile':
        checks = {name:screen.spawn(name, deadline-360) for name in selected_sources}
    elif phase == 'profile':
        checks = {}
    else:
        raise ValueError('Unknown pilot phase')

    pending = {}
    for source in selected_sources:
        if source in checks:
            report = checks[source].get(timeout=max(1, deadline-290-time.time()))
            if not report['accepted']:
                continue
        if time.time() < deadline-130:
            pending[source] = generate.spawn(source, deadline-130)
    for source, call in pending.items():
        try:
            call.get(timeout=max(1, deadline-90-time.time()))
        except Exception as error:
            print(f'{source}: generation ended early ({type(error).__name__}); scoring available groups.', flush=True)
    scoring = {source:score.spawn(source) for source in pending}
    for source, call in scoring.items():
        try:
            call.get(timeout=max(1, deadline-time.time()))
        except Exception as error:
            print(f'{source}: scoring incomplete ({type(error).__name__})', flush=True)
    if phase == 'all':
        before.get(timeout=max(1, deadline-time.time()))
