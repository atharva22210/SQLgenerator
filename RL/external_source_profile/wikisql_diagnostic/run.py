"""Paired WikiSQL identifier and schema diagnostic on the accepted pilot panel."""

from collections import Counter
import json
from statistics import median
import time

import modal

from RL.baseline_goldilocks.common import TOKENIZER, volume, write_json
from RL.external_source_profile.run import app as pilot_app, cpu_image, generate, hydrate, score
from RL.external_source_profile.settings import OUT

from .rename import renamed_record, table_names

SOURCE = 'wikisql-compact-schema'
FOLDER = OUT/SOURCE
ORIGINAL = OUT/'wikisql'
app = modal.App('sqlgen-wikisql-compact-schema')
app.include(pilot_app)


@app.function(image=cpu_image, volumes={'/vol':volume}, cpu=4, memory=8192,
              timeout=150, scaledown_window=2)
def prepare(names: dict[str, str]):
    """Build the paired panel, then execute all 126 MySQL references before inference."""
    from RL.data_preparation.final_export import load_student_configuration, prompt_record
    from RL.external_source_profile.scoring import reference_matches
    from RL.verifier.policy import equal
    from RL.verifier.service import Limits, Verifier

    volume.reload()
    old = json.loads((ORIGINAL/'panel.json').read_text())
    if len(old) != 63 or {row['table_id'] for row in old} != set(names):
        raise ValueError('Expected the exact prior 63-prompt WikiSQL panel')
    if [r['profile_index'] for r in old] != list(range(63)):
        raise ValueError('Original WikiSQL order or seed indices changed')
    tokenizer, _ = load_student_configuration(TOKENIZER)
    panel = []
    for row in old:
        renamed = renamed_record(row, names[row['table_id']])
        physical = renamed['mysql_schema']
        # Match the archived prompt encoder while retaining physical MySQL DDL
        # for imports. Compact formatting never changes the execution types.
        encoded = prompt_record(dict(renamed, mysql_schema=renamed['prompt_schema']), tokenizer)
        panel.append(dict(encoded, mysql_schema=physical))
    old_rows = [dict(row, verifier_split='train') for row in old]
    verifier = Verifier(hydrate(old_rows+panel), FOLDER/'references',
                        Limits(workers=8, query_ms=1000, max_rows=20000))
    results = []
    try:
        for original, renamed in zip(old_rows, panel, strict=True):
            eid = original['example_id']
            old_key = 'train', eid
            new_key = 'validation', eid
            before = verifier.references.get(old_key)
            after = verifier.references.get(new_key)
            agrees = bool(before and after and equal(before['result'], after['result'], False)
                          and reference_matches(original, before['result'])
                          and reference_matches(renamed, after['result']))
            results.append(dict(example_id=eid, preserved=agrees,
                                original_unavailable=verifier.unavailable.get(old_key),
                                renamed_unavailable=verifier.unavailable.get(new_key),
                                result_rows=len(after['result']['rows']) if after else None))
    finally:
        verifier.close()
    summary = dict(reference_results_preserved=sum(row['preserved'] for row in results),
                   total=len(results), mysql_version=verifier.mysql_version,
                   original_median_prompt_tokens=median(r['prompt_tokens'] for r in old),
                   renamed_median_prompt_tokens=median(r['prompt_tokens'] for r in panel),
                   original_median_schema_tokens=median(r['schema_tokens'] for r in old),
                   renamed_median_schema_tokens=median(r['schema_tokens'] for r in panel),
                   questions_updated=sum(a['question'] != b['question'] for a,b in zip(old,panel,strict=True)))
    write_json(FOLDER/'reference-parity.json', dict(summary, examples=results))
    if summary['reference_results_preserved'] != len(panel):
        volume.commit()
        raise ValueError(f"Reference results survived on {summary['reference_results_preserved']}/63")
    write_json(FOLDER/'panel.json', panel)
    volume.commit()
    print(json.dumps(summary), flush=True)
    return summary


@app.function(image=cpu_image, volumes={'/vol':volume}, cpu=2, memory=4096,
              timeout=90, scaledown_window=2)
def compare():
    """Compare original and renamed responses on the same completed prompt IDs."""
    from RL.external_source_profile.scoring import summarize_profiles

    volume.reload()
    old = json.loads((ORIGINAL/'scored.json').read_text())
    new = json.loads((FOLDER/'scored.json').read_text())
    ids = {group['example_id'] for group in new}
    old_paired = [group for group in old if group['example_id'] in ids]
    if len(ids) != len(new) or len(old_paired) != len(new):
        raise ValueError('Scored diagnostic groups do not match the original panel')
    previous = summarize_profiles(old_paired)
    current = summarize_profiles(new)
    first = {group['example_id']:group for group in old_paired}
    transitions = Counter((first[group['example_id']]['greedy']['reward'], group['greedy']['reward'])
                          for group in new)
    result = dict(previous=previous, current=current,
                  greedy_wrong_to_right=transitions[0,1], greedy_right_to_wrong=transitions[1,0],
                  original_groups=len(old), paired_groups=len(new),
                  parity=json.loads((FOLDER/'reference-parity.json').read_text()),
                  checkpoint_parity=json.loads((FOLDER/'parity.json').read_text()))
    write_json(FOLDER/'comparison.json', result)
    volume.commit()
    print(json.dumps({k:v for k,v in result.items() if k != 'parity'}), flush=True)
    return result


@app.local_entrypoint()
def main(deadline: float):
    """Gate generation on exact MySQL result parity and keep time for scoring."""
    if time.time() >= deadline-180:
        raise TimeoutError('Insufficient time for the diagnostic')
    prepare.remote(table_names())
    try:
        generate.spawn(SOURCE, deadline-90).get(timeout=max(1, deadline-75-time.time()))
    except TimeoutError:
        print('Inference reached its time limit. Scoring saved groups.', flush=True)
    report = score.spawn(SOURCE).get(timeout=max(1, deadline-40-time.time()))
    if report['generated_prompt_groups']:
        compare.spawn().get(timeout=max(1, deadline-time.time()))
