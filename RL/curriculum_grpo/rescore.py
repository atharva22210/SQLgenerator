"""Recheck affected sampled answers with the corrected CPU judge, without generation."""

import json
from pathlib import Path

import modal

from RL.baseline_goldilocks.common import volume, write_json
from RL.external_source_profile.final_business.export import ROOT
from RL.verifier.launch import image
from RL.verifier.policy import guard, requires_result_order

app = modal.App('sqlgen-curriculum-recheck')

PANELS = ('baseline/probe-000-full', 'baseline/probe-096-full', 'probe-096-full')


def changed_ids():
    """Find validation references for which the fix changes order sensitivity."""
    raw = b''.join(volume.read_file(str(ROOT / 'frozen/validation.jsonl')[4:]))
    changed = set()
    for row in map(json.loads, raw.splitlines()):
        tree = guard(row['reference_sql'], row.get('database_id', ''))
        if requires_result_order(tree, None) != requires_result_order(tree, row['question']):
            changed.add(row['example_id'])
    return changed


@app.function(image=image, volumes={'/vol': volume}, cpu=4, memory=12288,
              block_network=True, timeout=600, retries=0)
def recheck(records):
    """Load only the affected SQL fixtures, then return an ordered reward per answer."""
    from tempfile import TemporaryDirectory
    from transformers import PreTrainedTokenizerFast
    from RL.baseline_goldilocks.common import TOKENIZER
    from RL.external_source_profile.final_business.export import frozen_rows
    from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.reward import judge_records
    from RL.verifier.service import Verifier, Limits

    tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER, local_files_only=True)
    ids = {eid for _, eid, _, _ in records}
    with TemporaryDirectory() as tmp:
        engine = Verifier(list(frozen_rows(ids)), tmp, Limits(workers=4, max_rows=20000))
        try:
            if set(engine.references) != {('validation', eid) for eid in ids}:
                raise ValueError('Missing reference')
            results = []
            for start in range(0, len(records), 32):
                chunk = records[start:start+32]
                judged, _ = judge_records(engine, tokenizer, chunk, 'validation')
                for item, record in zip(judged, chunk, strict=True):
                    if item['key'] != record[0]:
                        raise ValueError('Reordered answer')
                    results.append(item['reward'])
            return results
        finally:
            engine.close()


@app.local_entrypoint()
def main(folder: str):
    """Read downloaded panels and save corrected counts separately from original rewards."""
    root = Path(folder)
    panels = [json.loads((root / (p + '.json')).read_text())['records'] for p in PANELS]
    ids = {r['example'] for r in panels[0]}
    changed = changed_ids() & ids
    print('Changed questions', len(changed), flush=True)
    if len({json.loads((path/'manifest.json').read_text())['first_pass']
            for path in (root, root / 'baseline')}) != 1:
        raise ValueError('Wrong validation manifest')
    pending, answers = [], []
    for rows in panels:
        for row in rows:
            for answer in row['answers']:
                if row['example'] in changed or answer['reward'] is None:
                    pending.append((str(len(pending)), row['example'], row['budget'], answer['ids']))
                    answers.append(answer)
    rewards = recheck.remote(pending)
    print('Rechecked', len(rewards), 'unresolved', rewards.count(None))
    for answer, reward in zip(answers, rewards, strict=True):
        answer['reward'] = reward
    for path, rows in zip(PANELS, panels, strict=True):
        counts = [dict(example=r['example'], budget=r['budget'], source=r['source'],
                       rewards=[a['reward'] for a in r['answers']]) for r in rows]
        write_json(root/'rechecked'/(path+'.json'), counts)
    write_json(root/'rechecked/affected.json', sorted(changed))
