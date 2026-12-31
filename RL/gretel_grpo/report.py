"""Download the completed Gretel cycle and compare the same validation pairs."""

import argparse
import json
from pathlib import Path
import re

from RL.full_cycle.gpu import GRETEL_ROOT, volume, write_json
from RL.gretel_temperature_probe.run import BASELINE, SOURCE, compare, pair


def archive(run_id):
    """Save evidence from one completed run, without downloading model weights."""
    if not re.fullmatch('[a-zA-Z0-9-]+', run_id):
        raise ValueError('Invalid run ID')
    remote = str(GRETEL_ROOT/run_id).removeprefix('/vol')
    dest = Path('artifacts/rl/gretel_grpo')/run_id
    dest.mkdir(parents=True,exist_ok=True)

    def download(name):
        payload = b''.join(volume.read_file(f'{remote}/{name}'))
        target = dest/name
        temp = target.with_suffix('.tmp')
        temp.write_bytes(payload)
        temp.replace(target)
        return payload

    status = json.loads(download('status.json'))
    manifest = json.loads(download('manifest.json'))
    updates = manifest['updates']
    if status['state'] != 'completed' or status['completed_updates'] != updates:
        raise ValueError('Expected a completed Gretel-only cycle')
    history = [json.loads(row) for row in download('history.jsonl').splitlines()]
    if len(history) != updates or sum(row['questions'] for row in history) != 4800:
        raise ValueError('Incomplete training history')
    for update in range(manifest['updates_per_pass'], updates+1, manifest['updates_per_pass']):
        download(f'valid-{update:03}.json')
    candidate = json.loads(download(f'probe-{updates:03}-full.json'))['records']
    baselines = {
        'sft1': json.loads((BASELINE/'rechecked/baseline/probe-000-full.json').read_text()),
        'mixed_adaptive': json.loads((BASELINE/'rechecked/baseline/probe-096-full.json').read_text()),
    }
    expected = {pair(row) for row in candidate if row['source'] == SOURCE}
    if len(candidate) != 668 or len(expected) != 668:
        raise ValueError('Unexpected Gretel-only validation scope')
    # Report both baselines on the same complete pairs so a missing verdict
    # cannot shift the denominator between the two comparisons.
    keep = {pair(row) for row in candidate if all(a['reward'] is not None for a in row['answers'])}
    for panel in baselines.values():
        gretel = [row for row in panel if row['source'] == SOURCE]
        if {pair(row) for row in gretel} != expected:
            raise ValueError('Archived validation questions differ')
        keep &= {pair(row) for row in gretel if None not in row['rewards']}
    on_common = [row for row in candidate if pair(row) in keep]
    comparisons = {
        label: compare([row for row in panel if pair(row) in keep], on_common)
        for label,panel in baselines.items()
    }
    result = dict(status=status, manifest=manifest, comparisons=comparisons,
                  planned_validation_pairs=len(expected), matched_pairs=len(keep))
    write_json(dest/'comparison.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    print(json.dumps(archive(parser.parse_args().run_id), indent=2))
