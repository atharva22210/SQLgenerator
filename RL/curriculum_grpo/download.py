"""Download only the evidence needed for a completed curriculum report."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from RL.baseline_goldilocks.common import volume, write_json
from .compare import BASE


def download(run_id):
    """Cache original artifacts in an ignored directory, excluding model weights."""
    if not run_id or not all(c.isalnum() or c == '-' for c in run_id):
        raise ValueError('Expected a run ID')
    dest = Path('artifacts/rl/curriculum_grpo') / run_id
    root = '/rl_experiments/grpo-curriculum/' + run_id

    def copy(name):
        path = dest / name
        if path.exists():
            if path.suffix == '.json':
                json.loads(path.read_text())
            return
        remote = BASE + '/' + name[9:] if name.startswith('baseline/') else root + '/' + name
        data = b''.join(volume.read_file(remote))
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp')
        temp.write_bytes(data)
        temp.replace(path)

    names = ['history.jsonl','manifest.json','status.json','profile.json','probe-000.json',
             'probe-096.json','baseline/manifest.json','baseline/history.jsonl',
             'baseline/probe-000-full.json','baseline/probe-096-full.json']
    names += [f'baseline/valid-{i:03}.json' for i in range(0,97,24)]
    names += [f'valid-{i:03}.json' for i in range(0,97,24)]
    names += [f'probe-{i:03}-full.json' for i in range(24,97,24)]
    names += [f'pass-{i}.json' for i in range(1,5)]
    names += [f'rollouts/{i:03}.json' for i in range(1,97)]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(copy, names))
    for suffix in ('', '/checkpoints'):
        files = volume.listdir(root + suffix)
        write_json(dest/('timestamps'+suffix.replace('/','-')+'.json'),
                   {f.path.split('/')[-1]: [f.mtime,f.size] for f in files})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    download(parser.parse_args().run_id)
