"""Rebuild per-run plots and a comparison dashboard from local 1B traces."""
import json
from pathlib import Path
from statistics import mean

from .dashboard import dashboard
from .report import completion, report


def summarize(run):
    """Compute full-batch latency and separately measure the final five answers."""
    _, ranks = completion(run['events'], 512)
    tokens = sum(a['length'] for a in run['answers'])
    if tokens != sum(e[1] for e in run['events']):
        raise ValueError('Token counts disagree')
    return dict(seconds=run['elapsed'], rate=tokens/run['elapsed'],
                tail=ranks[100]-ranks[99], memory=max(g[2] for g in run['gpu']),
                utilization=mean(g[1] for g in run['gpu']), tokens=tokens,
                capped=sum(a['finish']=='length' for a in run['answers']))


def compare(folder):
    """Write offline HTML alongside each trace and a linked index in folder."""
    rows, records = {}, []
    references = {}
    shuffled = {}
    for path in sorted(folder.glob('*/*/*.json')):
        run = json.loads(path.read_text())
        manifest = {p['example']: p for p in run['prompts']}
        reference = references.setdefault(run.get("panel_seed", 42), manifest)
        if manifest != reference or len(manifest) != 64:
            raise ValueError('Panel mismatch')
        # A dictionary comparison alone cannot detect changed submission order.
        if not run.get('long_first'):
            seed = run.get('panel_seed', 42)
            if shuffled.setdefault(seed, run['prompts']) != run['prompts']:
                raise ValueError('Shuffled prompt order changed')
        label = f'{path.parents[1].name} / {path.stem} (lp={run["scores"]})'
        if run.get('long_first'):
            label += ' long-first'
        if 'panel_seed' in run:
            label += f" · seed {run['panel_seed']}"
        if label in rows:
            label += f' · {path.parent.name}'
        rows[label] = summarize(run)
        html = path.with_suffix('.html')
        report(run, html)
        seed = run.get('panel_seed', 42)
        records.append(dict(rows[label], trial=path.parents[1].name, seed=seed,
                            long=run.get('long_first', False), scores=run['scores'],
                            id=f"{seed} / {int(path.stem)+1}", url=str(html.relative_to(folder)),
                            init=run['init'], warm=run['warm']))
    (folder/'index.html').write_text(dashboard(records))
    (folder/'summary.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    compare(Path('artifacts/rl/1b'))
