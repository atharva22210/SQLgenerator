"""Write small readable previews of the existing normal SQL budget buckets."""
import json
from pathlib import Path

import pyarrow.parquet as pq

from .chat import digest
from .messages import sql_messages


def assistant_preview(record):
    """Render the stored reasoning and SQL, excluding sql_explanation.

    This uses the same role/content renderer as the abstention examples.
    No source text is shortened, rewritten or added as reasoning.
    """
    return sql_messages(record)[-1]['content']


def write_sql_previews(bundle, examples_per_split=3):
    """Save examples for zero/low/medium/high without editing training Parquets.

    Read paths and checksums from the current domain-split manifest. Each JSON
    includes unchanged source records plus their rendered role/content messages.
    Choose differing complexity labels where available, so a
    file is not accidentally just several neighboring basic-SQL examples.
    """
    bundle = Path(bundle)
    manifest = json.loads((bundle / 'splits-domain-v2/manifest.json').read_text())
    written = {}
    for budget in ('zero', 'low', 'medium', 'high'):
        result = dict(budget=budget, preview_only=True,
                      note='messages shows the shared user/assistant format; content is the text of that role. Other fields are source metadata. Training Parquets unchanged; sql_explanation excluded.',
                      source_files={})
        for split in ('train', 'val'):
            key = (f'sql_optional_zero/{split}.parquet' if budget == 'zero' else
                   f'sql/{split}/{budget}.parquet')
            meta = manifest['files'][key]
            path = bundle / meta['path']
            if path.stat().st_size != meta['bytes'] or digest(path) != meta['sha256']:
                raise ValueError('SQL preview source checksum differs')
            rows = pq.read_table(path).to_pylist()
            if not rows or examples_per_split < 1:
                raise ValueError('Need nonempty SQL source and positive preview size')
            selected, seen = [], set()
            for row in rows:
                if row.get('sql_complexity') not in seen:
                    selected.append(row)
                    seen.add(row.get('sql_complexity'))
                if len(selected) == examples_per_split:
                    break
            for row in rows:
                if len(selected) >= examples_per_split:
                    break
                if row not in selected:
                    selected.append(row)
            result[split] = [dict(messages=sql_messages(row), **row) for row in selected]
            result['source_files'][split] = dict(path=meta['path'], sha256=meta['sha256'])
        target = bundle / 'previews/sql' / budget / 'examples.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2))
        written[budget] = dict(path=str(target.relative_to(bundle)), sha256=digest(target))
    return written
