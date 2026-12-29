"""Measure historical training answers without exporting SQL from the volume."""
import json
from pathlib import Path
import modal
from RL.verifier.launch import image, volume
from RL.baseline_goldilocks.common import TOKENIZER
from RL.external_source_profile.final_business.settings import ROOT
from RL.infrastructure_selection.part_a_inference.baseline import POOL

app = modal.App('sqlgen-1f-lengths')


@app.function(image=image, volumes={'/vol': volume}, cpu=2, timeout=300, scaledown_window=2)
def collect():
    """Return only reference token counts and deidentified sampled answer statistics."""
    from transformers import PreTrainedTokenizerFast
    from RL.verifier.policy import extract_sql
    tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER, local_files_only=True)
    def size(text):
        return len(tokenizer.encode(text, add_special_tokens=False))
    ids = {json.loads(line)['example_id'] for line in POOL.read_text().splitlines()}
    refs = {r['example_id']: size(r['reference_sql'])
            for r in map(json.loads, (ROOT/'frozen/train.jsonl').read_text().splitlines())
            if r['example_id'] in ids}
    if refs.keys() != ids:
        raise ValueError('Reference coverage mismatch')
    rows = []
    for path in sorted((ROOT/'scored').glob('*.json')):
        for g in json.loads(path.read_text()):
            if g['split'] != 'train' or g['example_id'] not in ids:
                continue
            for a in g['samples']:
                sql = size(extract_sql(a['response'])[0]) if a['reward']==1 else None
                rows.append([g['budget'], a['response_tokens'], a['reward'], sql, a['truncated']])
    return dict(reference=list(refs.values()), samples=rows)


@app.local_entrypoint()
def main():
    """Store lengths locally for offline cap comparisons."""
    data = collect.remote()
    path = Path('artifacts/rl/1f/diagnostics/lengths.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    print(len(data['reference']), len(data['samples']))
