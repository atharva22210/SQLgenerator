"""Rescore unchanged SQL fragments and the chosen/rejected preference decisions."""

from hashlib import sha256
import json
from pathlib import Path

import modal

from RL.baseline_goldilocks.common import digest, volume, write_json
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.contrast.settings import OUT as ORIGINAL
from RL.preference_sql.settings import INITIAL
from RL.preference_sql.worker import load_initializer
from .worker import ARMS, OUTPUT, stored_training

app = modal.App('sqlgen-localized-dpo-fragment-probe')


def rescore(model, rows, fragments):
    """Compute per-fragment sums with the exact saved autoregressive histories."""
    import torch
    from RL.preference_sql.loss import answer_token_scores

    scores = {}
    with torch.inference_mode():
        for offset in range(0, len(rows), 4):
            batch = rows[offset:offset + 4]
            token_values = answer_token_scores(model, batch)
            for i, row in enumerate(batch):
                scores[row['example_id']] = [token_values[i].tolist(), token_values[i + len(batch)].tolist()]
    return {name: [[sum(scores[f['example']][j][i] for i in offsets)
                    for j, offsets in enumerate(f['positions'])] for f in entries]
            for name, entries in fragments.items()}


@app.function(image=runtime, gpu='A10', cpu=(2, 4), memory=16384, timeout=680,
              startup_timeout=420, volumes={'/vol': volume}, retries=0, single_use_containers=True)
def run(training, selection_sha, original_sha, new_fragments, old_fragments, scaled=False):
    """Score the initializer and all six early/final milestones."""
    import torch

    from .scale.settings import OUTPUT as SCALED

    output = SCALED if scaled else OUTPUT
    volume.reload()
    model = load_initializer()
    raw = (output / 'selection.json').read_bytes()
    identity = sha256(raw).hexdigest()
    initializer = digest(INITIAL)
    original = (ORIGINAL / 'selection.json').read_bytes()
    if identity != selection_sha or sha256(original).hexdigest() != original_sha:
        raise ValueError('Fragment positions were built for a different selection')
    new_rows = [r for r in json.loads(raw)['rows'] if r['bucket'] != 'replay']
    old_rows = [r for r in json.loads(original)['rows'] if r['bucket'] != 'replay']
    sources = [(new_rows, new_fragments), (old_rows, old_fragments)]
    fragments = new_fragments | old_fragments
    states = {}

    def save_state(name):
        states[name] = {key: value for rows, entries in sources
                        for key, value in rescore(model, rows, entries).items()}
        print('LOCALIZED_FRAGMENT_PROBE', name, flush=True)

    save_state('step8')
    for result in training:
        info = result['identity']
        if info['arm'] not in ARMS or info['selection_sha256'] != identity or info['initializer_sha256'] != initializer:
            raise ValueError('Fragment probe received weights from another experiment')
        for path in result['checkpoints']:
            state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            if state['identity'] != info:
                raise ValueError('Checkpoint does not match its training receipt')
            model.load_state_dict(state['model'])
            save_state(info['arm'] + '/' + Path(path).stem)
    destination = output / 'fragment-scores.json'
    write_json(destination, dict(selection_sha256=identity, fragments=fragments, states=states))
    volume.commit()
    return {name: len(items) for name, items in fragments.items()}


@app.local_entrypoint()
def main(scaled: bool=False):
    from tokenizers import Tokenizer
    from .fragments import probes
    from .scale.settings import OUTPUT as SCALED

    output = SCALED if scaled else OUTPUT
    remote = modal.Volume.from_name('sqlgen-sft-data', environment_name='main')
    raw = b''.join(remote.read_file(str(output.relative_to('/vol') / 'selection.json')))
    original = b''.join(remote.read_file(str(ORIGINAL.relative_to('/vol') / 'selection.json')))
    tokenizer = Tokenizer.from_file('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    _, new = probes(json.loads(raw)['rows'], tokenizer, localized=True)
    _, old = probes(json.loads(original)['rows'], tokenizer, localized=False)
    print('LOCALIZED_FRAGMENT_PLANNED', {key: len(value) for key, value in (new | old).items()}, flush=True)
    training_path = output.relative_to('/vol') / 'arms/local_dpo/training.json'
    training = [json.loads(b''.join(remote.read_file(str(training_path))))] if scaled else stored_training()
    result = run.remote(training, sha256(raw).hexdigest(), sha256(original).hexdigest(), new, old, scaled)
    print('LOCALIZED_FRAGMENT_DONE', json.dumps(result), flush=True)
