"""GPU workers for the localized preference experiment."""

from hashlib import sha256
import json
from pathlib import Path

import modal

from RL.baseline_goldilocks.common import volume
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.contrast.evaluate import evaluate_checkpoint
from RL.preference_sql.contrast.train import train_policy

app = modal.App('sqlgen-localized-dpo-gpu')
OUTPUT = Path('/vol/sft/runs/sft1-step8-localized-dpo-v1')
ARMS = ('chosen_control', 'full_dpo', 'local_dpo')


@app.function(image=runtime, gpu='A10', cpu=(2, 4), memory=16384, timeout=950,
              startup_timeout=420, volumes={'/vol': volume}, retries=0, single_use_containers=True)
def train_locked(arm, identity):
    """Train one arm using the same hashed receipts and verified batch order."""
    volume.reload()
    raw = (OUTPUT / 'selection.json').read_bytes()
    if sha256(raw).hexdigest() != identity or arm not in ARMS:
        raise ValueError('Training arm or verified selection changed')
    return train_policy(arm, identity, json.loads(raw)['rows'], OUTPUT)


@app.function(image=runtime, gpu='A10', cpu=(2, 4), memory=16384, timeout=1750,
              startup_timeout=420, volumes={'/vol': volume}, retries=0, max_containers=4,
              single_use_containers=True)
def evaluate_locked(score, training, checkpoint_name, lane, lanes):
    """Evaluate one early or final checkpoint with the common verifier."""
    volume.reload()
    name = training['identity']['arm']
    checkpoint = OUTPUT / 'arms' / name / f'{checkpoint_name}.pt'
    if str(checkpoint) not in training['checkpoints']:
        raise ValueError('Evaluation requested a checkpoint that was not saved')
    selection = OUTPUT / 'selection.json'
    if sha256(selection.read_bytes()).hexdigest() != training['identity']['selection_sha256']:
        raise ValueError('Checkpoint and evaluation manifest differ')
    dest = checkpoint.parent / 'validation' / checkpoint_name / f'lane-{lane:02}'
    return evaluate_checkpoint(score, training, checkpoint, selection, dest, lane, lanes)


def stored_training():
    """Resume evaluations against the original saved arms without retraining."""
    remote = modal.Volume.from_name('sqlgen-sft-data', environment_name='main')
    return [json.loads(b''.join(remote.read_file(str(OUTPUT.relative_to('/vol') / 'arms' / arm / 'training.json'))))
            for arm in ARMS]
