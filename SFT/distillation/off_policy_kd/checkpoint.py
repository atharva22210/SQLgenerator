"""Atomic native checkpoints, preserving optimizer, exact sample order and RNG."""
import json
import os
import random
from pathlib import Path
import torch


def save_checkpoint(path,student,optimizer,sampler,tokens,update,identity,run_id):
    """Store native dense weights compatible with the existing vLLM exporter.

    tokens counts additional D2 inputs, independent of the initializer's tokens.
    A checkpoint owns optimizer/sampler/RNG state; the initializer supplies only
    weights. Native config/state names are retained for shared evaluation tools.
    """
    from dataclasses import asdict
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    state=dict(model=student.state_dict(),model_config=asdict(student.config),
        optimizer=optimizer.state_dict(),sampler=sampler.state_dict(),tokens=tokens,
        update=update,identity=identity,run_id=run_id,python_rng=random.getstate(),
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    temporary=path.with_suffix('.writing.pt');torch.save(state,temporary);os.replace(temporary,path)


def restore(state,student,optimizer,sampler,identity):
    """Reject changed teacher, dataset, tokenizer or schedule before resuming."""
    if state['identity']!=identity:raise ValueError('Resume identity differs')
    student.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
    sampler.load_state_dict(state['sampler']);random.setstate(state['python_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] and torch.cuda.is_available():torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['tokens'],state['update']


def trim_history(path,update):
    """Remove post-checkpoint log rows after a crash, without keeping duplicates."""
    path=Path(path)
    if path.exists():
        rows=[json.loads(s) for s in path.read_text().splitlines()]
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows if r['optimizer_update']<=update))
