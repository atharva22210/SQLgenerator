"""Retrospective, read-only reward audit. No held-out examples enter training."""
import csv
import json
from pathlib import Path

import modal
from SFT.distillation.grouped_reverse import run as base
from .config import Config

app = modal.App('sqlgen-kl-trace-reward')
LABEL = 'termination-recovery-kl002-20261220-v1'
EVALUATIONS = ('50m-self-distill-original-sft-baseline-v1',
               f'grouped-{LABEL}-screen250k-original-3061-250978')


def _parts(ids, eos):
    """Keep sampled tokenization on both sides of the native </think> boundary."""
    body = ids[:-1] if ids[-1] == eos else ids
    from .trace_swap import _prefix
    prefix = _prefix(body, 3, 4)
    return prefix, body[len(prefix):]


@app.function(image=base.image, volumes=base.volumes, gpu='L40S', cpu=4,
              memory=24576, timeout=1200, scaledown_window=2)
def score(source_ids):
    """Score both native traces with both SQL endings at three policy snapshots.

    Each input source ID yields four response combinations per snapshot. Return
    scores only. The crossed combinations are probes, never a sampled group.
    """
    import torch
    from SFT.distillation.grouped_reverse.objective import calibrate, trajectory_log_probability
    from SFT.distillation.sequence_level.train import teacher_prompt
    from SFT.distillation.qwen_off_policy_forward_kl.run import user_text

    base.shared.volume.reload()
    root = Path('/vol/sft')
    identity = base.read(root / 'distillation/grouped_reverse_kl' / LABEL / 'manifest.json')
    _, student, teacher, si, ti, _ = base.load_original(identity['source_identity'])
    stats = base.read(identity['calibration_source'])['statistics']
    cfg = Config(**identity['settings'])
    paths = [root / 'evaluations' / name for name in EVALUATIONS]
    prompts = base.read(paths[0] / 'prompts.json')
    if prompts != base.read(paths[1] / 'prompts.json'):
        raise ValueError('Prompt panels differ')
    panel = base.read(paths[0] / 'fixtures.json')
    cache, probes = {}, []
    for row in panel:
        if row['budget'] == 'zero' or row['source_id'] not in source_ids:
            continue
        i = row['index']
        start = i // 256 * 256
        parts = []
        for path in paths:
            shard = path / f'generations-{start}.json'
            if shard not in cache:
                cache[shard] = base.read(shard)
            output = cache[shard][i-start]
            if output['finish_reason'] != 'stop':
                raise ValueError('Cannot substitute EOS on an unfinished response')
            parts.append(_parts(output['ids'], si.eos_id))
        prompt = prompts[i]
        tp = teacher_prompt(ti.tokenizer, user_text(si.tokenizer, prompt), 'sql')
        for trace, (prefix, _) in enumerate(parts):
            for sql, (_, suffix) in enumerate(parts):
                ids = prefix + suffix
                text = si.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                canonical = ti.canonical(text.encode('utf8'))
                with torch.no_grad():
                    teacher_lp = float(teacher.path_log_prob(tp, canonical, ti.eos_id))
                probes.append((prompt, ids, dict(source_id=row['source_id'], budget=row['budget'],
                              trace=trace, sql=sql, teacher_lp=teacher_lp, prefix_tokens=len(prefix))))
    if len(probes) != 4 * len(source_ids):
        raise ValueError('Expected one reasoning question per source')
    results = []
    for target in (0, 100000, 250000):
        if target:
            checkpoint = root / 'runs' / f'grouped-{LABEL}-screen250k' / f'tokens-{target}.pt'
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            student.model.load_state_dict(state['model'])
            tokens = state['tokens']
            del state
            student.clear()
        else:
            tokens = 0
        with torch.no_grad():
            for prompt, ids, meta in probes:
                lp = float(trajectory_log_probability(student, prompt, ids+[si.eos_id], True, si.eos_id))
                raw = meta['teacher_lp'] - lp
                reward = calibrate(raw, meta['budget'], stats, True, cfg)
                results.append(dict(meta, tokens=tokens, student_lp=lp, raw=raw, reward=reward))
    return results


@app.local_entrypoint()
def run(pairs: str, output: str):
    """Select stable recoveries from the trace-swap CSV and save new scores as JSON."""
    with Path(pairs).open() as stream:
        ids = [int(r['source_id']) for r in csv.DictReader(stream) if r['cohort']=='thinking_loss'
               and r['verdict_0']==r['verdict_1']=='True' and r['sft_kl']=='1']
    if len(set(ids)) != 34 or len(ids) != 34:
        raise ValueError('Expected the 34 previously identified recoveries')
    results = score.remote(ids)
    with Path(output).open('x') as stream:
        json.dump(results, stream, indent=2)
