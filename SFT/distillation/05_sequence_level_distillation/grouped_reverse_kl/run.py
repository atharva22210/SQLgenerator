"""Sequential control/KL pilots and the unchanged vLLM/MySQL evaluation."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import inspect
import json
import math
import modal
from SFT.distillation.grouped_reverse import run as base
from SFT.distillation.grouped_reverse.config import Config as BaseConfig
from SFT.distillation.off_policy_kd.config import PANEL, BASELINE_EVAL, validate_label
from .config import Config

app = modal.App('sqlgen-grouped-reverse-sft-reference-kl')
app.include(base.app)
shared, image, volumes = base.shared, base.image, base.volumes
ROOT = Path('/vol/sft/distillation/grouped_reverse_kl')
CONTROL = 'termination-recovery-20261220-v1'
DEFAULT_LABEL = 'termination-recovery-kl002-20261220-v1'


@app.function(image=image, volumes=volumes, cpu=2, memory=4096, timeout=1800)
def prepare_kl(label):
    """Reuse frozen original-SFT calibration, not any learned control weights."""
    from . import objective, trainer
    validate_label(label)
    shared.volume.reload()
    source = base.read(base.ROOT / CONTROL / 'manifest.json')
    calibration_path = base.ROOT / CONTROL / 'calibration/statistics.json'
    calibration = base.read(calibration_path)
    if calibration['identity'] != source or source['settings'] != asdict(BaseConfig()):
        raise ValueError('Control calibration must match the original unchanged SFT protocol')
    if shared.digest(Config().initializer) != source['initializer_sha256']:
        raise ValueError('Original SFT checkpoint changed')
    if source['settings']['initializer'] != Config().initializer:
        raise ValueError('Reference must be the same original SFT initializer')
    identity = dict(settings=asdict(Config()), source_identity=source,
        calibration_sha256=shared.digest(calibration_path), calibration_source=str(calibration_path),
        reference_sha256=source['initializer_sha256'],
        implementation_sha256=hashlib.sha256(''.join(inspect.getsource(m) for m in (objective, trainer)).encode()).hexdigest(),
        kl='Full native-vocabulary student||frozen-original-SFT conditional KL on detached sampled response prefixes; sum per trajectory, mean over eight',
        evaluation='Unchanged frozen vLLM/MySQL panel with greedy and pass@4',
        authorized_stop='25-update pilot plus evaluation; no automatic 250K screen')
    path = ROOT / label / 'manifest.json'
    if path.exists() and base.read(path) != identity:
        raise ValueError('Frozen KL run identity differs; use a new label')
    base.save(path, identity)
    shared.volume.commit()
    return identity


@app.function(image=image, gpu='L40S', volumes=volumes, cpu=4, memory=24576,
              timeout=10800, max_containers=1, scaledown_window=2)
def kl_worker(label, identity, phase):
    """One GPU, original-SFT reference; smoke/pilot independently initialized."""
    import torch
    from model.transformer_35m import Transformer, TransformerConfig
    from SFT.distillation.sequence_level.models import CausalScorer
    from .trainer import train_loop
    if phase not in ('smoke', 'pilot', 'screen250k'):
        raise ValueError('Unknown KL training phase')
    shared.volume.reload()
    if base.read(ROOT / label / 'manifest.json') != identity:
        raise ValueError('Prepared identity mismatch')
    _, student, teacher, sindex, tindex, sampler = base.load_original(identity['source_identity'])
    cfg = Config(**identity['settings'])
    state = torch.load(cfg.initializer, map_location='cpu', weights_only=True, mmap=True)
    ref_model = Transformer(TransformerConfig(**state['model_config']))
    ref_model.load_state_dict(state['model'])
    del state
    ref_model.cuda().eval().requires_grad_(False)
    reference = CausalScorer(ref_model, native=True, context=ref_model.config.max_seq_len)
    frozen = base.read(identity['calibration_source'])
    if shared.digest(identity['calibration_source']) != identity['calibration_sha256']:
        raise ValueError('Frozen calibration changed')
    phase_identity = dict(identity, phase=phase)
    directory = Path('/vol/sft/runs') / f'grouped-{label}-{phase}'
    if phase == 'screen250k':
        from . import screen
        pilot = directory.with_name(f'grouped-{label}-pilot')
        continuation = dict(pilot=dict(identity, phase='pilot'), budget=250_000,
                            screen_sha256=hashlib.sha256(inspect.getsource(screen).encode()).hexdigest())
        return screen.continue_pilot(pilot, directory, continuation, cfg, frozen['statistics'],
                                     student, teacher, reference, sindex, tindex, sampler, shared.volume.commit)
    return train_loop(directory, phase_identity, cfg, frozen['statistics'], student,
                      teacher, reference, sindex, tindex, sampler,
                      2 if phase == 'smoke' else 25, shared.volume.commit)


@app.function(image=image, volumes=volumes, cpu=1, memory=4096, timeout=300)
def kl_smoke_gate(label, base_gate):
    """Additional KL/frozen-reference checks; no inference of SQL quality."""
    shared.volume.reload()
    path = Path('/vol/sft/runs') / f'grouped-{label}-smoke/history.jsonl'
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    checks = dict(base_gate['checks'])
    checks.update(
        finite_kl=all(math.isfinite(r[k]) for r in rows for k in
                      ('loss_reference_kl', 'reference_kl_per_token', 'weighted_kl_gradient_norm', 'policy_and_failure_gradient_norm')),
        nonnegative_kl=all(r['loss_reference_kl'] >= -1e-4 for r in rows),
        original_sft_initial_kl_zero=abs(rows[0]['loss_reference_kl']) < 1e-4,
        frozen_models=all(r['frozen_models_gradient_free'] for r in rows))
    result = dict(checks=checks, passed=all(checks.values()),
                  limitation='Seven TRAIN probes establish numerical/behavior checks, not SQL execution gains')
    base.save(ROOT / label / 'smoke-gate.json', result)
    shared.volume.commit()
    return result


def evaluate(attempt, pilot):
    """Use exactly the existing export, parity, greedy, sampled and fixture judge."""
    name = f"{attempt}-tokens-{pilot['source_input_tokens']}"
    base.export.prepare.remote(attempt, PANEL, pilot['source_input_tokens'], name, pilot['checkpoint'])
    if not base.cached_outputs.remote(name, True):
        base.inference.generate.remote(name, True)
    base.judgment.judge.remote(name, BASELINE_EVAL, pilot['source_input_tokens'], wandb_mode='disabled')
    sampled = base.pass4.flatten_candidates.remote(name)
    base.judgment.judge.remote(sampled, stage_tokens=pilot['source_input_tokens'], wandb_mode='disabled')
    return name


@app.function(image=image, volumes=volumes, cpu=1, memory=4096, timeout=300)
def kl_report(label, control_eval, kl_eval):
    """Store paired results and actual training diagnostics alongside this experiment."""
    from SFT.distillation.sequence_level.report import write_report
    shared.volume.reload()
    evaluations = Path('/vol/sft/evaluations')
    destination = ROOT / label / 'results'
    control = write_report(evaluations / control_eval, evaluations / BASELINE_EVAL, destination / 'control')
    kl = write_report(evaluations / kl_eval, evaluations / BASELINE_EVAL, destination / 'kl')
    def history(which):
        path = Path('/vol/sft/runs') / f'grouped-{which}-pilot/history.jsonl'
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    result = dict(control=control, kl=kl, control_history=history(CONTROL), kl_history=history(label),
                  next_step='Report and review before any 250K screen; no automatic continuation')
    base.save(destination / 'comparison.json', result)
    shared.volume.commit()
    return result


@app.function(image=image, cpu=.125, timeout=86400)
def kl_pipeline(label):
    """Finish paused control then fresh KL pilots; evaluate both; stop for review."""
    source = base.prepare_grouped.remote(CONTROL)
    control_smoke = base.grouped_worker.remote(CONTROL, source, 'smoke')
    control_gate = base.smoke_gate.remote(CONTROL)
    if not control_gate['passed']:
        return dict(control_smoke=control_smoke, gate=control_gate, stopped=True)
    control_pilot = base.grouped_worker.remote(CONTROL, source, 'pilot')
    identity = prepare_kl.remote(label)
    smoke = kl_worker.remote(label, identity, 'smoke')
    gate = kl_smoke_gate.remote(label, base.smoke_gate.remote(label))
    if not gate['passed']:
        return dict(control=control_pilot, smoke=smoke, gate=gate, pilot='not launched')
    pilot = kl_worker.remote(label, identity, 'pilot')
    # The original paired initializer outputs are reusable across both variants.
    base.export.prepare.remote('qwen-filtered-high-token-share-8m-20261215-v1', PANEL,
                               8_000_000, BASELINE_EVAL, Config().initializer)
    if not base.cached_outputs.remote(BASELINE_EVAL, False):
        base.inference.generate.remote(BASELINE_EVAL, False)
    base.judgment.judge.remote(BASELINE_EVAL, wandb_mode='disabled')
    control_eval = evaluate(f'grouped-{CONTROL}-pilot', control_pilot)
    kl_eval = evaluate(f'grouped-{label}-pilot', pilot)
    return kl_report.remote(label, control_eval, kl_eval)


@app.local_entrypoint()
def run(label: str = DEFAULT_LABEL):
    validate_label(label)
    print(json.dumps(kl_pipeline.remote(label), indent=2))


@app.local_entrypoint()
def submit_screen():
    """Validate the frozen manifest before dispatching only the KL continuation."""
    identity = prepare_kl.remote(DEFAULT_LABEL)
    call = kl_worker.spawn(DEFAULT_LABEL, identity, 'screen250k')
    print(f'KL 250K training call {call.object_id}', flush=True)


@app.function(image=image, cpu=.125, timeout=43200)
def score_screen():
    """Evaluate the immutable 250K milestone. Its last full group ended at 250,978."""
    attempt = f'grouped-{DEFAULT_LABEL}-screen250k'
    checkpoint = f'/vol/sft/runs/{attempt}/tokens-250000.pt'
    return evaluate(attempt, dict(source_input_tokens=250_978, checkpoint=checkpoint))


@app.local_entrypoint()
def evaluate_screen():
    """Run only the final checkpoint through the existing frozen MySQL panel."""
    print(score_screen.remote())
