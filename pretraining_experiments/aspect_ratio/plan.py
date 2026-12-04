"""Preview the three calibration cases without allocating a Modal worker."""
from dataclasses import asdict, replace
import json
import math

from training.config import TrainConfig
from training.schedules import learning_rate

TOKEN_BUDGET = 32_768_000
PEAK_RATES = (0.005, 0.01, 0.02)
MILESTONES = (100, 200, 400, 600, 800, 1000)
REFERENCE_DIRECTORY = (
    '/vol/checkpoints/pretraining_experiments/data_mixture/'
    'sweep-e8543a457099/sql-doc-40'
)


def calibration_config(peak_lr: float = 0.01) -> TrainConfig:
    """Build one fresh 6x512 run; LR varies while decay and AdamW stay fixed.

    The budget is input tokens, not targets or unique corpus tokens. Keeping
    microbatching and seed identical preserves the sampled document sequence.
    EMA remains observational; final raw SQL loss selects the new reference.
    """
    return TrainConfig(
        mode='masked_pack', sql_fraction=0.4, initialization='depth_scaled',
        initializer_range=0.02, optimizer='muon', peak_lr=peak_lr,
        min_lr=peak_lr / 10, companion_peak_lr=0.0006,
        use_qk_norm=True, weight_decay=0.1, grad_clip=1.0,
        micro_batch_size=4, grad_accum_steps=2, seq_len=4096,
        seed=1, validation_seed=12345, val_batches=128,
        max_steps=1000, warmup_steps=100, lr_schedule='wsd',
        wsd_stable_frac=0.7, wsd_decay_frac=0.2, wsd_decay_type='linear',
        eval_every=200, loss_chunk_size=128, ema_half_life_tokens=1_638_400,
    )


def decay_only_retention(config: TrainConfig) -> float:
    """Return the product of Muon's per-update shrinkage, ignoring gradients.

    This is a diagnostic counterfactual, not the actual trained weight norm.
    Fixed lambda with differing LRs intentionally gives different retention.
    The companion AdamW follows its own identical LR trajectory in every case.
    """
    return math.prod(1 - learning_rate(step, config) * config.weight_decay
                     for step in range(1, config.max_steps + 1))


def experiment_plan() -> list[dict]:
    """Return only calibration runs 1–3; later shape runs are not submitted."""
    return [dict(name=f'calibration-6x512-sql40-lr-{peak:g}',
                 train=asdict(calibration_config(peak)),
                 muon_decay_only_retention=decay_only_retention(calibration_config(peak)))
            for peak in PEAK_RATES]


def reference_config() -> TrainConfig:
    """Historical 40% settings, used to reject an accidental reference change."""
    return replace(calibration_config(), initialization='normal')


if __name__ == '__main__':
    print(json.dumps(experiment_plan(), indent=2))
