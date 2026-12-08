"""Fixed controls for the mixture comparison; no remote work on import."""
from dataclasses import asdict, replace
import json

from training.config import TrainConfig


TOKEN_BUDGET = 32_768_000
MILESTONES = (100, 200, 400, 600, 800, 1000)
SQL_DOCUMENT_PROBABILITIES = (0.25, 0.40, 0.50)
WINNER_DIRECTORY = (
    '/vol/checkpoints/pretraining_experiments/muon_qk_decay_ema/'
    'sweep-4d990b7e0456/qk-1-decay-0.1'
)


def baseline_config() -> TrainConfig:
    """Return the recorded winner's controls for fresh seed-1 initialization.

    Each update consumes 4 rows × 4096 input tokens × 2 microbatches.
    EMA stays observational at its previous half-life, so changing mixture
    does not also change the evaluation procedure. Selection uses raw loss.
    The launcher must verify these settings against the saved winning run
    and use its dataset identity before allocating a training worker.
    """
    return TrainConfig(
        mode='masked_pack', optimizer='muon', peak_lr=0.01, min_lr=0.001,
        companion_peak_lr=0.0006, use_qk_norm=True, weight_decay=0.1,
        ema_half_life_tokens=1_638_400, grad_clip=1.0,
        micro_batch_size=4, grad_accum_steps=2, seq_len=4096,
        seed=1, validation_seed=12345, val_batches=128,
        max_steps=1000, warmup_steps=100, lr_schedule='wsd',
        wsd_stable_frac=0.7, wsd_decay_frac=0.2, wsd_decay_type='linear',
        eval_every=200, loss_chunk_size=128,
    )


def experiment_plan() -> list[dict]:
    """Return three fresh-run configs differing only in SQL document probability.

    SQL token share is an observed outcome, not a quota. For example, longer
    SQL documents can occupy more than half the tokens at probability 0.5.
    """
    return [dict(name=f'sql-doc-{round(100 * probability)}',
                 train=asdict(replace(baseline_config(), sql_fraction=probability)))
            for probability in SQL_DOCUMENT_PROBABILITIES]


if __name__ == '__main__':
    print(json.dumps(experiment_plan(), indent=2))
