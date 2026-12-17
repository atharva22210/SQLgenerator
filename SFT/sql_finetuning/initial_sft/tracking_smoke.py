"""Verify W&B plotting on Modal CPU using explicitly labeled fixture values."""
import modal

from training.config import image, wandb_secret

app = modal.App('sqlgen-sft-tracking-smoke')


@app.function(image=image, secrets=[wandb_secret], timeout=300)
def check(run_id=""):
    """Exercise sparse validation, per-budget denominators and uploaded charts."""
    from SFT.sql_finetuning.tracking import evaluation_metrics, publish

    rows = [dict(kind='sql', budget='low', length_adherent=True, correct=False),
            dict(kind='sql', budget='low', length_adherent=False, correct=True)]
    history = [
        {'non_padding_tokens': 32, 'train/loss': 1.5, 'train/lr': 0.0001},
        {'non_padding_tokens': 64, 'train/loss': 1.4, 'train/lr': 0.00005,
         'val/loss': 1.6, **evaluation_metrics(rows)},
    ]
    if run_id:
        import wandb
        from SFT.sql_finetuning.tracking import BASE_URL, ENTITY, PROJECT, series_from_history, verify
        run = wandb.Api(overrides={'base_url': BASE_URL}).run(f'{ENTITY}/{PROJECT}/{run_id}')
        verify(run, series_from_history(history))
        return run.url
    return publish(history, 'tracking-smoke-synthetic-fixture')


@app.local_entrypoint()
def main(run_id: str = ""):
    print(check.remote(run_id))
