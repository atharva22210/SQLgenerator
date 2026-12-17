"""Controlled filtered-data run using the historical 95/5 example probabilities."""
import math
import json
from pathlib import Path
import time

import modal
from SFT.sql_finetuning.qwen_sft import train
from SFT.sql_finetuning.token_share import run as shared
from SFT.sql_finetuning.token_share.data import AUDIT

app = modal.App('sqlgen-filtered-high-original-sampler')
app.include(shared.app)
ATTEMPT = 'qwen-filtered-high-original-sampler-8m-20261215-v1'
SMOKE = ATTEMPT+'-smoke'


@app.function(image=train.image, cpu=.125, timeout=21600)
def smoke_check():
    """Check two updates and real W&B charts on an isolated smoke checkpoint.

    The full run starts fresh so its 32K-token batches match the uninterrupted
    historical schedule. A short smoke's final partial batch cannot perturb
    that full-run sequence. Both runs use the same fixed 8M LR schedule.
    """
    train.screen.remote(.003*math.sqrt(2), SMOKE, 65536, 'muon', 32768, 0.,
                        'B', wandb_mode='disabled', high_filter=AUDIT)
    return shared.inspect_and_publish.remote(SMOKE,'smoke')


@app.function(image=train.image, cpu=.125, timeout=43200)
def train_and_evaluate():
    """Train from the original pretrained initializer, then reuse frozen evaluation.

    Preserve the 95/5 task draw, 25% direct SQL draw, independently sampled
    abstention variants, and globally shuffled trace-question traversal. Only
    the high-target membership mask changes relative to historical mixture B.
    """
    wait_for_smoke.remote()
    train.screen.remote(.003*math.sqrt(2), ATTEMPT, train.TOTAL, 'muon', 32768, 0.,
                        'B', wandb_mode='disabled', high_filter=AUDIT)
    training = shared.inspect_and_publish.remote(ATTEMPT,'full')
    evaluation = shared.evaluation.remote(ATTEMPT)
    return dict(training=training,evaluation=evaluation)


@app.function(image=train.image, cpu=.125, timeout=1900, volumes={'/vol':train.volume})
def wait_for_smoke():
    """Provision no GPU until actual smoke chart verification is durable."""
    path = Path('/vol/sft/runs')/SMOKE/'smoke-verification.json'
    for _ in range(60):
        train.volume.reload()
        if path.exists():
            report = json.loads(path.read_text())
            if report['updates'] < 2 or not report['tracking_history_and_chart_tables_verified']:
                raise ValueError('Smoke report is not verified')
            return report['wandb']
        time.sleep(30)
    raise TimeoutError('Smoke verification did not complete; full training was not started')
