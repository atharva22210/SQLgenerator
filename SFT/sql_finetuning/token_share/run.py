"""Bounded smoke, durable token accounting and an 8M-token shared-trainer run."""
import json
import math
from pathlib import Path

import modal
from SFT.sql_finetuning.qwen_sft import train
from training.config import wandb_secret
from .data import AUDIT
from . import evaluate, decode
from SFT.sql_finetuning.qwen_sft import export

app = modal.App('sqlgen-filtered-high-token-mixture')
app.include(train.app)
app.include(export.app)
app.include(evaluate.app)
app.include(decode.app)
SETTINGS = dict(audit_summary=AUDIT, sql_fraction=.95, zero_sql_fraction=.25)
ATTEMPT = 'qwen-filtered-high-token-share-8m-20261215-v1'


@app.function(image=train.image, cpu=2, memory=4096, timeout=1800,
              volumes={'/vol':train.volume}, secrets=[wandb_secret])
def inspect_and_publish(attempt: str, label: str):
    """Read real checkpoint/history, verify exposure, then upload and read charts.

    Publishing uses durable JSONL metrics rather than assuming configured
    logging means a graph exists. The shared publisher reads back W&B history
    and the actual chart-table JSON and verifies the token-axis values.
    """
    import torch
    from SFT.sql_finetuning.tracking import publish
    train.volume.reload()
    directory = Path('/vol/sft/runs')/attempt
    state = torch.load(directory/'latest.pt', weights_only=True, map_location='cpu', mmap=True)
    history = [json.loads(line) for line in (directory/'history.jsonl').read_text().splitlines()]
    if 'token_sampler' in state:
        sampler = state['token_sampler']
    else:
        counts = state['example_exposure']
        sampler = dict(tokens={k:v['input_tokens'] for k,v in counts.items()},
                       examples={k:v['examples'] for k,v in counts.items()},
                       supervised={k:v['supervised_tokens'] for k,v in counts.items()})
    if sum(sampler['tokens'].values()) != state['tokens'] or history[-1]['non_padding_tokens'] != state['tokens']:
        raise ValueError('Sampler, history and checkpoint token counters diverged')
    if any(not math.isfinite(row['train/loss']) for row in history):
        raise ValueError('Nonfinite observed loss')
    config = json.loads((directory/'config.json').read_text())
    url = publish(history, attempt+'-'+label, group='data-mixture-and-size', config=config)
    report = dict(checkpoint=str(directory/'latest.pt'), tokens=state['tokens'], updates=state['update'],
                  wandb=url, sampler_tokens=sampler['tokens'], sampler_examples=sampler['examples'],
                  sampler_supervised=sampler['supervised'], config=config,
                  last_metrics=history[-1], tracking_history_and_chart_tables_verified=True)
    (directory/(label+'-verification.json')).write_text(json.dumps(report,indent=2))
    train.volume.commit()
    return report


@app.function(image=train.image, cpu=.125, timeout=21600)
def smoke(attempt: str = ATTEMPT):
    """Accumulate two real updates on the final schedule, checking fit and plots."""
    train.screen.remote(.003*math.sqrt(2), attempt, 65536, 'muon', 32768, 0.,
                        'B', token_mixture=SETTINGS, wandb_mode='disabled')
    return inspect_and_publish.remote(attempt, 'smoke')


@app.function(image=train.image, cpu=.125, timeout=21600)
def full(attempt: str = ATTEMPT):
    """Continue only a verified smoke run; retain its exact sampler/optimizer state."""
    # The orchestrator has no volume mount; the verification gate runs in a
    # small mounted function before a GPU is provisioned.
    require_smoke.remote(attempt)
    train.screen.remote(.003*math.sqrt(2), attempt, train.TOTAL, 'muon', 32768, 0.,
                        'B', token_mixture=SETTINGS, wandb_mode='disabled')
    return inspect_and_publish.remote(attempt, 'full')


@app.function(image=train.image, cpu=.125, timeout=60, volumes={'/vol':train.volume})
def require_smoke(attempt: str):
    train.volume.reload()
    report = json.loads((Path('/vol/sft/runs')/attempt/'smoke-verification.json').read_text())
    if not report['tracking_history_and_chart_tables_verified'] or report['updates'] < 2:
        raise ValueError('Complete the bounded smoke and chart verification first')


@app.function(image=train.image, cpu=.125, timeout=21600)
def evaluation(attempt: str = ATTEMPT):
    """Export the completed model, smoke the evaluator, then run frozen panels."""
    export.prepare.remote(attempt, evaluation_name=attempt)
    decode.generate.remote(attempt, True)
    smoke_result = evaluate.score.remote(attempt, True)
    if smoke_result['metrics']['all']['sampled_prompts'] != 8:
        raise ValueError('Expected eight complete evaluation smoke prompts')
    decode.generate.remote(attempt)
    result = evaluate.score.remote(attempt)
    publish_evaluation.remote(attempt, result)
    return result


@app.function(image=train.image, cpu=.125, timeout=21600)
def matched_baseline():
    """Use the same inference engine for baseline greedy accuracy, with parity.

    The archived baseline used Transformers rather than vLLM. Re-generating its
    greedy answers removes that extra numerical/runtime variable from the model
    comparison. No new baseline training or sampled pass@4 run is performed.
    """
    decode.generate.remote(ATTEMPT, baseline=True)
    return evaluate.score.remote(ATTEMPT, matched_baseline=True)


@app.function(image=train.image, cpu=.125, timeout=21600)
def resume_scoring(attempt: str = ATTEMPT):
    """Resume saved score batches and publish metrics without any GPU allocation."""
    report = evaluate.score.remote(attempt)
    publish_evaluation.remote(attempt, report)
    return report


@app.function(image=train.image, cpu=2, memory=4096, timeout=1800,
              volumes={'/vol':train.volume}, secrets=[wandb_secret])
def publish_evaluation(attempt: str, report: dict):
    """Add evaluated metrics to the actual final token step and verify charts."""
    from SFT.sql_finetuning.tracking import publish
    train.volume.reload()
    directory = Path('/vol/sft/runs')/attempt
    history = [json.loads(line) for line in (directory/'history.jsonl').read_text().splitlines()]
    for budget, metrics in report['metrics'].items():
        for key, value in metrics.items():
            history[-1][f'val/sql/{budget}/{key}'] = value
    config = json.loads((directory/'config.json').read_text())
    config['evaluation'] = report['config']
    url = publish(history, attempt+'-evaluated', group='data-mixture-and-size', config=config)
    result = dict(report, wandb=url)
    (directory/'evaluated-verification.json').write_text(json.dumps(result,indent=2))
    train.volume.commit()
    return url
