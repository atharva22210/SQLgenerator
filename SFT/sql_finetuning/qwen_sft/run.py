"""Run the two matched Qwen mixture arms and score the frozen evaluation panel."""
import math

import modal

from SFT.sql_finetuning.qwen_sft import train, export, generate, score

app = modal.App('sqlgen-qwen-mixtures-a-c')
for stage in (train, export, generate, score):
    app.include(stage.app)


@app.function(image=train.image, cpu=.125, timeout=21600)
def run_arm(arm: str, run_label: str):
    """Train one mixture and evaluate after the 8M checkpoint is committed."""
    attempt = f'qwen-mixture-{arm}-zero-8m-{run_label}'
    train.screen.remote(.003 * math.sqrt(2), attempt, train.TOTAL,
                                'muon', 32768, 0., arm)
    export.prepare.remote(attempt)
    generate.generate.remote(attempt)
    scores = score.judge.remote(attempt)
    print(f'Mixture {arm}: {scores}', flush=True)
    return scores


@app.function(image=train.image, cpu=.125, timeout=21600)
def run(run_label: str, arms: str = "AC"):
    """Run both arms in one detached app with independent checkpoints."""
    import re

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", run_label):
        raise ValueError("Use a run label containing lowercase letters, digits and hyphens")
    if not arms or len(set(arms)) != len(arms) or set(arms) - set("ABC"):
        raise ValueError("Select each of A, B and C at most once")
    return dict(zip(arms, run_arm.starmap((arm, run_label) for arm in arms), strict=True))


@app.function(image=train.image, cpu=.125, timeout=21600)
def pretrained():
    """Score the original initializer with the same prompts and MySQL judge."""
    attempt = "qwen-pretrained-val-576-v1"
    export.prepare.remote(attempt, pretrained=True)
    try:
        generate.generate_vllm.remote(attempt)
    except Exception as exc:
        print(f"vLLM failed, using cached Transformers: {exc}", flush=True)
        generate.generate.remote(attempt)
    return score.judge.remote(attempt)
