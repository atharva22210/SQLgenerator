"""Build the auxiliary abstention bucket on CPU in the selected Modal workspace."""
import json
from pathlib import Path

import modal
from data.prepare_pretrain_data import ROOT, image as cpu_image
from .build import build_dataset, remove_system_messages
from .reasoning import build_reasoning_dataset
from pretraining_experiments.sft_data_analysis.examples import write_sql_previews

app = modal.App('sqlgen-sft-abstention-data')
volume = modal.Volume.from_name('sqlgen-sft-data', environment_name='main')
image = (cpu_image.add_local_dir(ROOT / 'data', '/root/data')
         .add_local_dir(ROOT / 'pretraining_experiments', '/root/pretraining_experiments'))


@app.function(image=image, cpu=4, memory=8192, timeout=1800, scaledown_window=2,
              retries=0, volumes={'/vol': volume})
def prepare(bundle: str, output: str, train_pairs: int, val_pairs: int):
    """Write new train/val Parquets and publish their manifest after audits."""
    result = build_dataset(Path('/vol/sft') / bundle, output, train_pairs, val_pairs)
    volume.commit()
    return result


@app.local_entrypoint()
def main(bundle: str = 'sft-prep-20261206-v1', output: str = 'abstention-v1',
         train_pairs: int = 3000, val_pairs: int = 300, remove_system: bool = False,
         abstention_only: bool = False, add_reasoning: bool = False):
    """Explicit --profile ansh251 --env main selects the destination account."""
    if add_reasoning:
        if remove_system or abstention_only:
            raise ValueError('Choose one dataset operation per invocation')
        call = add_reasoning_variants.spawn(bundle, output)
    else:
        call = (strip_system.spawn(bundle, output, abstention_only) if remove_system or abstention_only else
                prepare.spawn(bundle, output, train_pairs, val_pairs))
    print(json.dumps(dict(call_id=call.object_id, bundle=bundle, output=output)))


@app.function(image=image, cpu=2, memory=4096, timeout=600, scaledown_window=2,
              retries=0, volumes={'/vol': volume})
def strip_system(bundle: str, output: str, abstention_only: bool = False):
    """Remove system roles and optionally controls, retaining historical copies."""
    result = remove_system_messages(Path('/vol/sft') / bundle, output, abstention_only=abstention_only)
    volume.commit()
    return result


@app.function(image=image, cpu=2, memory=4096, timeout=1200, scaledown_window=2,
              retries=0, volumes={'/vol': volume})
def add_reasoning_variants(bundle: str, output: str):
    """Update existing abstentions on CPU and write reviewable SQL examples."""
    base = Path('/vol/sft') / bundle
    result = build_reasoning_dataset(base, output)
    write_sql_previews(base)
    volume.commit()
    return result
