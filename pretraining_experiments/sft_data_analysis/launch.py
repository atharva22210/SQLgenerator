"""Download chat data and verify the SFT bundle in the explicitly selected workspace."""
import json
import os
from pathlib import Path

import modal

from data.prepare_pretrain_data import ROOT, image as cpu_image
from .chat import analyze_chat, digest, download_chat
from .split import build_splits
from .domain_split import build_domain_split

app = modal.App('sqlgen-sft-data-analysis')
volume = modal.Volume.from_name('sqlgen-sft-data', environment_name='main')
image = (cpu_image.add_local_dir(ROOT / 'data', '/root/data')
         .add_local_dir(ROOT / 'pretraining_experiments', '/root/pretraining_experiments'))


@app.function(image=image, cpu=4, memory=8192,
              timeout=3600, retries=0, scaledown_window=2, volumes={'/vol': volume})
def prepare(bundle_name: str):
    """Use one CPU worker; verify uploaded SQL sources and fetch pinned chat shards."""
    os.environ['RAYON_NUM_THREADS'] = '4'
    root = Path('/vol/sft') / bundle_name
    source = json.loads((root / 'source-manifest.json').read_text())
    if source['workspace'] != 'ansh251' or source['volume'] != 'sqlgen-sft-data':
        raise ValueError('Unexpected destination manifest')
    for relative, expected in source['files'].items():
        path = root / relative
        if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError(f'Uploaded source differs: {relative}')
    chat = download_chat(root)
    volume.commit()  # Retain downloaded sources even if later analysis fails.
    stats = analyze_chat(root, chat)
    checks = dict(workspace='ansh251', environment='main', volume='sqlgen-sft-data',
                  bundle=bundle_name, source_files_verified=True, chat_files_verified=True,
                  chat_rows={s: r['rows'] for s, r in stats['splits'].items()},
                  thresholds_finalized=False, training_submitted=False)
    if (root / 'analysis/sql/sql-statistics.json').is_file():
        sql = json.loads((root / 'analysis/sql/sql-statistics.json').read_text())
        checks['sql_rows'] = sql['counters']['rows']
        checks['sql_tokenizer_sha256'] = sql['tokenizer_sha256']
    (root / 'bundle-verification.json').write_text(json.dumps(checks, indent=2))
    volume.commit()
    return checks


@app.local_entrypoint()
def main(bundle: str = 'sft-prep-20261206-v1', split: bool = False,
         output_name: str = '', domain_holdout: bool = False, tokenize: bool = False):
    """Use --domain-holdout for SQL-only domain separation, retaining saved chat."""
    if sum((split, domain_holdout, tokenize)) > 1:
        raise ValueError('Choose one preparation operation')
    output_name = output_name or ('splits-domain-v2' if domain_holdout else 'splits-v1')
    if tokenize:
        call = finalize_tokens.spawn(bundle)
    elif domain_holdout:
        call = finalize_domains.spawn(bundle, output_name)
    else:
        call = finalize_splits.spawn(bundle, output_name) if split else prepare.spawn(bundle)
    print(json.dumps({'bundle': bundle, 'call_id': call.object_id,
                      'path': '/vol/sft/' + bundle}, indent=2))


@app.function(image=image, cpu=4, memory=8192,
              timeout=3600, retries=0, scaledown_window=2, volumes={'/vol': volume})
def finalize_splits(bundle_name: str, output_name: str):
    """Materialize grouped train/val buckets on the new workspace, without training."""
    root = Path('/vol/sft') / bundle_name
    report = build_splits(root, output_name)
    volume.commit()
    return report


@app.function(image=image, cpu=4, memory=8192,
              timeout=1800, retries=0, scaledown_window=2, volumes={'/vol': volume})
def finalize_domains(bundle_name: str, output_name: str):
    """Reuse the existing family audit and chat files; write a new SQL holdout."""
    report = build_domain_split(Path('/vol/sft') / bundle_name, output_name)
    volume.commit()
    return report


@app.function(image=image, cpu=4, memory=8192,
              timeout=21600, retries=0, scaledown_window=2, volumes={'/vol': volume})
def finalize_tokens(bundle_name: str):
    """Produce all final SFT IDs/labels on CPU with resumable shard checkpoints."""
    from .tokenize import build_tokenized_dataset
    os.environ['RAYON_NUM_THREADS'] = '4'
    return build_tokenized_dataset(Path('/vol/sft') / bundle_name, checkpoint=volume.commit)
