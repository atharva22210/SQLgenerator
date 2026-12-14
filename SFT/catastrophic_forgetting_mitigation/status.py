"""CPU-only cache checks: avoid spending GPU time to discover completed work."""
import hashlib
import json
from pathlib import Path
import modal
from SFT.sql_finetuning.qwen_sft import train
from .config import BASE, INITIALIZER, experiments

app = modal.App('sqlgen-mitigation-state')


@app.function(image=train.image, volumes={'/vol':train.volume}, memory=4096, timeout=600)
def progress(attempt: str):
    """Read native checkpoint counters without loading weights onto a GPU."""
    import torch
    train.volume.reload()
    path = Path('/vol/sft/runs')/attempt/'latest.pt'
    if not path.exists(): return 0
    state = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if 'sampler' in state and state['sampler'].get('recipe') is None:
        from .sampling import upgrade_first_epoch_state
        upgrade_first_epoch_state(state['sampler'])
        print('Verified first-epoch RNG alignment: saved high-example sequence is unchanged.',flush=True)
    return state['tokens']


@app.function(image=train.image, volumes={'/vol':train.volume}, timeout=600)
def cached(path: str):
    """Return a committed JSON result or None; cache misses never allocate GPUs."""
    train.volume.reload()
    file = Path(path)
    return json.loads(file.read_text()) if file.exists() else None


@app.function(image=train.image, volumes={'/vol':train.volume}, timeout=600)
def prepare_sweep(label: str, reference_label: str = ''):
    """Bind a label to settings, exact source manifests, and original initializer."""
    train.volume.reload()
    out = BASE/label
    out.mkdir(parents=True,exist_ok=True)
    if not Path(INITIALIZER).exists(): raise FileNotFoundError(INITIALIZER)
    plan = dict(label=label, experiments=experiments(), initializer=INITIALIZER,
        sql_manifest_sha256=hashlib.sha256((train.SQL/'manifest.json').read_bytes()).hexdigest(),
        other_manifest_sha256=hashlib.sha256((train.ROOT/'manifest.json').read_bytes()).hexdigest(),
        tracking='offline', seed=42, input_tokens_per_run=8_000_000,
        diagnostics='probe-v1:48_SQL_triplets_16_abstention_pairs_train_only_gradients',
        sampler_recipe='token_deficit_naive_high_order_v1', reference_label=reference_label)
    path = out/'manifest.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError('Existing sweep manifest differs; choose a new label')
    path.write_text(json.dumps(plan,indent=2))
    if reference_label:
        source = BASE/reference_label
        previous = json.loads((source/'manifest.json').read_text())
        for field in ('initializer','sql_manifest_sha256','other_manifest_sha256'):
            if previous[field] != plan[field]:
                raise ValueError('Cannot reuse reference diagnostics from different source data/weights')
        allowed = ('probes.json','readable_prompts.json','forced_sql_prefix','stage1','naive_stage2')
        for name in allowed:
            selected = source/'diagnostics'/name
            files = [selected] if selected.is_file() else sorted(p for p in selected.rglob('*') if p.is_file())
            for old in files:
                new = out/'diagnostics'/old.relative_to(source/'diagnostics')
                new.parent.mkdir(parents=True,exist_ok=True)
                content = old.read_bytes()
                if new.exists() and new.read_bytes()!=content:
                    raise ValueError('Existing reference artifact differs')
                new.write_bytes(content)
    train.volume.commit()
    return plan


@app.function(image=train.image, volumes={'/vol':train.volume}, timeout=600)
def pretraining_pool():
    """Verify the explicitly authorized transferred TRAIN-only pool and its hash."""
    train.volume.reload()
    path = BASE/'pretraining_pool.json'
    meta = json.loads((BASE/'pretraining_pool_provenance.json').read_text())
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest()!=meta['sha256']:
        raise ValueError('Pretraining replay pool checksum differs')
    rows = json.loads(contents)
    if meta['tokenizer_sha256'] != json.loads((train.SQL/'manifest.json').read_text())['tokenizer_sha256']:
        raise ValueError('Pretraining replay tokenizer differs')
    if any(r['split']!='train' or r['labels']!=[-100]+r['input_ids'][1:] for r in rows):
        raise ValueError('Unexpected pretraining split or next-token supervision')
    return dict(pretrain_path=str(path), pretrain_sha256=meta['sha256'])


@app.function(image=train.image, volumes={'/vol':train.volume}, timeout=600)
def generations_complete(name: str):
    """Check all generation shards before dispatching another inference GPU."""
    train.volume.reload()
    root = Path('/vol/sft/evaluations')/name
    if not (root/'vllm-parity.json').exists(): return False
    size = len(json.loads((root/'fixtures.json').read_text()))
    return all((root/f'generations-{start}.json').exists() and
               len(json.loads((root/f'generations-{start}.json').read_text()))==min(256,size-start)
               for start in range(0,size,256))
