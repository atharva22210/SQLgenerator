"""Persistent CPU preparation and a bounded GPU sample audit on Modal."""
from pathlib import Path
import json
import hashlib
import inspect
import modal
from data.prepare_pretrain_data import image as cpu_base

app = modal.App('sqlgen-rl-dataset-preparation')
volume = modal.Volume.from_name('sqlgen-sft-data', environment_name='main')
historical = modal.Volume.from_name('sqlgen-data', environment_name='main')
posttrain = modal.Volume.from_name('post-train-data', environment_name='main')
cache = modal.Volume.from_name('sqlgen-qwen-teacher-cache', environment_name='main')
cpu_image = cpu_base.add_local_python_source('RL', 'data', 'infra', 'training', 'pretraining_experiments')
from pretraining_experiments.qwen_sql_teacher.launch import gpu_image as teacher_gpu_image, mysql_image as teacher_mysql_image
gpu_image = teacher_gpu_image.add_local_python_source('RL')
mysql_image = teacher_mysql_image.add_local_python_source('RL')
ROOT = Path('/vol/rl_data/rl-mysql-20261226-v1')
mounts = {'/vol': volume, '/historical': historical, '/posttrain': posttrain, '/cache': cache}


@app.function(image=cpu_image, volumes=mounts, cpu=4, memory=8192, timeout=7200,
              secrets=[modal.Secret.from_name('huggingface-secret')], scaledown_window=2)
def collect_sources():
    """Durable collection requires no GPU and keeps the original raw bytes."""
    from .sources import collect, save
    volume.reload()
    inventory = {}
    for name, root in [('historical', Path('/historical')), ('posttrain', Path('/posttrain')),
                       ('sft', Path('/vol/sft'))]:
        inventory[name] = [str(p) for p in root.glob('*')] if root.exists() else []
    save(ROOT / 'historical-inventory.json', inventory)
    volume.commit()
    result = collect(ROOT, volume.commit)
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.function(image=cpu_image, volumes=mounts, cpu=4, memory=8192, timeout=7200,
              scaledown_window=2)
def prepare_candidates():
    """Static candidate checks and source-audit sampling, without model judging."""
    from . import pipeline, validation, dedup, sources
    volume.reload()
    identity = dict(source_manifest=sources.digest(ROOT/'sources.json'),
        implementation=hashlib.sha256(''.join(inspect.getsource(m) for m in (pipeline, validation, dedup, sources)).encode()).hexdigest())
    identity_path = ROOT/'preparation-identity.json'
    if (ROOT/'preparation.json').exists() and identity_path.exists() and json.loads(identity_path.read_text())==identity:
        return json.loads((ROOT/'preparation.json').read_text())
    result = pipeline.prepare(ROOT, volume.commit)
    sources.save(identity_path, identity)
    volume.commit()
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.function(image=mysql_image, volumes={'/vol':volume}, cpu=4, memory=8192,
              timeout=7200, scaledown_window=2)
def execute_fixtures():
    """Reuse the project's ephemeral no-network MySQL server, without credentials."""
    from pretraining_experiments.qwen_sql_teacher.execution import mysql_server
    from .execution import execute_selected
    volume.reload()
    with mysql_server() as (admin, reader):
        return execute_selected(ROOT, admin, reader, volume.commit)


@app.function(image=mysql_image, volumes={'/vol':volume}, cpu=2, memory=4096,
              timeout=600, scaledown_window=2)
def execution_smoke():
    """Test the reusable MySQL executor plus one supplied fixture per source."""
    from pretraining_experiments.qwen_sql_teacher.execution import mysql_server, integration_check
    from .execution import execute_reference
    from .sources import rows, save
    volume.reload()
    checked = integration_check()
    selected = {}
    for _, row in rows(ROOT/'audit/examples.jsonl'):
        selected.setdefault(row['source'],row)
    outputs = []
    with mysql_server() as (admin,reader):
        unsupported=dict(mysql_schema='CREATE TABLE t (x INT);',fixture_inserts=['INSERT INTO t VALUES(1)'],
            reference_sql='SELECT x, ROW_NUMBER() OVER (ORDER BY x) AS n FROM t QUALIFY n=1')
        regression=execute_reference(admin,reader,unsupported)
        if regression['execution_status']!='reference_execution_failed':
            raise RuntimeError('Original unsupported syntax was accidentally repaired before MySQL execution')
        for source,row in selected.items():
            result = execute_reference(admin,reader,row)
            outputs.append(dict(source=source,example_id=row['example_id'],**result))
    result = dict(executor_integration=checked,source_fixtures=outputs,original_syntax_regression=regression)
    save(ROOT/'execution/smoke.json',result)
    volume.commit()
    return result


@app.function(image=cpu_image, volumes={'/cache':cache}, cpu=4, memory=8192, timeout=7200)
def cache_judges():
    """Download public pinned weights on CPU before any GPU is allocated."""
    from huggingface_hub import snapshot_download
    from .judge import MODELS
    cache.reload()
    for model, revision in MODELS.values():
        snapshot_download(model, revision=revision, cache_dir='/cache/huggingface/hub',
            allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])
        cache.commit()
    return dict(models=MODELS, cache_ready=True)


def run_judge(role):
    """Shared inference body. Separate GPU functions bound hardware and wall time."""
    import time
    from vllm import LLM
    from .judge import MODELS, SYSTEM, audit, requests_for
    volume.reload()
    cache.reload()
    started = time.monotonic()
    selected = requests_for(ROOT, role)
    summary_path = ROOT/f'audit/{role}-summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        identity = dict(role=role, model=MODELS[role][0], revision=MODELS[role][1],
            instruction_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),
            requests_sha256=hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest())
        if summary.get('identity') == identity:
            return dict(summary, reused=True)
    if not selected:
        from .sources import jsonl
        jsonl(ROOT/f'audit/{role}.jsonl', [])
        volume.commit()
        return dict(cases=0)
    model, revision = MODELS[role]
    llm = LLM(model=model, revision=revision, tokenizer_revision=revision, dtype='bfloat16',
        max_model_len=32768, max_num_seqs=8, max_num_batched_tokens=8192,
        gpu_memory_utilization=.94, tensor_parallel_size=1, trust_remote_code=False,
        enable_prefix_caching=True, enable_chunked_prefill=True, enforce_eager=True,
        generation_config='vllm', seed=42)
    result = audit(ROOT, role, llm, volume.commit, max_seconds=max(60, 3000-(time.monotonic()-started)))
    from .sources import save
    result['gpu_seconds_including_model_load'] = time.monotonic()-started
    result['gpu'] = 'H100' if role=='primary' else 'L40S'
    save(ROOT/f'audit/{role}-summary.json', result)
    volume.commit()
    return result


@app.function(image=gpu_image, volumes={'/vol':volume,'/cache':cache}, gpu='H100',
              cpu=4, memory=65536, timeout=3600, scaledown_window=2, max_containers=1)
def audit_primary():
    return run_judge('primary')


@app.function(image=gpu_image, volumes={'/vol':volume,'/cache':cache}, gpu='L40S',
              cpu=4, memory=49152, timeout=3600, scaledown_window=2, max_containers=1)
def audit_secondary():
    return run_judge('secondary')


@app.function(image=cpu_image, volumes={'/vol':volume}, cpu=2, memory=8192, timeout=1800)
def finalize_dataset():
    from .report import finalize
    volume.reload()
    return finalize(ROOT, volume.commit)


@app.function(image=cpu_image, volumes={'/vol':volume}, cpu=.125, timeout=120)
def pipeline_status(stage, state, error_type=None):
    """Persist a status/error receipt independently of transient client logs."""
    from datetime import datetime, timezone
    from .sources import save
    volume.reload()
    event = dict(stage=stage, state=state, utc=datetime.now(timezone.utc).isoformat(),
                 error_type=error_type, progress_preserved=True)
    save(ROOT/'pipeline-status.json',event)
    with (ROOT/'pipeline-events.jsonl').open('a') as stream:
        stream.write(json.dumps(event)+'\n')
    volume.commit()
    return event


@app.function(image=cpu_image, cpu=.125, timeout=86400)
def prepare_and_audit():
    """Whole workflow executes remotely, surviving a local client disconnect."""
    stages=[('collect_sources',collect_sources),('prepare_candidates',prepare_candidates),
            ('execution_smoke',execution_smoke),('execute_fixtures',execute_fixtures),
            ('cache_judges',cache_judges),('audit_primary',audit_primary),
            ('audit_secondary',audit_secondary),('finalize_dataset',finalize_dataset)]
    current='initializing'
    try:
        report=None
        for current,function in stages:
            pipeline_status.remote(current,'running')
            result=function.remote()
            pipeline_status.remote(current,'completed')
            if current=='finalize_dataset':
                report=result
        pipeline_status.remote('pipeline','prepared_for_review')
        return dict(train=report['train'],validation=report['validation'],source_audits=report['source_audits'],
                    output=str(ROOT),status='prepared_for_review',
                    quality_review_required=report['quality_review_required'],rl_training_started=False)
    except Exception as exc:
        # Provider error strings can contain request metadata. Keep only the
        # exception type and phase in the shareable status receipt.
        pipeline_status.remote(current,'failed',type(exc).__name__)
        raise


@app.function(image=cpu_image, cpu=1, timeout=120,
              secrets=[modal.Secret.from_name('huggingface-secret')])
def check_hf_access():
    """Report account name and permission status. Never return the token."""
    import os
    import requests
    token = os.environ.get('HF_TOKEN')
    headers = {'Authorization': 'Bearer '+token} if token else {}
    who = requests.get('https://huggingface.co/api/whoami-v2', headers=headers, timeout=30)
    account = who.json().get('name') if who.ok else None
    from .sources import HF
    repo, revision, files = HF['dataframer']
    with requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{files[0]}',
                      headers=headers, stream=True, timeout=30) as response:
        return dict(token_configured=bool(token), account=account, download_status=response.status_code,
                    original_split='test')


@app.local_entrypoint()
def collect():
    print(json.dumps(collect_sources.remote(), indent=2))


@app.local_entrypoint()
def prepare():
    print(json.dumps(prepare_candidates.remote(), indent=2))


@app.local_entrypoint()
def access():
    print(json.dumps(check_hf_access.remote(), indent=2))


@app.local_entrypoint()
def run():
    print(json.dumps(prepare_and_audit.remote(), indent=2))


@app.local_entrypoint()
def smoke():
    print(json.dumps(execution_smoke.remote(), indent=2))
