"""Explicit pilot/train/evaluate entry points; importing this module starts no jobs."""
import json
from pathlib import Path
import modal
from . import train,evaluate,pass4
from .config import D2Config,PANEL,BASELINE_EVAL,validate_label
from SFT.sql_finetuning.qwen_sft import export
from SFT.sequential_behavioral_forgetting import inference,judgment

app=modal.App('sqlgen-d2-distillation')
for module in (train,evaluate,pass4,export,inference,judgment):app.include(module.app)


def evaluate_stage(label,identity,target,with_pass4=True):
    """Evaluate the same frozen panel, optionally omitting sampled candidates.

    Greedy-only recovery changes neither the checkpoint nor decoding settings.
    Existing greedy shards remain reusable; missing pass@4 files must not cause
    another GPU allocation when the user requested only greedy measurements.
    """
    config=D2Config(**identity['resolved_settings'])
    def score(name,baseline,tokens):
        if not cached_generation.remote(name,with_pass4):inference.generate.remote(name,with_pass4)
        judgment.judge.remote(name,baseline,tokens,'dkbsingh7-iit-delhi','disabled')
        if with_pass4:
            sampled_name=pass4.flatten_candidates.remote(name)
            judgment.judge.remote(sampled_name,'',tokens,'dkbsingh7-iit-delhi','disabled')
        return evaluate.report.remote(label,name,with_pass4)
    export.prepare.remote(identity['initializer_run'],PANEL,8_000_000,
                          BASELINE_EVAL,config.initializer)
    score(BASELINE_EVAL,'',8_000_000)
    attempt='d2-'+label;name=f'{attempt}-tokens-{target}'
    checkpoint=f'/vol/sft/runs/{attempt}/snapshots/tokens-{target}.pt'
    export.prepare.remote(attempt,PANEL,target,name,checkpoint)
    return score(name,BASELINE_EVAL,target)


@app.function(image=train.image,volumes={'/vol':train.volume},cpu=1,memory=2048,timeout=300)
def cached_generation(name,with_pass4=True):
    """Require only the durable shards needed for the requested evaluation."""
    train.volume.reload();root=Path('/vol/sft/evaluations')/name
    if not (root/'vllm-parity.json').exists():return False
    panel=json.loads((root/'fixtures.json').read_text())
    for start in range(0,len(panel),256):
        p=root/f'generations-{start}.json'
        if not p.exists() or len(json.loads(p.read_text()))!=min(256,len(panel)-start):return False
    if not with_pass4:return True
    if not (root/'pass4-sampling.json').exists():return False
    count=sum(r['kind']=='sql' for r in panel)
    for start in range(0,count,64):
        p=root/f'pass4-generations-{start}.json'
        if not p.exists():return False
        rows=json.loads(p.read_text())
        if len(rows)!=min(64,count-start) or any(len(r['candidates'])!=4 for r in rows):return False
    return True


@app.function(image=train.image,cpu=.125,timeout=86400,max_containers=1)
def evaluate_d2(label,target,settings,with_pass4=True):
    """Durable evaluation-only resume; never reload the 7B training teacher."""
    identity=check_prepared.remote(label,target)
    if identity['requested_settings']!=settings:raise ValueError('Evaluation settings differ')
    return evaluate_stage(label,identity,target,with_pass4)


@app.function(image=train.image,cpu=.125,timeout=86400,max_containers=1)
def screen_d2(label,settings,target):
    """Durable sequential train→initializer eval→D2 eval, stopping at 2M."""
    identity=train.prepare_d2.remote(label,settings)
    trained=train.train.remote(label,identity,target)
    report=evaluate_stage(label,identity,target)
    return dict(training=trained,report=report)


@app.function(image=train.image,volumes={'/vol':train.volume},cpu=1,memory=2048,timeout=300)
def check_prepared(label,target=0):
    """Read a validated recipe without launching teacher downloads or training."""
    train.volume.reload()
    identity=json.loads((Path('/vol/sft/distillation/off_policy_kd')/label/'manifest.json').read_text())
    if target and not (Path('/vol/sft/runs')/('d2-'+label)/'snapshots'/f'tokens-{target}.pt').exists():
        raise FileNotFoundError('Requested D2 snapshot has not been trained')
    if train.digest(identity['resolved_settings']['initializer'])!=identity['initializer_sha256']:
        raise ValueError('Initializer changed since preparation')
    return identity


@app.local_entrypoint()
def run(label: str,mode: str='pilot',target: int=2_000_000,peak_lr: float=.001):
    """Pilot is separate; screen trains then evaluates automatically.

    Modes: prepare (CPU/model cache), pilot (two updates, suffixed identity),
    train (bounded token stop), screen (train plus evaluation),
    evaluate (vLLM + MySQL on a saved checkpoint, including pass@4),
    evaluate-greedy (same greedy protocol, no sampled candidates).
    An explicit evaluate call keeps the 2M decision point visible to the team.
    """
    validate_label(label)
    if mode not in ('prepare','pilot','train','evaluate','evaluate-greedy','screen'):raise ValueError('Unknown mode')
    if target not in (2_000_000,4_000_000,8_000_000):raise ValueError('Use a saved 2M, 4M or 8M stop')
    config=D2Config(peak_lr=peak_lr,companion_peak_lr=peak_lr*.1)
    if mode=='pilot':label+='-pilot'
    if mode=='screen':
        result=screen_d2.remote(label,config.identity(),target)
        collect(label)
    elif mode in ('prepare','pilot','train'):
        identity=train.prepare_d2.remote(label,config.identity())
        if mode=='prepare':result=identity
        else:result=train.train.remote(label,identity,target,2 if mode=='pilot' else 0,mode=='pilot')
    else:
        result=evaluate_d2.remote(label,target,config.identity(),mode!='evaluate-greedy')
        collect(label)
    print(json.dumps(result,indent=2))


def collect(label):
    """Download small measured reports; no raw data or checkpoint weights."""
    validate_label(label)
    prefix=f'sft/distillation/off_policy_kd/{label}/'
    root=Path(__file__).parents[1]/'results'/label
    for entry in train.volume.iterdir('/'+prefix,recursive=True):
        if entry.path.endswith(('.md','.csv','.json')):
            relative=entry.path.removeprefix(prefix);target=root/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(b''.join(train.volume.read_file(entry.path)))
