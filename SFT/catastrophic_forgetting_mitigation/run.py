"""Sequential approved sweep with immutable checkpoints and automatic reports."""
import json
import re
from pathlib import Path
import modal
from SFT.sql_finetuning.qwen_sft import train, export
from SFT.sequential_behavioral_forgetting import inference, judgment
from . import diagnostics, probes, status, merging, report
from .config import (BASE, TOTAL, STAGE1, NAIVE, INITIALIZER, PANEL, STAGE1_EVAL,
                     NAIVE_EVAL, experiments, attempt)

app = modal.App('sqlgen-catastrophic-forgetting-mitigation')
for module in (train,export,inference,judgment,diagnostics,status,merging,report):
    app.include(module.app)


def balance(result):
    """Transparent finalist selection: harmonic mean of acquisition and retention."""
    a,b = result['high_strict_success'],result['old_strict_retention']
    return (2*a*b/(a+b) if a+b else 0.,a)


@app.function(image=train.image,cpu=.125,timeout=86400,max_containers=1)
def sweep(label: str, reference_label: str = ''):
    """Run all nine independent arms, five blends and finalist trajectories.

    Every GPU call blocks before the next starts. CPU cache checks reuse saved
    results before allocating GPUs. Failures preserve checkpoints/generations;
    rerunning the same label resumes the frozen settings rather than training
    another copy. Metrics/reporting are local to the Modal volume, without W&B.
    """
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]*',label): raise ValueError('Unsafe run label')
    status.prepare_sweep.remote(label,reference_label)
    probes.prepare_probes.remote(label)
    pretrain = status.pretraining_pool.remote()
    forced_panel = str(BASE/label/'diagnostics/forced_sql_prefix')
    def diagnose(name,checkpoint):
        existing = status.cached.remote(str(BASE/label/'diagnostics'/name/'results.json'))
        if existing is None: diagnostics.measure.remote(checkpoint,label,name)
    def evaluate(run_id,name,panel=PANEL,minimum=TOTAL,checkpoint=''):
        out = Path('/vol/sft/evaluations')/name
        if status.cached.remote(str(out/'results.json')) is None:
            export.prepare.remote(run_id,str(panel),minimum,name,checkpoint)
            if not status.generations_complete.remote(name): inference.generate.remote(name)
            judgment.judge.remote(name,STAGE1_EVAL if str(panel)==PANEL else '',minimum,
                                  'dkbsingh7-iit-delhi','offline')
        return name
    def finish(name,run_id,evaluation_name,settings,checkpoint='',minimum=TOTAL):
        checkpoint = checkpoint or f'/vol/sft/runs/{run_id}/latest.pt'
        diagnose(name,checkpoint)
        # Main execution results remain reviewable even if an auxiliary
        # counterfactual probe later stops on an inference validation check.
        report.update.remote(label,name,evaluation_name,settings)
        evaluate(run_id,evaluation_name+'-forced-sql',forced_panel,minimum,checkpoint)
        return report.update.remote(label,name,evaluation_name,settings)
    for name,run_id,evaluation_name in [('stage1',STAGE1,STAGE1_EVAL),('naive_stage2',NAIVE,NAIVE_EVAL)]:
        finish(name,run_id,evaluation_name,dict(family='reference',run_id=run_id))
    results = {}
    for original in experiments():
        spec = dict(original)
        if spec['pretrain']: spec.update(pretrain)
        run_id = attempt(label,spec)
        if status.progress.remote(run_id)<TOTAL:
            train.screen.remote(spec['lr'],run_id,TOTAL,spec['optimizer'],32768,0.,'A',
                'stage2_high_thinking',INITIALIZER,'','offline',spec)
        evaluation_name = run_id+'-tokens-8000000'
        evaluate(run_id,evaluation_name)
        results[spec['name']] = finish(spec['name'],run_id,evaluation_name,spec)
    stage2_path = f'/vol/sft/runs/{NAIVE}/latest.pt'
    candidates = [dict(name='merge_stage2_'+str(alpha).replace('.','p'),
                       sources=[INITIALIZER,stage2_path],weights=[1-alpha,alpha]) for alpha in (.3,.5,.7)]
    candidates.append(dict(name='wiseft_pretrained20',sources=[str(train.INIT),stage2_path],weights=[.2,.8]))
    compatible = sorted([r for name,r in results.items() if name.startswith('lora_all_r16_lr')],key=balance,reverse=True)[:2]
    candidates.append(dict(name='soup_best_two_lora',
        sources=[f"/vol/sft/runs/mitigation-{label}-{r['name']}/latest.pt" for r in compatible],weights=[.5,.5]))
    for recipe in candidates:
        run_id = f"mitigation-{label}-{recipe['name']}"
        merging.merge.remote(run_id,recipe['sources'],recipe['weights'])
        evaluation_name = run_id+'-tokens-8000000'
        evaluate(run_id,evaluation_name)
        results[recipe['name']] = finish(recipe['name'],run_id,evaluation_name,dict(family='weight_merging',**recipe))
    # All earlier weights were saved before final selection. Do not relabel
    # an 8M checkpoint as 2M/4M or repeat training to reconstruct snapshots.
    for family in ('replay','adapter'):
        eligible = [r for r in results.values() if r['settings']['family']==family]
        best = max(eligible,key=balance)
        run_id = f"mitigation-{label}-{best['name']}"
        for tokens in (2_000_000,4_000_000):
            checkpoint = f'/vol/sft/runs/{run_id}/snapshots/tokens-{tokens}.pt'
            name = f"{best['name']}-{tokens//1000000}m"
            evaluation_name = f'{run_id}-tokens-{tokens}'
            evaluate(run_id,evaluation_name,minimum=tokens,checkpoint=checkpoint)
            finish(name,run_id,evaluation_name,dict(best['settings'],evaluation_tokens=tokens),checkpoint,tokens)
    return dict(label=label,training_arms=9,weight_blends=5,finalist_trajectory_evaluations=4,
                results=str(BASE/label),complete=True)


@app.local_entrypoint()
def run(label: str, reference_label: str = ''):
    """Launch one durable remote coordinator, then collect small review artifacts."""
    result = sweep.remote(label,reference_label)
    collect(label)
    print(json.dumps(result,indent=2))


def collect(label):
    """Copy reports/summary data to VS Code; raw contexts and training tokens stay remote."""
    destination = Path(__file__).parent/'results'/label
    prefix = f'sft/catastrophic_forgetting_mitigation/{label}/'
    for entry in train.volume.iterdir('/'+prefix,recursive=True):
        relative = entry.path.removeprefix(prefix)
        if relative.startswith(('records/','diagnostics/')) or '/' not in relative:
            if not relative.endswith(('.json','.md','.csv','.svg','.png')) or relative.endswith(('probes.json','cases.json','fixtures.json','prompts.json')):
                continue
            target = destination/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(b''.join(train.volume.read_file(entry.path)))
