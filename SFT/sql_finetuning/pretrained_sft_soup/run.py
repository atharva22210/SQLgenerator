"""Build one 20/80 weight blend and evaluate it without additional training."""
import hashlib
import json
import os
from pathlib import Path
import time

import modal
from SFT.sql_finetuning.qwen_sft import train, export
from SFT.sql_finetuning.token_share import decode, evaluate
from SFT.catastrophic_forgetting_mitigation.merging import weighted_weights
from training.config import wandb_secret

app = modal.App('sqlgen-pretrained20-sft80')
for stage in (export,decode,evaluate):
    app.include(stage.app)
SFT = 'qwen-filtered-high-original-sampler-8m-20261215-v1'
ATTEMPT = 'qwen-pretrained20-original-sft80-20261215-v1'
PRETRAINED = str(train.INIT)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def blend_checkpoint(pretrained, sft, attempt, recipe):
    """Interpolate aligned native parameters in FP32; return inference-only state.

    Both inputs contain model_config/model dictionaries. They must share exact
    parameter keys, shapes and configuration. Remote preparation also checks
    that SFT descended from this pretrained initializer: equal architecture
    alone does not establish alignment for independently initialized networks.
    tokens preserves the source SFT exposure; the merge adds zero training.
    No optimizer or sampler state is attached to averaged parameters.
    """
    import torch
    if any(not torch.is_floating_point(v) for state in (pretrained,sft) for v in state['model'].values()):
        raise ValueError('Expected floating-point parameters; integer buffers need an explicit policy')
    model = weighted_weights([pretrained,sft],[.2,.8])
    if any(not torch.is_floating_point(v) or not torch.isfinite(v).all() for v in model.values()):
        raise ValueError('Expected finite floating-point blended parameters')
    return dict(model=model, model_config=sft['model_config'], run_id=attempt,
                tokens=sft['tokens'], merge=recipe, inference_only=True)


@app.function(image=train.image,cpu=2,memory=8192,timeout=1800,volumes={'/vol':train.volume})
def prepare_blend():
    """Hash both sources, check ancestry, and atomically publish a new checkpoint."""
    import torch
    train.volume.reload()
    source = Path('/vol/sft/runs')/SFT
    sft_path = source/'latest.pt'
    config = json.loads((source/'config.json').read_text())
    if config['init'] != PRETRAINED:
        raise ValueError('SFT was not initialized from the selected pretrained checkpoint')
    recipe = dict(sources=[PRETRAINED,str(sft_path)],weights=[.2,.8],
                  source_sha256=[digest(PRETRAINED),digest(sft_path)],
                  additional_training_tokens=0, source_sft_run=SFT,
                  source_config_sha256=digest(source/'config.json'))
    directory = Path('/vol/sft/runs')/ATTEMPT
    directory.mkdir(parents=True,exist_ok=True)
    target = directory/'latest.pt'
    if target.exists():
        existing = json.loads((directory/'merge.json').read_text())
        if existing != recipe:
            raise ValueError('Existing blend refers to different source checkpoints')
        manifest = json.loads((directory/'verification.json').read_text())
        if digest(target) != manifest['checkpoint_sha256']:
            raise ValueError('Saved blended checkpoint changed')
        return manifest
    pretrained = torch.load(PRETRAINED,map_location='cpu',weights_only=True,mmap=True)
    sft = torch.load(sft_path,map_location='cpu',weights_only=True,mmap=True)
    state = blend_checkpoint(pretrained,sft,ATTEMPT,recipe)
    temporary = directory/'writing.pt'
    torch.save(state,temporary)
    report = dict(recipe=recipe,checkpoint=str(target),checkpoint_sha256=digest(temporary),
                  source_sft_tokens=sft['tokens'],parameters_checked=len(state['model']),
                  finite_parameters=True,inference_only=True)
    # Publish the checkpoint last: its presence then implies the provenance
    # documents are complete, even if preparation is interrupted and resumed.
    (directory/'merge.json').write_text(json.dumps(recipe,indent=2))
    (directory/'verification.json').write_text(json.dumps(report,indent=2))
    os.replace(temporary,target)
    train.volume.commit()
    return report


@app.function(image=train.image,cpu=.125,timeout=43200)
def run():
    """Evaluate one fixed blend, retaining existing prompts/caps and base results."""
    prepare_blend.remote()
    export.prepare.remote(ATTEMPT,evaluation_name=ATTEMPT)
    decode.generate.remote(ATTEMPT,True)
    smoke = evaluate.score.remote(ATTEMPT,True)
    if smoke['metrics']['all']['sampled_prompts'] != 8:
        raise ValueError('Expected eight completed evaluator smoke prompts')
    decode.generate.remote(ATTEMPT)
    result = evaluate.score.remote(ATTEMPT)
    return publish.remote(result)


@app.function(image=train.image,cpu=2,memory=4096,timeout=1800,
              volumes={'/vol':train.volume},secrets=[wandb_secret])
def publish(report: dict):
    """Compare cached SFT and blended metrics on an explicit weight axis.

    A blend has no learning curve. Plot only two evaluated model weights (.8
    and 1.0); never label inherited SFT losses as training of the blended model.
    Read actual W&B history and chart JSON before marking publication verified.
    """
    import wandb
    from SFT.sql_finetuning.tracking import BASE_URL,ENTITY,PROJECT,verify
    train.volume.reload()
    source = Path('/vol/sft/runs')/SFT
    baseline = json.loads((source/'evaluated-verification.json').read_text())
    for key in ('prompts_sha256','fixtures_sha256','sampled_indices','temperature','top_p','max_new_tokens','seed'):
        if report['config'][key] != baseline['config'][key]:
            raise ValueError('Model comparison changed evaluation setting: '+key)
    directory = Path('/vol/sft/runs')/ATTEMPT
    merge = json.loads((directory/'verification.json').read_text())
    config = dict(merge, baseline_run=SFT, evaluation=report['config'],
                  evaluation_axis='sft_weight', additional_training_tokens=0)
    curves = {}
    with wandb.init(project=PROJECT,entity=ENTITY,name=ATTEMPT,group='weight-merging',
                    settings=wandb.Settings(base_url=BASE_URL),config=config) as tracking:
        tracking.define_metric('sft_weight')
        tracking.define_metric('eval/*',step_metric='sft_weight')
        for weight,result in ((1.,baseline),(.8,report)):
            row = {'sft_weight':weight}
            for budget,metrics in result['metrics'].items():
                for name,value in metrics.items():
                    key = f'eval/sql/{budget}/{name}'
                    row[key] = value
                    if name in ('greedy_accuracy','paired_greedy_accuracy','sampled_pass_at_1','sampled_pass_at_4'):
                        curves.setdefault(key,[]).append([weight,value])
            tracking.log(row)
        for key,points in curves.items():
            table = wandb.Table(columns=['sft_weight',key],data=points)
            tracking.log({'charts/'+key.replace('/','_'):wandb.plot.line(table,'sft_weight',key,title=key)})
        tracking.summary.update(named_summary(report['metrics'],baseline['metrics']))
        run_path,url = tracking.path,tracking.url
    for delay in (0,2,5,10,20,40,60):
        time.sleep(delay)
        try:
            remote = wandb.Api(overrides={'base_url':BASE_URL}).run(run_path)
            verify(remote,curves,step_metric='sft_weight')
            break
        except (RuntimeError,wandb.errors.Error):
            if delay==60:
                raise
    result = dict(report, baseline_metrics=baseline['metrics'],merge=merge,wandb=url,
                  tracking_history_and_chart_tables_verified=True)
    (directory/'evaluated-verification.json').write_text(json.dumps(result,indent=2))
    train.volume.commit()
    return result


def named_summary(blend, baseline):
    """Label both endpoints explicitly; the last history row is the SFT endpoint."""
    return {f'comparison/{label}/{budget}/{key}':value
            for label,metrics in [('blend',blend),('unsouped',baseline)]
            for budget,values in metrics.items() for key,value in values.items()
            if key in ('greedy_accuracy','paired_greedy_accuracy','sampled_pass_at_1','sampled_pass_at_4')}


@app.function(image=train.image,cpu=.125,memory=1024,timeout=2400,volumes={'/vol':train.volume})
def publish_saved():
    """Publish completed cached scores, without allocating a GPU or scoring again."""
    train.volume.reload()
    source = Path('/vol/sft/evaluations')/ATTEMPT/'pass4/summary.json'
    return publish.remote(json.loads(source.read_text()))
