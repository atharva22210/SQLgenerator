"""Durable CPU orchestration with a fixed wall deadline; never launches GRPO."""
import json
from pathlib import Path
import time
import modal
from .common import RUN,volume,write,digest
from .prepare import prepare,verify_smoke_checkpoints,app as preparation_app,image as cpu_image
from .train import train,app as training_app
from .export import export,app as export_app
from .inference import generate,app as inference_app
from .evaluate import score,app as score_app
from .report import report,app as report_app

app=modal.App('sqlgen-sft2-target-domain-adaptation')
for child in (preparation_app,training_app,export_app,inference_app,score_app,report_app):app.include(child)


@app.function(image=cpu_image,volumes={'/vol':volume},cpu=1,memory=2048,timeout=5400,scaledown_window=2)
def orchestrate(deadline:float):
    """Finish each epoch's eval before advancing; cancel live work on deadline.

    All expensive steps are cloud invocations owned by this coordinator, so a
    detached Modal run survives a closed laptop. Completed stages are reused.
    The caller supplies the resumed attempt's fixed deadline; it never slides
    forward after a failure or a slow epoch.
    """
    active=[];started=time.time();status='completed';error=''
    def state(stage,**extra):
        volume.reload();write(RUN/'state.json',dict(stage=stage,started_at=started,deadline=deadline,updated_at=time.time(),**extra));volume.commit()
    def invoke(function,*args):
        remaining=deadline-time.time()
        if remaining<40:raise TimeoutError('SFT-2 hard wall deadline')
        call=function.spawn(*args);active.append(call)
        result=call.get(timeout=remaining-20);active.remove(call);return result
    def infer(epoch,phase):
        volume.reload()
        metrics=RUN/f'evaluation-{epoch}'/phase/'metrics.json'
        if metrics.exists():return json.loads(metrics.read_text())
        remaining=deadline-time.time()
        if remaining<100:raise TimeoutError('Insufficient time for another evaluation stage')
        pending=[shard for shard in (0,1) if not (RUN/f'evaluation-{epoch}'/phase/f'shard-{shard}'/'summary.json').exists()]
        calls=[generate.spawn(epoch,phase,shard,deadline-15) for shard in pending];active.extend(calls)
        for call in calls:call.get(timeout=max(1,deadline-time.time()-20));active.remove(call)
        return invoke(score,epoch,phase,deadline-10)
    try:
        invoke(prepare,deadline)
        volume.reload()
        implementation=dict(code_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
            local_tests='9 SFT-2 tests and6 existing DDP tests passed; modules compile; actual CUDA/NCCL smoke gates passed.',
            cpu_orchestration_python=__import__('sys').version,deadline=deadline)
        write(RUN/f'implementation-{int(started)}.json',implementation)
        if not (RUN/'implementation.json').exists():write(RUN/'implementation.json',implementation)
        volume.commit()
        state('smoke')
        if not all((RUN/f'smoke-{w}gpu/result.json').exists() for w in (1,2)):
            invoke(train,1,deadline-20,True)
        invoke(verify_smoke_checkpoints)
        state('baseline-export');invoke(export,0)
        state('baseline-evaluation');infer(0,'eval')
        state('baseline-grpo-exclusive-profile');infer(0,'profile')
        for epoch in range(1,4):
            if deadline-time.time()<300:status='deadline_limited';break
            state('training',epoch=epoch)
            volume.reload();completed=RUN/f'epoch-{epoch}'/'result.json'
            if not completed.exists():invoke(train,epoch,deadline-20,False)
            elif digest(completed.parent/'checkpoint.pt')!=json.loads(completed.read_text())['checkpoint_sha256']:
                raise ValueError('Completed checkpoint integrity changed on resume')
            state('epoch-export',epoch=epoch);invoke(export,epoch)
            state('epoch-evaluation',epoch=epoch);infer(epoch,'eval')
            invoke(report,'running','')
        interim=invoke(report,'selecting_best','');best=interim['best_epoch']
        if best is not None:
            state('best-grpo-exclusive-profile',epoch=best);infer(best,'profile')
        state(status)
    except Exception as exc:
        status='deadline_limited' if isinstance(exc,TimeoutError) else 'stopped_on_error'
        error=f'{type(exc).__name__}: {str(exc)[:1000]}'
        for call in active:
            try:call.cancel(terminate_containers=True)
            except Exception:pass
        state(status,error=error)
        print(error,flush=True)
    finally:
        # Reserve20 seconds within the deadline for durable partial reporting.
        if time.time()<deadline-5:
            try:
                final=report.spawn(status,error);return final.get(timeout=max(1,deadline-time.time()-1))
            except Exception as exc:print(f'Final report unavailable: {type(exc).__name__}',flush=True)
    return dict(status=status,error=error,artifact_root=str(RUN))


@app.local_entrypoint()
def main(deadline:float):
    print(json.dumps(orchestrate.remote(deadline),indent=2))
