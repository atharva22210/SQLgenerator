"""Deadline-bounded cloud orchestration; training and GRPO are separate decisions."""
import json
from pathlib import Path
import time
import modal
from .common import RUN,volume,write,digest
from .prepare import prepare,merge_selected,app as prep_app,image as cpu_image
from .train import train,app as train_app
from .export import export,app as export_app
from .inference import generate,app as infer_app
from .evaluate import score,app as score_app
from .report import report,app as report_app

app=modal.App('sqlgen-sft3-easy-medium-curriculum')
for child in (prep_app,train_app,export_app,infer_app,score_app,report_app):app.include(child)


@app.function(image=cpu_image,volumes={'/vol':volume},cpu=1,memory=3072,timeout=5520,scaledown_window=2)
def orchestrate():
    """Complete checkpoint -> evaluate -> decide, with no automatic GRPO.

    The90-minute timer starts here, not at local image build. Own active child
    invocations are cancelled at the authorized wall deadline. We reserve up
    to15 minutes for the two matched final profiles and durable reporting.
    """
    started=time.time();deadline=started+5400;active=[];status='completed';error='';last=0
    def state(stage,**extra):
        volume.reload();write(RUN/'state.json',dict(stage=stage,started_at=started,deadline=deadline,
            updated_at=time.time(),last_training_stage=last,**extra));volume.commit()
    def invoke(function,*args):
        remaining=deadline-time.time()
        if remaining<35:raise TimeoutError('SFT-3 fixed90-minute deadline')
        call=function.spawn(*args);active.append(call)
        result=call.get(timeout=remaining-25);active.remove(call);return result
    def infer(stage,phase):
        volume.reload();path=RUN/f'evaluation-{stage}'/phase/'metrics.json'
        if path.exists():return json.loads(path.read_text())
        calls=[generate.spawn(stage,phase,s,deadline-40) for s in (0,1)
               if not (path.parent/f'shard-{s}'/'summary.json').exists()]
        active.extend(calls)
        for call in calls:call.get(timeout=max(1,deadline-time.time()-35));active.remove(call)
        return invoke(score,stage,phase,deadline-30)
    try:
        manifest=invoke(prepare,deadline)
        volume.reload();write(RUN/'implementation.json',dict(
            code_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
            tests='SFT-3 sampler/schedule/split tests, SFT-2 completion and planning tests, existing DDP tests; see local README for exact command/output',
            started_at=started,deadline=deadline,python=__import__('sys').version))
        volume.commit();state('smoke')
        smoke=invoke(train,1,deadline-60,True)
        for w,result in smoke.items():
            if not result['checkpoint_reload_passed'] or not result['saved_tensor_hash_verified']:
                raise ValueError('Smoke checkpoint verification failed on '+w)
        best_accuracy=-1.;bad_checks=0
        for stage in sorted(map(int,manifest['plan_sha256'])):
            if deadline-time.time()<900:
                status='runtime_limited';break
            state('training',epoch=stage)
            result=invoke(train,stage,deadline-850,False);last=stage
            if result['last_metrics']['input_tokens']>6_000_000:raise AssertionError('Training exceeded authorized6M tokens')
            state('export',epoch=stage);invoke(export,stage)
            state('evaluating',epoch=stage);metrics=infer(stage,'eval')
            invoke(report,'running','')
            accuracy=metrics['greedy']['execution_accuracy']
            if metrics['greedy']['unavailable']:
                raise RuntimeError('Unavailable greedy validation reward; stopping instead of selecting on an incomplete cohort')
            if accuracy>best_accuracy:best_accuracy=accuracy;bad_checks=0
            elif best_accuracy-accuracy>=.02:bad_checks+=1
            else:bad_checks=0
            print(json.dumps(dict(stage=stage,tokens=result['last_metrics']['input_tokens'],
                greedy=accuracy,sampled=metrics['sampled']['pass_at_k'],bad_checks=bad_checks)),flush=True)
            if bad_checks>=3:status='early_stopped_validation';break
        selected=invoke(report,'selecting_best','');best=selected['best_epoch']
        if best is not None:
            if best%2:
                state('best-sampled-validation',epoch=best);infer(best,'selected');invoke(merge_selected,best)
            state('matched-sft2-profile',epoch=-2);invoke(export,-2);infer(-2,'profile')
            state('best-sft3-profile',epoch=best);infer(best,'profile')
        state(status,best_epoch=best,grpo_launched=False)
    except Exception as exc:
        status='runtime_limited' if isinstance(exc,TimeoutError) else 'stopped_on_error'
        error=f'{type(exc).__name__}: {str(exc)[:1600]}'
        for call in active:
            try:call.cancel(terminate_containers=True)
            except Exception:pass
        state(status,error=error,grpo_launched=False);print(error,flush=True)
    finally:
        if time.time()<deadline-5:
            try:
                final=report.spawn(status,error)
                return final.get(timeout=max(1,deadline-time.time()-2))
            except Exception as exc:print(f'Final report unavailable: {type(exc).__name__}: {exc}',flush=True)
    return dict(status=status,error=error,artifact_root=str(RUN))


@app.local_entrypoint()
def main():
    call=orchestrate.spawn()
    print(json.dumps(dict(coordinator_call_id=call.object_id,artifact_root=str(RUN),
        runtime_cap_seconds=5400,grpo_launched=False)),flush=True)
