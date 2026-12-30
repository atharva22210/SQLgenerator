"""Launch independent arms concurrently after checking the shared measurement path."""
import json
from datetime import datetime, timezone
from pathlib import Path
import modal
from .gpu import app as gpu, trial
from .verifier import app as cpu, Judge
from .plan import RATES

app = modal.App('sqlgen-grpo-search')
app.include(cpu)
app.include(gpu)


@app.local_entrypoint()
def main(stage: str='lr', selected: str=''):
    """Run lr, extend it with high, or pass the chosen LR label to stage kl after reviewing validation."""
    if stage not in ('lr','high','kl') or (stage=='kl' and selected not in RATES):
        raise ValueError('Expected lr, high or kl with --selected LR1/LR2/LR3')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+stage
    dest = Path('artifacts/rl/hyperparameter_search')/run_id
    dest.mkdir(parents=True)
    print('Results',dest,flush=True)
    judge = Judge()
    key,seconds,fixtures = judge.ready.remote()
    print('Verified',key,seconds,fixtures,flush=True)
    def record(result):
        (dest/(result['label']+'.json')).write_text(json.dumps(result,allow_nan=False))
        print('Saved',result['label'],result['gpu_elapsed_s'],flush=True)
    if stage=='lr':
        result = trial.remote(judge.score,run_id,'SFT',1e-6,.01,key)
        record(result)
        row, = result['history']
        if row['trained_answers']!=72 or any(a['correct'] is None for a in result['validation']['0']):
            raise ValueError('Inspect smoke exclusions')
        import plotly.express as px
        fig = px.bar(x=['Reference KL','Update KL'],y=[row['reference_kl'],row['update_kl']],
                     labels={'x':'Comparison','y':'KL (nats per token)'})
        fig.write_html(dest/'smoke.html')
        if list(fig.data[0].y)!=[row['reference_kl'],row['update_kl']]:
            raise ValueError('Check smoke chart')
        arms = {label:(rate,.01) for label,rate in RATES.items()}
    elif stage=='high':
        # Extend the completed LR sweep without rerunning its baseline or smoke.
        arms = {'LR4':(3e-5,.01),'LR5':(1e-4,.01)}
    else:
        arms = {'KL1':(RATES[selected],0.),'KL3':(RATES[selected],.05)}
    calls = [trial.spawn(judge.score,run_id,label,lr,beta,key) for label,(lr,beta) in arms.items()]
    print('Submitted',[call.object_id for call in calls],flush=True)
    for call in calls:
        record(call.get())
