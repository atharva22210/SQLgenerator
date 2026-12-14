"""Measure conditional response preferences, component losses and interference."""
import json
import math
from collections import defaultdict
from pathlib import Path
import modal
from SFT.sql_finetuning.qwen_sft import train
from .config import BASE, INITIALIZER

app = modal.App('sqlgen-forgetting-mechanism-diagnostics')


def relative_probabilities(scores):
    """Normalize three complete budget-marker log scores; not calibrated confidence."""
    peak = max(scores.values())
    values = {k:math.exp(v-peak) for k,v in scores.items()}
    total = sum(values.values())
    return {k:v/total for k,v in values.items()}


def js_divergence(distributions):
    """Generalized Jensen-Shannon divergence in nats across matched instructions."""
    keys = distributions[0].keys()
    mean = {k:sum(p[k] for p in distributions)/len(distributions) for k in keys}
    return sum(sum(p[k]*math.log(p[k]/mean[k]) for k in keys if p[k]>0)
               for p in distributions)/len(distributions)


@app.function(image=train.image, gpu='A10', volumes={'/vol':train.volume},
              memory=16384, timeout=7200, max_containers=1, scaledown_window=2)
def measure(checkpoint: str, label: str, name: str):
    """Evaluate one dense checkpoint; never mutate live training or optimizer state.

    Gradients use fixed TRAIN batches. Their cosine is a local diagnostic in
    native parameter coordinates, not the exact Muon/momentum update direction.
    Weight drift and gradient conflict alone are not causal explanations.
    """
    import torch
    from torch.nn import functional as F
    from model.transformer_35m import Transformer, TransformerConfig
    from training.sft_dataset import collate_examples
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    train.volume.reload()
    out = BASE/label/'diagnostics'/name
    out.mkdir(parents=True, exist_ok=True)
    if (out/'results.json').exists():
        return json.loads((out/'results.json').read_text())
    panel = json.loads((BASE/label/'diagnostics/probes.json').read_text())
    state = torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    model = Transformer(TransformerConfig(**state['model_config']))
    model.load_state_dict(state['model'])
    model.cuda().eval()
    tokenizer = load_tokenizer(train.ROOT.parent/'tokenizer')
    candidates = {k:tokenizer.encode(f'<budget>{k}</budget>\n',add_special_tokens=False)
                  for k in ('zero','low','high')}
    def token_losses(prompt, target):
        ids = torch.tensor([prompt+target],device='cuda')
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            logits,_ = model(ids)
            # The logit immediately before the response predicts its first ID.
            selected = logits[0,len(prompt)-1:len(prompt)+len(target)-1].float()
            losses = F.cross_entropy(selected,torch.tensor(target,device='cuda'),reduction='none')
        return losses.cpu().tolist()
    cases = []
    for case in panel['cases']:
        losses = token_losses(case['prompt'],case['target'])
        sums, counts = defaultdict(float), defaultdict(int)
        for region,loss in zip(case['segments'],losses,strict=True):
            sums[region] += loss
            counts[region] += 1
        preference = {k:-sum(token_losses(case['prompt'],ids)) for k,ids in candidates.items()}
        cases.append({k:case[k] for k in ('id','source_id','kind','budget','baseline_correct','baseline_adherent')} |
                     dict(nll_sums=dict(sums),nll_counts=dict(counts),
                          budget_marker_relative_probs=relative_probabilities(preference)))
    totals = defaultdict(lambda:defaultdict(float))
    for case in cases:
        subsets = ['all']+(['baseline_correct_adherent'] if case['baseline_correct'] and case['baseline_adherent'] else [])
        for subset in subsets:
            group = subset+'/'+case['kind']+'/'+case['budget']
            for region,total in case['nll_sums'].items():
                totals[group][region+'_sum'] += total
                totals[group][region+'_tokens'] += case['nll_counts'][region]
    nll = {group:{region:values[region+'_sum']/values[region+'_tokens']
                  for region in ('format','reasoning','sql') if values[region+'_tokens']>0}
           for group,values in totals.items()}
    by_question = defaultdict(list)
    for case in cases:
        if case['kind']=='sql':
            by_question[case['source_id']].append(case['budget_marker_relative_probs'])
    sensitivity = [js_divergence(group) for group in by_question.values() if len(group)==3]
    baseline = torch.load(INITIALIZER,map_location='cpu',weights_only=True,mmap=True)
    drift = defaultdict(lambda:dict(delta2=0.,reference2=0.))
    for key,value in state['model'].items():
        group = '.'.join(key.split('.')[:2]) if key.startswith('blocks.') else key.split('.')[0]
        reference = baseline['model'][key].float()
        drift[group]['delta2'] += float((value.float()-reference).square().sum())
        drift[group]['reference2'] += float(reference.square().sum())
    drift = {key:math.sqrt(v['delta2']/max(v['reference2'],1e-30)) for key,v in drift.items()}
    params = list(model.named_parameters())
    def gradients(rows):
        batch = collate_examples(rows,1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            _,loss = model(batch['input_ids'].cuda(),batch['labels'].cuda(),loss_chunk_size=64,
                           valid_target_count=batch['valid_target_count'])
        values = torch.autograd.grad(loss,[p for _,p in params],allow_unused=True)
        return [g.detach().float().cpu() if g is not None else None for g in values]
    high = gradients(panel['gradients']['sql/high'])
    conflicts = {}
    for task in ('sql/zero','sql/low','abstention/low'):
        old = gradients(panel['gradients'][task])
        groups = defaultdict(lambda:[0.,0.,0.])
        for (key,_),a,b in zip(params,high,old,strict=True):
            if a is None or b is None:
                continue
            group = '.'.join(key.split('.')[:2]) if key.startswith('blocks.') else key.split('.')[0]
            for selected in (group,'global'):
                groups[selected][0] += float((a*b).sum())
                groups[selected][1] += float(a.square().sum())
                groups[selected][2] += float(b.square().sum())
        conflicts[task] = {key:v[0]/max(math.sqrt(v[1]*v[2]),1e-30) for key,v in groups.items()}
        del old
    result = dict(checkpoint=checkpoint, component_nll=nll, relative_weight_drift=drift,
                  mean_budget_marker_js_nats=sum(sensitivity)/len(sensitivity), gradient_cosines=conflicts,
                  interpretations=dict(nll='Fixed Stage 1 imitation targets; subset flags retained.',
                    js='Budget-marker sensitivity only; not a measure of all prompt understanding.',
                    gradients='Local native gradient cosine, not exact Muon update or causal proof.'))
    (out/'cases.json').write_text(json.dumps(cases))
    (out/'results.json').write_text(json.dumps(result,indent=2))
    train.volume.commit()
    print(json.dumps(result),flush=True)
    return result


# This entry point starts useful analysis of EXISTING checkpoints while the
# mitigation trainers are being prepared. It never launches training.
from . import probes
app.include(probes.app)


@app.local_entrypoint()
def baseline(label: str):
    """Measure the same frozen mechanism probes before and after naive forgetting."""
    from .config import NAIVE
    probes.prepare_probes.remote(label)
    for name,path in [('stage1',INITIALIZER), ('naive_stage2',f'/vol/sft/runs/{NAIVE}/latest.pt')]:
        result = measure.remote(path,label,name)
        print(f"Saved {name}: budget-marker JS={result['mean_budget_marker_js_nats']:.6f}")
