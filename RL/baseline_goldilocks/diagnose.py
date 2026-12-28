"""Explain malformed baseline SQL using a small, controlled inference check."""
import json
from pathlib import Path
import modal
from SFT.sql_finetuning.qwen_sft import export
from .common import RUN, CHECKPOINT, TOKENIZER, volume, write_json
from .diagnose_gpu import compare, app as gpu_app, OUT

app = modal.App('sqlgen-rl1-sql-failure-diagnostic')
app.include(gpu_app)
image = export.image.add_local_python_source('RL', 'infra')


@app.function(image=image, cpu=4, memory=8192, volumes={'/vol': volume}, timeout=1200, scaledown_window=2)
def prepare():
    """Verify vocabulary identity and preserve the exact old/new prompt IDs."""
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer, TOKENIZER_SHA256
    volume.reload()
    tokenizer = load_tokenizer(TOKENIZER)
    if (OUT/'audit.json').exists():
        return json.loads((OUT/'audit.json').read_text())
    rl = json.loads((RUN/'panel.json').read_text())
    chosen = [next(r for r in rl if r['difficulty'] == d) for d in ('easy', 'medium', 'hard')]
    chosen.append(next(r for r in rl if r['split'] == 'validation'))
    panel = [dict(id='rl-'+str(i), origin='rl', example_id=r['example_id'], prompt_ids=r['prompt_ids'])
             for i, r in enumerate(chosen)]
    archive = Path('/vol/sft/evaluations/qwen-filtered-high-token-share-8m-20261215-v1-d2-frozen-panel-baseline')
    fixtures = json.loads((archive/'fixtures.json').read_text())
    prompts = json.loads((archive/'prompts.json').read_text())
    for budget in ('zero', 'low'):
        indices = [i for i, r in enumerate(fixtures) if r['kind'] == 'sql' and r['budget'] == budget][:2]
        for index in indices:
            panel.append(dict(id='old-'+str(index), origin='old', budget=budget, prompt_ids=prompts[index]))
    if len(panel) != 8:
        raise ValueError('Expected four RL and four archived SFT prompts')
    for row in panel:
        row['prompt_text'] = tokenizer.decode(row['prompt_ids'], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    result = dict(tokenizer_fingerprint=TOKENIZER_SHA256,
                  checkpoint=str(CHECKPOINT), archive=str(archive))
    write_json(OUT/'panel.json', panel); write_json(OUT/'audit.json', result); volume.commit()
    return result


@app.function(image=image, cpu=2, memory=4096, volumes={'/vol': volume}, timeout=300, scaledown_window=2)
def report():
    """Separate parseability, native parity and cache effects without training."""
    from collections import defaultdict
    import sqlglot
    import torch
    from model.transformer_35m import Transformer, TransformerConfig
    from .metrics import describe
    from RL.verifier.policy import extract_sql
    volume.reload()
    samples = [r for cache in (0, 1) for r in json.loads((OUT/f'cache-{cache}.json').read_text())]
    native = json.loads((OUT/'audit.json').read_text())
    panel = json.loads((OUT/'panel.json').read_text())
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True, mmap=True)
    model = Transformer(TransformerConfig(**state['model_config'])).eval()
    model.load_state_dict(state['model']); torch.set_num_threads(2)
    native_predictions = {r['id']: {} for r in panel}
    # Each fixed-prefix forward computes every next-token prediction along the
    # vLLM greedy trajectory at once. This is the same causal test as replaying
    # prefixes individually, without 64 repeated full-context native forwards.
    for precision in ('fp32', 'bf16'):
        if precision == 'bf16':
            for p in model.parameters():
                p.data = p.data.bfloat16()
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=precision == 'bf16'):
            for row in panel:
                sample = next(r for r in samples if r['id'] == row['id'] and r['mode'] == 'greedy' and not r['prefix_cache'])
                targets = sample['token_ids'][:64]
                ids = torch.tensor([row['prompt_ids']+targets[:-1]])
                hidden = model.forward_hidden(ids)[0, len(row['prompt_ids'])-1:]
                predicted = model._vocabulary_logits(hidden).argmax(-1).tolist()
                native_predictions[row['id']][precision] = predicted
    groups = defaultdict(list)
    for r in samples:
        try:
            query, _ = extract_sql(r['text'])
            node = sqlglot.parse_one(query, read='mysql')
            r['parseable'] = node is not None
        except Exception as exc:
            r['parseable'] = False; r['parse_error'] = str(exc)[:240]
        groups[(r['prefix_cache'], r['origin'], r['mode'])].append(r)
    table = [dict(prefix_cache=c, origin=o, mode=m, samples=len(rs),
                  parseable=sum(r['parseable'] for r in rs),
                  response_tokens=describe([len(r['token_ids']) for r in rs]))
             for (c, o, m), rs in groups.items()]
    comparisons = []
    for id in native_predictions:
        pair = [r for r in samples if r['id'] == id and r['mode'] == 'greedy']
        a, b = pair
        ref = native_predictions[id]
        comparisons.append(dict(id=id, cached_uncached_full_greedy_equal=a['token_ids'] == b['token_ids'],
            uncached_native_fp32_prefix_equal=a['token_ids'][:len(ref['fp32'])] == ref['fp32'],
            uncached_native_bf16_prefix_equal=a['token_ids'][:len(ref['bf16'])] == ref['bf16']))
    result = dict(table=table, greedy_comparisons=comparisons, tokenizer_fingerprint=native['tokenizer_fingerprint'],
                  native_teacher_forced_predictions=native_predictions)
    write_json(OUT/'scored-samples.json', samples); write_json(OUT/'report.json', result); volume.commit()
    print(json.dumps(result, indent=2), flush=True); return result


@app.local_entrypoint()
def main():
    prepare.remote()
    list(compare.map([False, True]))
    report.remote()


@app.local_entrypoint()
def finish():
    """Complete analysis from saved GPU samples without allocating GPUs again."""
    report.remote()
