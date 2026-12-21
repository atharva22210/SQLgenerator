"""Replay native reasoning prefixes across two archived SQL checkpoints."""
import json
from pathlib import Path

import modal
from SFT.sequential_behavioral_forgetting import inference, judgment

app = modal.App('sqlgen-kl-trace-swap')
app.include(judgment.app)
volume = inference.volume
ROOT = Path('/vol/sft/evaluations')
MODELS = ('50m-self-distill-original-sft-baseline-v1',
          'grouped-termination-recovery-kl002-20261220-v1-screen250k-original-3061-250978')
NAME = 'grouped-kl-250978-trace-swap-54-v1'


def _read(path):
    return json.loads(path.read_text())


def _cohort(zero_before, zero_after, thinking_before, thinking_after):
    # Both modes must have solved the source before training. Retain exactly
    # the cases where only one mode stayed correct, including the converse.
    if zero_before and thinking_before and zero_after != thinking_after:
        return 'thinking_loss' if zero_after else 'zero_loss'


def _prefix(ids, end_id, sql_id):
    """Cut at the closing reasoning token so no SQL answer tokens are supplied."""
    if ids.count(end_id) != 1 or ids.count(sql_id) != 1 or ids.index(sql_id) <= ids.index(end_id):
        raise ValueError('Expected one complete thought before the SQL opening')
    return ids[:ids.index(end_id) + 1]


@app.function(image=inference.image, gpu='A10', volumes={'/vol': volume}, memory=16384,
              timeout=1200, scaledown_window=2, single_use_containers=True)
def generate(decoder):
    """Decode 108 suffixes with checkpoint 0 (SFT) or 1 (KL) on identical prompts."""
    import os
    os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    from tokenizers import Tokenizer
    from vllm import LLM, SamplingParams
    from SFT.sequential_behavioral_forgetting.parity import matched_reference

    volume.reload()
    roots = [ROOT / name for name in MODELS]
    tok = Tokenizer.from_file('/vol/sft/sft-prep-20261206-v1/tokenizer/tokenizer.json')
    prompts = _read(roots[0] / 'prompts.json')
    if prompts != _read(roots[1] / 'prompts.json'):
        raise ValueError('Different evaluation prompts')
    panels = [_read(path / 'scored.json') for path in roots]
    zero = [{r['source_id']: r['correct'] for r in rows if r['budget'] == 'zero'} for rows in panels]
    cache, cases = {}, []
    for a, b in zip(*panels, strict=True):
        if any(a[k] != b[k] for k in ('id', 'source_id', 'budget', 'context', 'reference', 'index')):
            raise ValueError('Panel mismatch')
        key = a['source_id']
        if key not in zero[0] or a['budget'] == 'zero':
            continue
        cohort = _cohort(zero[0][key], zero[1][key], a['correct'], b['correct'])
        if not cohort:
            continue
        i = a['index']
        start = i // 256 * 256
        for donor in (0, 1):
            path = roots[donor] / f'generations-{start}.json'
            if path not in cache:
                cache[path] = _read(path)
            ids = cache[path][i-start]['ids']
            prefix = _prefix(ids, tok.token_to_id('</think>'), tok.token_to_id('<sql>'))
            cases.append(dict(index=i, cohort=cohort, donor=donor, decoder=decoder, prefix=prefix))
    if len(cases) != 108 or sum(c['cohort']=='thinking_loss' for c in cases) != 80:
        raise ValueError('Unexpected cohort sizes')
    root = roots[decoder]
    config = _read(root / 'model/config.json')
    engine = LLM(model=str(root/'model'), skip_tokenizer_init=True, dtype='bfloat16',
                 max_model_len=config['max_position_embeddings'], max_num_seqs=64,
                 block_size=16, num_gpu_blocks_override=4096, max_num_batched_tokens=4096,
                 gpu_memory_utilization=.5, enforce_eager=True, enable_prefix_caching=False,
                 seed=42, generation_config='vllm')
    checks = engine.generate([dict(prompt_token_ids=prompts[i]) for i in _read(root/'parity-indices.json')],
                             SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, detokenize=False),
                             use_tqdm=False)
    bf16 = root / 'parity-bfloat16.json'
    matched_reference([list(r.outputs[0].token_ids) for r in checks], _read(root/'parity.json'),
                      _read(bf16) if bf16.exists() else None)
    inputs = [dict(prompt_token_ids=prompts[c['index']] + c['prefix']) for c in cases]
    # The supplied trace already consumed part of the original 1,536 token cap.
    options = [SamplingParams(temperature=0, max_tokens=1536-len(c['prefix']),
                              stop_token_ids=[0], detokenize=False) for c in cases]
    for case, result in zip(cases, engine.generate(inputs, options, use_tqdm=False), strict=True):
        output = result.outputs[0]
        case.update(ids=case.pop('prefix') + list(output.token_ids), finish_reason=output.finish_reason)
    return cases


@app.function(image=judgment.image, volumes={'/vol': volume}, timeout=300)
def prepare(cases):
    """Build a new evaluation journal with unique IDs for all four conditions."""
    volume.reload()
    source = _read(ROOT / MODELS[0] / 'fixtures.json')
    destination = ROOT / NAME
    destination.mkdir(exist_ok=True)
    panel, generations = [], []
    for i, case in enumerate(cases):
        row = source[case['index']]
        panel.append(dict(row, index=i, id=f"{row['id']}-{case['donor']}-{case['decoder']}",
                          original_index=case['index'], cohort=case['cohort'],
                          donor=case['donor'], decoder=case['decoder']))
        generations.append(dict(ids=case['ids'], finish_reason=case['finish_reason']))
    for filename, payload in [('fixtures.json', panel), ('generations-0.json', generations)]:
        path = destination / filename
        if path.exists() and _read(path) != payload:
            raise ValueError('Existing diagnostic differs')
        path.write_text(json.dumps(payload))
    volume.commit()


@app.local_entrypoint()
def run():
    """Run both decoders sequentially and score the combined 216 rows on MySQL."""
    cases = generate.remote(0) + generate.remote(1)
    prepare.remote(cases)
    judgment.judge.remote(NAME, wandb_mode='disabled')
    print(NAME)
