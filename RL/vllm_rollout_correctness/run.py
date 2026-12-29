"""Freeze a checked export, sample once, and replay the same IDs in both trainers."""
import json
import random
from pathlib import Path

import modal
from RL.baseline_goldilocks.common import CHECKPOINT, TOKENIZER, digest, volume, write_json
from RL.external_source_profile.settings import EXPECTED_CHECKPOINT_SHA
from .generation import OUT, MODEL, generate, app as sampling_app
from SFT.sql_finetuning.qwen_sft.export import image as trainer, native_hf_weights

app = modal.App('sqlgen-rollout-correctness')
POOL = Path('/vol/rl_data/business-sample-pool-20261229-v1/train.jsonl')
app.include(sampling_app)
cpu = trainer.add_local_python_source('RL')


@app.function(image=cpu, volumes={'/vol': volume}, timeout=300, cpu=2, memory=8192)
def prepare():
    """Validate serialized weights against native tensors and freeze 16 token lists."""
    import torch
    from model.transformer_35m import TransformerConfig, Transformer
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    volume.reload()
    torch.set_num_threads(2)
    print('Checking SFT-1 identity', flush=True)
    if digest(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA:
        raise ValueError('Unexpected SFT-1 checkpoint')
    if (OUT/'audit.json').exists():
        return json.loads((OUT/'audit.json').read_text())
    print('Loading SFT-1', flush=True)
    state = torch.load(CHECKPOINT, weights_only=True, map_location='cpu', mmap=True)
    c = TransformerConfig(**state['model_config'])
    weights = state['model']
    Transformer(c).load_state_dict(weights, strict=True)
    config, mapped = native_hf_weights(c, weights)
    MODEL.mkdir(parents=True, exist_ok=True)
    write_json(MODEL/'config.json', config)
    save_file(mapped, str(MODEL/'model.safetensors'))
    saved = load_file(str(MODEL/'model.safetensors'))
    print('Checking HF load', flush=True)
    hf, info = AutoModelForCausalLM.from_pretrained(MODEL, output_loading_info=True)
    if any(info.values()):
        raise ValueError(info)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER, local_files_only=True)
    expected = dict(hidden_size=c.d_model, vocab_size=c.vocab_size, head_dim=c.head_dim,
                    num_attention_heads=c.n_heads, num_key_value_heads=c.n_kv_heads,
                    num_hidden_layers=c.n_layers, intermediate_size=c.ffn_dim,
                    rms_norm_eps=c.norm_eps, rope_theta=c.rope_theta,
                    max_position_embeddings=c.max_seq_len, eos_token_id=0,
                    tie_word_embeddings=False, hidden_act='silu',
                    model_type='qwen3' if c.use_qk_norm else 'llama')
    if any(getattr(hf.config, k) != v for k, v in expected.items()) or tokenizer.eos_token_id != 0 or len(tokenizer) != c.vocab_size:
        raise ValueError('Config or EOS mismatch')
    # Reverse the export independently. HF stores the two halves of each
    # rotary pair in separate blocks, native stores adjacent pairs.
    restored = {}
    for name, value in saved.items():
        if name == 'lm_head.weight':
            scale = (c.readout_base_width or c.d_model) / c.d_model
            torch.testing.assert_close(value, weights['token_embedding.weight'] * scale, atol=0, rtol=0)
            continue
        key = name
        for a, b in [('model.embed_tokens','token_embedding'), ('model.norm','final_norm'),
                     ('model.layers','blocks'), ('input_layernorm','attention_norm'),
                     ('post_attention_layernorm','ffn_norm'), ('self_attn','attention'),
                     ('o_proj','out_proj'), ('mlp','ffn')]:
            key = key.replace(a, b)
        if '.ffn.' in key:
            key = key.replace('_proj.', '.')
        if key.split('.')[-2] in ('q_proj','k_proj','q_norm','k_norm'):
            value = value.reshape(-1, 2, c.head_dim//2, *value.shape[1:]).transpose(1, 2).reshape_as(value)
        restored[key] = value
    torch.testing.assert_close(restored, weights, atol=0, rtol=0)
    print('Reading business pool', flush=True)
    rows = [json.loads(line) for line in POOL.read_text().splitlines()]
    panel = []
    for i, row in enumerate(random.Random(42).sample(rows, 16)):
        budget = ('zero','low','medium','high')[i//4]
        ids = row['prompt_variants'][budget]['prompt_ids']
        if not 0 < len(ids) < c.max_seq_len or not 0 <= min(ids) <= max(ids) < c.vocab_size:
            raise ValueError('Invalid prompt')
        panel.append(dict(example=row['example_id'], budget=budget, ids=ids))
    if len({r['example'] for r in panel}) != 16:
        raise ValueError('Repeated example')
    audit = dict(tensors=len(saved), config_fields=len(expected), tokenizer_size=len(tokenizer),
                 vocab=c.vocab_size, checkpoint=digest(CHECKPOINT), pool=digest(POOL))
    write_json(OUT/'panel.json', panel)
    write_json(OUT/'audit.json', audit)
    volume.commit()
    return audit


@app.function(image=cpu, volumes={'/vol': volume}, gpu='A10', timeout=600, memory=16384, scaledown_window=2)
def score():
    """Replay 64 saved answers once per model, keeping only response positions."""
    import time
    import torch
    from model.transformer_35m import Transformer, TransformerConfig
    from transformers import AutoModelForCausalLM
    from .metrics import compare, example, summarize

    start = time.monotonic()
    volume.reload()
    panel = json.loads((OUT/'panel.json').read_text())
    records = json.loads((OUT/'rollouts.json').read_text())
    if [r['prompt'] for r in records] != [i//4 for i in range(64)]:
        raise ValueError('Expected four answers per prompt')
    print('Loading SFT-1', flush=True)
    state = torch.load(CHECKPOINT, weights_only=True, map_location='cpu', mmap=True)
    native = Transformer(TransformerConfig(**state['model_config']))
    native.load_state_dict(state['model'])
    native.cuda().eval()
    hf = AutoModelForCausalLM.from_pretrained(MODEL).cuda().eval()
    parts = []
    eos = 0
    with torch.inference_mode():
        for row in records:
            prompt, ids = panel[row['prompt']]['ids'], row['ids']
            # Add one synthetic pad so every example exercises the EOS boundary.
            x, y, mask = example(prompt, ids, pad=1)
            positions = mask.nonzero().flatten().tolist()
            if (x.tolist() != prompt+ids or y[mask].tolist() != ids or
                    positions != list(range(len(prompt)-1, len(prompt)+len(ids)-1))):
                raise ValueError('Shifted response differs from sampled IDs')
            eos += int(ids[-1] == 0)
            x = x.cuda()[None, :]
            mask = mask.cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                a = native(x)[0][0, mask]
                b = hf(x, use_cache=False).logits[0, mask]
            parts.append(compare(a, b, y.cuda()[mask], row))
    summary, ratios = summarize(parts)
    summary.update(eos=eos, responses=len(parts), seconds=time.monotonic()-start,
                   generation=json.loads((OUT/'generation.json').read_text()))
    write_json(OUT/'summary.json', summary)
    write_json(OUT/'ratios.json', ratios)
    volume.commit()
    return summary, ratios


@app.local_entrypoint()
def main():
    """Keep an offline histogram locally, leaving raw IDs on the private volume."""
    import plotly.graph_objects as go

    print(prepare.remote())
    print(generate.remote())
    summary, ratios = score.remote()
    print(json.dumps(summary, indent=2))
    folder = Path('artifacts/vllm_rollout_correctness')
    write_json(folder/'summary.json', summary)
    chart = go.Figure(go.Histogram(x=ratios, nbinsx=100))
    chart.add_vline(x=1, line_dash='dash')
    chart.update_layout(template='plotly_white', title='SFT-1 before any weight update',
                        xaxis_title='Native / sampler probability', yaxis_title='Generated tokens')
    chart.write_html(folder/'ratios.html')
