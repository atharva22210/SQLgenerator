"""Generate the published Qwen validation prompts and compare MySQL results."""
import json
from pathlib import Path

import modal
from training.config import image

volume = modal.Volume.from_name("sqlgen-sft-data")

app = modal.App('sqlgen-qwen-val-execution')
pretrained_checkpoint = Path("/vol/pretrained/final-1fa2fb849cc2/raw_init.pt")
frozen = Path('/vol/sft/evaluations/qwen-c200-zero-8m-val-576-v2')


@app.function(image=image, volumes={'/vol': volume}, timeout=1800)
def prepare(attempt: str, pretrained: bool = False):
    """Export the requested checkpoint and copy the frozen prompt and fixture files."""
    import torch
    from safetensors.torch import save_file
    from model.transformer_35m import Transformer, TransformerConfig

    out = frozen.parent / attempt
    export = out / 'model'
    checkpoint = Path('/vol/sft/runs') / attempt / 'latest.pt'
    if pretrained:
        checkpoint = pretrained_checkpoint
    state = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)
    if not pretrained:
        assert state['run_id'] == attempt and state['tokens'] >= 8000000
    c = TransformerConfig(**state['model_config'])
    weights = state['model']
    export.mkdir(exist_ok=True, parents=True)
    # Qwen3 and Llama share this block layout. Qwen3 also implements optional per-head Q/K norms.
    arch = 'Qwen3' if c.use_qk_norm else 'Llama'
    config = dict(model_type=arch.lower(), architectures=[arch+'ForCausalLM'],
                  vocab_size=c.vocab_size, hidden_size=c.d_model, intermediate_size=c.ffn_dim,
                  num_hidden_layers=c.n_layers, num_attention_heads=c.n_heads,
                  num_key_value_heads=c.n_kv_heads, head_dim=c.head_dim, max_position_embeddings=c.max_seq_len,
                  rms_norm_eps=c.norm_eps, rope_theta=c.rope_theta, hidden_act='silu',
                  attention_bias=False, tie_word_embeddings=False, eos_token_id=0)
    (export/'config.json').write_text(json.dumps(config))
    emb = weights['token_embedding.weight']
    hf = {'model.embed_tokens.weight': emb, 'model.norm.weight': weights['final_norm.weight'],
          'lm_head.weight': emb * ((c.readout_base_width or c.d_model) / c.d_model)}
    for i in range(c.n_layers):
        for old, new in [('attention_norm','input_layernorm'), ('ffn_norm','post_attention_layernorm'),
                         ('attention.q_proj','self_attn.q_proj'), ('attention.k_proj','self_attn.k_proj'),
                         ('attention.v_proj','self_attn.v_proj'), ('attention.out_proj','self_attn.o_proj'),
                         ('ffn.gate','mlp.gate_proj'), ('ffn.up','mlp.up_proj'), ('ffn.down','mlp.down_proj'),
                         ('attention.q_norm','self_attn.q_norm'), ('attention.k_norm','self_attn.k_norm')]:
            key = f'blocks.{i}.{old}.weight'
            if key not in weights:
                assert not c.use_qk_norm and old.endswith('_norm') and old.startswith('attention.')
                continue
            w = weights[key]
            if old in ('attention.q_proj','attention.k_proj','attention.q_norm','attention.k_norm'):
                # Native RoPE pairs adjacent coordinates. HF pairs coordinates half a head apart.
                w = w.reshape(-1,c.head_dim//2,2,*w.shape[1:]).transpose(1,2).reshape_as(w).contiguous()
            hf[f'model.layers.{i}.{new}.weight'] = w
    save_file(hf,str(export/'model.safetensors'))
    from shutil import copyfile
    # All arms read the same prompt IDs and fixture bytes saved by the B evaluation.
    for name in ('prompts.json', 'fixtures.json'):
        copyfile(frozen / name, out / name)
    prompts=json.loads((out/'prompts.json').read_text())
    assert len(prompts) == 3637
    model=Transformer(c).eval()
    model.load_state_dict(weights)
    expected=[]
    with torch.inference_mode():
        for j in [0,1343,2316,3061]:
            ids=torch.tensor([prompts[j]])
            seq=[]
            for _ in range(4):
                logits,_=model(ids)
                token=logits[0,-1].argmax().item()
                seq.append(token)
                ids=torch.cat([ids,torch.tensor([[token]])],dim=1)
            expected.append(seq)
    (out/'parity.json').write_text(json.dumps(expected))
    volume.commit()
