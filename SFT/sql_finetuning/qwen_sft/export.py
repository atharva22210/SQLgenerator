"""Generate the published Qwen validation prompts and compare MySQL results."""
import json
from pathlib import Path

import modal
from training.config import image as training_image
image = training_image.add_local_python_source('SFT.sql_finetuning.qwen_sft', 'SFT.sequential_behavioral_forgetting')

volume = modal.Volume.from_name("sqlgen-sft-data")

app = modal.App('sqlgen-qwen-val-execution')
frozen = Path('/vol/sft/evaluations/qwen-c200-zero-8m-val-576-v2')


def native_hf_weights(c, weights):
    """Map native config and state tensors to the equivalent cached HF decoder.

    The mapping also works on CUDA tensors. Online rollouts can refresh the
    decoder from the student weights without a disk checkpoint between updates.
    """
    # Qwen3 and Llama share this block layout. Qwen3 also implements optional per-head Q/K norms.
    arch = 'Qwen3' if c.use_qk_norm else 'Llama'
    config = dict(model_type=arch.lower(), architectures=[arch+'ForCausalLM'],
                  vocab_size=c.vocab_size, hidden_size=c.d_model, intermediate_size=c.ffn_dim,
                  num_hidden_layers=c.n_layers, num_attention_heads=c.n_heads,
                  num_key_value_heads=c.n_kv_heads, head_dim=c.head_dim, max_position_embeddings=c.max_seq_len,
                  rms_norm_eps=c.norm_eps, rope_theta=c.rope_theta, hidden_act='silu',
                  attention_bias=False, tie_word_embeddings=False, eos_token_id=0)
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
    return config, hf


@app.function(image=image, volumes={'/vol': volume}, cpu=2, memory=4096, timeout=1800)
def prepare(attempt: str, panel_directory: str = "", minimum_tokens: int = 8000000, evaluation_name: str = "", checkpoint_path: str = ""):
    """Extract prompts at the loss-mask boundary and export weights for cached decoding."""
    import torch
    torch.set_num_threads(2)
    from safetensors.torch import save_file
    from model.transformer_35m import Transformer, TransformerConfig
    volume.reload()

    out = frozen.parent / (evaluation_name or attempt)
    export = out / 'model'
    metadata_path = out/'export.json'
    if evaluation_name and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata['attempt'] != attempt or metadata['minimum_tokens'] != minimum_tokens:
            raise ValueError('Existing evaluation snapshot belongs to a different checkpoint stop')
        prepare_bf16_reference.local(evaluation_name,False)
        return str(export)
    checkpoint = Path(checkpoint_path) if checkpoint_path else Path('/vol/sft/runs') / attempt / 'latest.pt'
    state = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)
    assert state['run_id'] == attempt and state['tokens'] >= minimum_tokens
    if evaluation_name and state['tokens'] > minimum_tokens + 4096:
        raise ValueError('Cannot label a later checkpoint as an earlier evaluation stop')
    c = TransformerConfig(**state['model_config'])
    weights = state['model']
    export.mkdir(exist_ok=True, parents=True)
    config, hf = native_hf_weights(c, weights)
    (export/'config.json').write_text(json.dumps(config))
    save_file(hf,str(export/'model.safetensors'))
    from shutil import copyfile
    # All arms read the same prompt IDs and fixture bytes saved by the B evaluation.
    panel = Path(panel_directory) if panel_directory else frozen
    for name in ('prompts.json', 'fixtures.json'):
        copyfile(panel / name, out / name)
    prompts=json.loads((out/'prompts.json').read_text())
    if not panel_directory:
        assert len(prompts) == 3637
    indices = [0, len(prompts)//3, 2*len(prompts)//3, len(prompts)-1] if panel_directory else [0,1343,2316,3061]
    (out/'parity-indices.json').write_text(json.dumps(indices))
    model=Transformer(c).eval()
    model.load_state_dict(weights)
    expected=[]
    with torch.inference_mode():
        for j in indices:
            ids=torch.tensor([prompts[j]])
            seq=[]
            for _ in range(4):
                logits,_=model(ids)
                token=logits[0,-1].argmax().item()
                seq.append(token)
                ids=torch.cat([ids,torch.tensor([[token]])],dim=1)
            expected.append(seq)
    (out/'parity.json').write_text(json.dumps(expected))
    metadata_path.write_text(json.dumps(dict(attempt=attempt, minimum_tokens=minimum_tokens,
                                             checkpoint_tokens=state['tokens'], checkpoint_path=str(checkpoint))))
    volume.commit()
    del model,state,weights,hf
    prepare_bf16_reference.local(evaluation_name or attempt,False)


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=4096,timeout=900)
def prepare_bf16_reference(evaluation_name: str, reload_volume: bool = True):
    """Add a precision-matched native reference without changing inference settings."""
    import torch
    from model.transformer_35m import Transformer,TransformerConfig
    torch.set_num_threads(2)
    if reload_volume: volume.reload()
    out = frozen.parent/evaluation_name
    target = out/'parity-bfloat16.json'
    if target.exists(): return json.loads(target.read_text())
    meta = json.loads((out/'export.json').read_text())
    path = Path(meta.get('checkpoint_path') or f"/vol/sft/runs/{meta['attempt']}/latest.pt")
    state = torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    if state['tokens'] != meta['checkpoint_tokens']:
        path = Path(f"/vol/sft/runs/{meta['attempt']}/snapshots/tokens-{meta['minimum_tokens']}.pt")
        state = torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    if state['tokens'] != meta['checkpoint_tokens']:
        raise ValueError('Native reference checkpoint differs from the exported snapshot')
    model = Transformer(TransformerConfig(**state['model_config'])).eval()
    model.load_state_dict(state['model'])
    # Quantize parameters as the serving engine does, keeping native cached
    # RoPE buffers FP32. This is a recorded reference, not a changed checkpoint.
    for parameter in model.parameters(): parameter.data = parameter.data.bfloat16()
    prompts = json.loads((out/'prompts.json').read_text())
    indices = json.loads((out/'parity-indices.json').read_text())
    expected=[]
    with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
        for index in indices:
            ids=torch.tensor([prompts[index]])
            sequence=[]
            for _ in range(4):
                logits,_=model(ids)
                token=logits[0,-1].argmax().item()
                sequence.append(token)
                ids=torch.cat([ids,torch.tensor([[token]])],dim=1)
            expected.append(sequence)
    target.write_text(json.dumps(expected))
    volume.commit()
    print(f'Native BF16 reference: {expected}',flush=True)
    return expected
