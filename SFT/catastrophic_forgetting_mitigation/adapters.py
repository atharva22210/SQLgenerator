"""Small native LoRA modules, dense export, and exact base-plus-adapter resume."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Frozen W[out,in] plus scale * B[out,r] @ A[r,in].

    B starts at zero: attaching an adapter must preserve the Stage 1 function.
    Base weights remain FP32 as in the shared trainer; autocast controls compute.
    No dropout is used, removing another experimental variable.
    """
    def __init__(self, base, rank, alpha, stabilized=False):
        super().__init__()
        self.base = base
        self.scale = alpha/(math.sqrt(rank) if stabilized else rank)
        self.A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.base.requires_grad_(False)

    def forward(self, x):
        return self.base(x)+F.linear(F.linear(x, self.A), self.B)*self.scale


def attach(model, spec):
    """Freeze the entire backbone and wrap only the selected block projections."""
    model.requires_grad_(False)
    suffixes = ('attention.q_proj', 'attention.v_proj') if spec['targets']=='qv' else (
        'attention.q_proj','attention.k_proj','attention.v_proj','attention.out_proj',
        'ffn.gate','ffn.up','ffn.down')
    selected = [(name, layer) for name, layer in model.named_modules()
                if isinstance(layer, nn.Linear) and name.endswith(suffixes)]
    if not selected:
        raise ValueError('Adapter target selection matched no projections')
    for name, layer in selected:
        parent, attr = name.rsplit('.', 1)
        setattr(model.get_submodule(parent), attr,
                LoRALinear(layer, spec['rank'], spec['alpha'], spec['stabilized']))
    return [name for name, _ in selected]


def adapter_state(model):
    """Save only trainable factors; never reload a merged W and add BA again."""
    return {name: p.detach().cpu().clone() for name,p in model.named_parameters() if p.requires_grad}


def restore_adapters(model, saved):
    """Restore factors onto the immutable Stage 1 backbone, checking exact keys."""
    params = {name:p for name,p in model.named_parameters() if p.requires_grad}
    if params.keys() != saved.keys():
        raise ValueError('Saved adapter factors differ from the configured targets')
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(saved[name])


def dense_state(model):
    """Export native checkpoint keys in FP32 for native/vLLM parity and soups.

    Averaging A and B separately is not averaging BA. All merging operates on
    the resulting full dense weights, preserving the tied embedding once.
    """
    state = {name:t.detach().cpu().clone() for name,t in model.state_dict().items()}
    for name, layer in model.named_modules():
        if not isinstance(layer, LoRALinear):
            continue
        state[name+'.weight'] = (state.pop(name+'.base.weight') +
                                state.pop(name+'.B') @ state.pop(name+'.A')*layer.scale)
        if name+'.base.bias' in state:
            state[name+'.bias'] = state.pop(name+'.base.bias')
    return state


def optimizer(model, peak, b_ratio=1.):
    """AdamW on adapters only; lr_scale preserves the A/B ratio through decay."""
    named = [(name,p) for name,p in model.named_parameters() if p.requires_grad]
    groups = [dict(params=[p for name,p in named if name.endswith('.'+factor)],
                   lr=peak*scale, lr_scale=scale, weight_decay=0.)
              for factor,scale in [('A',1.),('B',b_ratio)]]
    return torch.optim.AdamW(groups, lr=peak, betas=(.9,.95), fused=named[0][1].is_cuda)
