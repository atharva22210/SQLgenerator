"""Full-parameter GAW-PO without storing a token-by-parameter Jacobian."""

from collections import OrderedDict
import math
import time

import torch
from torch import nn
from torch.func import functional_call, jvp
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class CompletionScorer(nn.Module):
    """Project only assistant positions from the shared transformer encoder."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, prompt_len):
        """Return log probabilities of the [T] completion tokens in [1,P+T]."""
        hidden = self.model.forward_hidden(tokens[:, :-1])
        logits = self.model._vocabulary_logits(hidden[0,prompt_len-1:]).float()
        target = tokens[0,prompt_len:]
        return logits.log_softmax(-1).gather(-1,target[:,None]).squeeze(-1)


def completion_inputs(row, side, device):
    """Return original prompt plus the branch; the boundary is before all assistant tokens."""
    context, completion = row['prompt_ids'],row[f'{side}_ids']
    if not context or not completion:
        raise ValueError('GAW-PO needs a nonempty prompt and completion')
    return torch.tensor([context+completion],device=device),len(context)


def chosen_direction(scorer, params, inputs, epsilon):
    """Apply the paper's inverse logit-L1 scaling with a detached denominator."""
    with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):
        logp = scorer(*inputs)
        # expm1 preserves the small distance from p to 1 for confident tokens.
        scale = (2*(-torch.expm1(logp.detach()))).clamp_min(epsilon).reciprocal()
        grads = torch.autograd.grad((scale*logp).sum(),tuple(params.values()))
    return OrderedDict((name,g.detach()) for name,g in zip(params,grads,strict=True))


def projections(scorer, params, inputs, direction):
    """Return Jv for all rejected positions in a single forward-mode pass."""
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        def logprobs(weights):
            return functional_call(scorer,weights,inputs,strict=False)
        _, dots = jvp(logprobs,(params,),(direction,))
    return dots.detach()


def make_weights(paired, global_dots, epsilon=1e-12):
    """Turn maximum alignment into a fixed rejected token weight in (0,1)."""
    raw = torch.maximum(paired.float(),global_dots.float())
    if not torch.isfinite(raw).all():
        raise ValueError('Nonfinite gradient projection')
    return torch.sigmoid(-raw/raw.abs().amax().clamp_min(epsilon)).detach()


def verify_projection(scorer, params, inputs, direction, dots):
    """Compare two positions against explicit VJPs as an implementation check."""
    with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):
        logp = scorer(*inputs)
        comparisons = []
        for i in sorted({0,len(logp)//2}):
            pieces = torch.autograd.grad(logp[i],tuple(params.values()),retain_graph=True)
            direct = sum((p*v).sum() for p,v in zip(pieces,direction.values(),strict=True))
            # Normalize the check by the same response-scale used to form
            # weights. Near-zero projections may cancel large terms in
            # different summation orders while yielding the same weight.
            scale = dots.abs().amax().clamp_min(1e-6)
            torch.testing.assert_close(direct/scale,dots[i]/scale,rtol=2e-3,atol=2e-4)
            comparisons.append(dict(abs_error=float((direct-dots[i]).abs()),
                                    normalized_error=float((direct-dots[i]).abs()/scale)))
    return comparisons


def compute_weights(model, rows, *, gradient_epsilon=1e-6, verify=False):
    """Compute two directional projections for each negative at one frozen snapshot.

    The first pass accumulates the mean chosen gradient and immediately stores
    the paired projections on CPU. The second uses the common mean direction.
    Memory holds a few parameter-sized vectors and one completion's activation.
    """
    if not rows:
        raise ValueError('Cannot weight an empty preference pool')
    # Forward- and reverse-mode use different matmul decompositions. Disable
    # reduced-precision float32 matmul for a comparable projection audit.
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    scorer = CompletionScorer(model)
    params = OrderedDict(scorer.named_parameters())
    device = next(iter(params.values())).device
    running = OrderedDict((n,torch.zeros_like(v)) for n,v in params.items())
    pair_dots = []
    checks = []
    begin = time.monotonic()
    for index,row in enumerate(rows):
        chosen = completion_inputs(row,'chosen',device)
        rejected = completion_inputs(row,'rejected',device)
        direction = chosen_direction(scorer,params,chosen,gradient_epsilon)
        for name in params:
            running[name].add_(direction[name],alpha=1/len(rows))
        dots = projections(scorer,params,rejected,direction)
        if verify and index==0:
            checks = verify_projection(scorer,params,rejected,direction,dots)
        pair_dots.append(dots.cpu())
        del direction,dots
    pair_seconds = time.monotonic()-begin
    result = []
    for row,paired in zip(rows,pair_dots,strict=True):
        rejected = completion_inputs(row,'rejected',device)
        dataset_dots = projections(scorer,params,rejected,running).cpu()
        weights = make_weights(paired,dataset_dots)
        result.append(weights.tolist())
    return result,dict(pairs=len(rows),paired_seconds=pair_seconds,seconds=time.monotonic()-begin,
                       parameter_count=sum(p.numel() for p in params.values()),explicit_checks=checks)


def preference_loss(chosen, rejected, reference_chosen, reference_rejected, weights, beta):
    """Return loss, corrected margin and both log ratios from scoped token vectors."""
    if rejected.shape!=reference_rejected.shape or rejected.shape!=weights.shape:
        raise ValueError('Frozen weights must align with rejected completion tokens')
    if chosen.shape!=reference_chosen.shape:
        raise ValueError('Policy/reference chosen response lengths differ')
    if not math.isfinite(beta) or beta<=0:
        raise ValueError('Expected a positive DPO beta')
    good = (chosen-reference_chosen).sum()
    bad = ((rejected-reference_rejected)*weights.detach()).sum()
    return -F.logsigmoid(beta*(good-bad)),good-bad,good,bad
