"""Compute pairwise preferences and the supervised anchor from masked SQL tokens."""
import torch
from torch.nn import functional as F


def preference_loss(chosen,rejected,reference_chosen,reference_rejected,chosen_tokens,beta,weight):
    """Return per-pair RPO-style losses and relative margins.

    Inputs with shape [pairs] are summed SQL log probabilities. DPO compares
    whole supervised continuations, while the positive anchor averages within
    each answer so pairs with longer correct SQL do not dominate that term.
    """
    preference,improvement=preference_term(chosen,rejected,reference_chosen,reference_rejected,beta)
    nll=-chosen/chosen_tokens
    return preference+weight*nll,preference,nll,improvement


def preference_term(chosen, rejected, reference_chosen, reference_rejected, beta):
    """Return the DPO penalty and reference-adjusted margin per pair."""
    improvement=(chosen-reference_chosen)-(rejected-reference_rejected)
    return -F.logsigmoid(beta*improvement),improvement


def answer_token_scores(model,rows, *, sides=('chosen','rejected')):
    """Return one log-probability vector per side and pair, in side-major order.

    The target at position `start` uses the hidden state at `start-1`.
    Causal padding comes after every scored token and contributes no loss.
    The shared thinking and role header are context only.
    """
    combined=[]
    starts=[]
    active=[]
    for side in sides:
        for row in rows:
            prompt=row['prompt_ids']
            answer=row[side+'_ids']
            start=row[side+'_start']
            combined.append(prompt+answer)
            starts.append(len(prompt)+start)
            active.append(len(answer)-start)
    width=max(map(len,combined))
    device=next(model.parameters()).device
    ids=torch.tensor([row+[0]*(width-len(row)) for row in combined],device=device)
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        hidden=model.forward_hidden(ids)
        # Work only on the shifted prediction positions that carry loss. A
        # prompt can be much longer than SQL and requires no vocabulary projection.
        selected=torch.cat([hidden[i,start-1:start-1+n] for i,(start,n) in enumerate(zip(starts,active,strict=True))])
        logits=model._vocabulary_logits(selected)
    target=torch.cat([ids[i,start:start+n] for i,(start,n) in enumerate(zip(starts,active,strict=True))])
    token_scores=-F.cross_entropy(logits.float(),target,reduction='none')
    return token_scores.split(active)


def answer_scores(model,rows, *, sides=('chosen','rejected')):
    """Return [sides, pairs] sums and lengths over complete SQL responses."""
    tokens=answer_token_scores(model,rows,sides=sides)
    shape=(len(sides),len(rows))
    totals=torch.stack([chunk.sum() for chunk in tokens]).view(shape)
    return totals,torch.tensor([len(chunk) for chunk in tokens],device=totals.device).view(shape)


def decision_scores(tokens, rows):
    """Sum only the audited competing decision tokens, separately by side.

    Tokens outside these ranges remain valid context. They contribute no
    direct preference gradient. The chosen NLL is computed from the full
    chosen token vectors separately.
    """
    if len(tokens)!=2*len(rows):
        raise ValueError('Decision scores require two complete branch vectors per row')
    totals=[]
    for side in ('chosen','rejected'):
        offset=len(totals)*len(rows)
        values=[]
        for i,row in enumerate(rows):
            start,stop=row['decision_spans'][side]
            branch=tokens[offset+i]
            if not 0<=start<stop<=len(branch):
                raise ValueError('Local decision falls outside its SQL tokens')
            values.append(branch[start:stop].sum())
        totals.append(torch.stack(values))
    return totals
