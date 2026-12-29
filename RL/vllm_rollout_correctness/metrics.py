"""Token-level measurements on shared prefixes. No model or optimizer state."""
import torch


def example(prompt, response, pad=0):
    """Return shifted input, target and loss mask vectors with pad extra positions.

    The last prompt token predicts the first answer. Lengths distinguish real
    EOS (ID zero) from right padding with the same ID.
    """
    if not prompt or not response or pad < 0 or 0 in response[:-1]:
        raise ValueError('Invalid sequence boundary')
    sequence = torch.tensor(prompt + response + [0]*pad)
    positions = torch.arange(1, len(sequence))
    mask = (positions >= len(prompt)) & (positions < len(prompt)+len(response))
    return sequence[:-1], sequence[1:], mask


def compare(native, hf, targets, record):
    """Compare two [response length, vocabulary] tensors to sampled vLLM scores.

    Return one vector per metric so long responses contribute proportionally
    to the number of training targets, not to the number of prompts.
    """
    logits = [native.float(), hf.float()]
    logp = [x.log_softmax(-1) for x in logits]
    chosen = [x.gather(1, targets[:, None]).squeeze(1) for x in logp]
    chosen.append(torch.tensor(record['lp'], device=native.device))
    top = [x.topk(5).indices for x in logits]
    top.append(torch.tensor(record['top'], device=native.device))
    if top[2].shape != top[0].shape or chosen[2].shape != targets.shape:
        raise ValueError('Incomplete sampler scores')
    delta = (logits[0]-logits[1]).abs()
    result = dict(mean_logits=delta.mean(1), max_logits=delta.amax(1),
                  kl=(logp[0].exp()*(logp[0]-logp[1])).sum(1),
                  ratio=(chosen[0]-chosen[2]).exp())
    for key, i, j in [('native_hf',0,1), ('hf_sampler',1,2), ('native_sampler',0,2)]:
        result[key+'_greedy'] = (top[i][:,0] == top[j][:,0]).float()
        result[key+'_overlap'] = (top[i][:,:,None] == top[j][:,None,:]).any(2).float().mean(1)
        result[key+'_error'] = (chosen[i]-chosen[j]).abs()
    return result


def summarize(parts):
    """Pool per-response vectors and return scalar diagnostics plus histogram data."""
    data = {k: torch.cat([p[k] for p in parts]).cpu().double() for k in parts[0]}
    if not all(torch.isfinite(x).all() for x in data.values()):
        raise ValueError('Nonfinite measurement')
    out = {}
    for key, x in data.items():
        if key.endswith('_error'):
            out[key] = [x.mean().item(), x.quantile(.99).item(), x.max().item()]
        else:
            out[key] = x.max().item() if key == 'max_logits' else x.mean().item()
    r = data['ratio']
    out.update(quantiles=[r.quantile(p).item() for p in (0., .01, .5, .99, 1.)],
               sd=r.std(correction=0).item(), tokens=len(r),
               outside=[int(((r < lo) | (r > hi)).sum()) for lo, hi in ((.95,1.05),(.8,1.2))])
    return out, r.tolist()
