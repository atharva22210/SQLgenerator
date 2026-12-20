"""Native-vocabulary conditional KL on detached, sampled response prefixes."""
import torch


def response_terms(student, reference, prompt_ids, response_ids, completed, eos_id):
    """Return response logP SUM and conditional KL SUM, two scalar tensors.

    At each actual response position, including true EOS when sampled, compare
    full next-token distributions student || original SFT. Both models have the
    same tokenizer. Prefix IDs are fixed rollout data: no gradient through the
    sampling process or reference weights. This is a local conditional-KL
    regularizer, not an exact gradient of sequence-distribution KL.

    Truncated paths keep their actual final token; no EOS is fabricated. Prompt
    and padding positions are never targets. The caller averages these sequence
    sums across all eight paths, preserving equal trajectory weighting.
    """
    prompt, response = tuple(prompt_ids), tuple(response_ids)
    if not prompt or not response:
        raise ValueError('Nonempty prompt and response required')
    if completed:
        if response[-1] != eos_id or eos_id in response[:-1]:
            raise ValueError('Invalid true EOS boundary')
    elif eos_id in response:
        raise ValueError('Truncated response contains EOS')
    if any(p.requires_grad for p in reference.model.parameters()):
        raise ValueError('Reference must be frozen')
    prefixes = prompt + response[:-1]
    with torch.no_grad(), reference.autocast():
        ref_hidden = reference._hidden(prefixes)[len(prompt)-1:]
    with student.autocast():
        hidden = student._hidden(prefixes)[len(prompt)-1:]
        targets = torch.tensor(response, device=student.device, dtype=torch.long)
        logp = hidden.new_zeros((), dtype=torch.float32)
        kl = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, len(response), student.head_chunk):
            stop = start + student.head_chunk
            lp = student._head(hidden[start:stop]).float().log_softmax(-1)
            with torch.no_grad(), reference.autocast():
                ref_lp = reference._head(ref_hidden[start:stop]).float().log_softmax(-1)
            if lp.shape != ref_lp.shape:
                raise ValueError('Reference and student vocabulary/positions differ')
            logp = logp + lp.gather(-1, targets[start:stop, None]).sum()
            kl = kl + (lp.exp() * (lp - ref_lp)).sum()
    return logp, kl
