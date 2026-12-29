"""Named comparisons keep the 1A defaults intact for omitted parameters."""


def settings(name):
    """Map a trial name to engine overrides and ordered logprob requests."""
    if name == 'matched_128':
        return settings('matched_baseline') | dict(seqs=128)
    if name == 'matched_baseline':
        # Repeat the original eager 1A settings. Seed 42 absorbs first-use work.
        return dict(seqs=64, eager=True, scores=[5]*4, panels=[42, 142, 242, 342])
    # The first full panel absorbs shape-specific startup. Alternate order
    # within each subsequent pair and keep prompt seeds identical across arms.
    if name in ('final_eager', 'final_graph'):
        return dict(seqs=128, eager=name == 'final_eager', scores=[0]*7,
                    panels=[42, 142, 142, 242, 242, 342, 342], long_first=[2, 3, 6])
    overrides = {
        'scores': dict(scores=[5, 0, 0, 5]),
        'graphs': dict(eager=False),
        'eager64': {},
        'eager128': dict(seqs=128),
        'eager256': dict(seqs=256),
        'eager512': dict(seqs=512),
        'tokens2048': dict(seqs=128, tokens=2048),
        'tokens8192': dict(seqs=128, tokens=8192),
        'tokens16384': dict(seqs=128, tokens=16384),
        'automatic': dict(seqs=128, blocks=None),
    }
    # A second batch reveals any shape-specific initialization in the first.
    return dict(scores=[0, 0]) | overrides[name]
