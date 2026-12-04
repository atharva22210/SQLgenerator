"""Allocate whole updates at equal estimated training FLOPs."""
from dataclasses import dataclass, replace
import math
import random

from Scaling.pretraining_scaling.recipe import model_recipe

BATCH = 32768
COMPUTE = {'c1': 2e15, 'c2': 6e15, 'c3': 1.8e16}
GRID = {'c1': ('4x128', '9x256', '13x384'), 'c2': ('4x128', '9x256', '13x384'),
        'c3': ('9x256', '13x384', '16x384')}
EDGES = {'c1': ('3x128', '16x384'), 'c2': ('3x128', '16x384'),
         'c3': ('4x128', '19x384')}


def candidates(rung):
    """Keep the later midpoint separate from the original three-shape comparison."""
    midpoint = ('6x192',) if rung == 'c2' else ()
    return GRID[rung] + EDGES[rung] + midpoint


@dataclass(frozen=True)
class PackedSample:
    """Counts over full training rows. A row of length T projects T−1 positions."""
    tokens: int
    positions: int
    pairs: int


def sample_packing(corpus, pad_id, microbatches=16):
    """Sample seed-1 SQL40 packed training rows on CPU for the FLOP estimate."""
    from data.dataloader import make_batch
    rng = random.Random(1)
    tokens = positions = pairs = 0
    for _ in range(microbatches):
        batch = make_batch(corpus, mode='masked_pack', batch_size=4, seq_len=4096,
                           sql_fraction=0.4, pad_id=pad_id, rng=rng)
        tokens += batch.non_pad_tokens
        positions += 4 * 4095
        pairs += sum(n * (n + 1) // 2 for n in batch.attention_layout.sequence_lengths)
    if tokens != microbatches * 4 * 4096 or not tokens:
        raise ValueError('Compute audit expects fully occupied packed rows')
    return PackedSample(tokens, positions, pairs)


def allocation(shape, reference_lr, sample):
    """Return recipe, total trainable N, FLOP terms per input token and endpoint updates."""
    layers, width = map(int, shape.split('x'))
    config = model_recipe(layers, width, reference_lr * math.sqrt(13 / layers))
    blocks = layers * (3 * width**2 + 3 * width * config.ffn_dim)
    vocab = 32768 * width
    norms = width + layers * (2 * width + 2 * (width // config.n_heads))
    # Dense matmul forward + two backward matmuls cost six FLOPs per weight.
    # The checkpointed vocabulary projection also runs a second forward (+2).
    terms = dict(blocks=6 * blocks, vocabulary=8 * vocab * sample.positions / sample.tokens,
                 attention=12 * layers * width * sample.pairs / sample.tokens)
    updates = {name: round(c / (sum(terms.values()) * BATCH)) for name, c in COMPUTE.items()}
    return config, blocks + vocab + norms, terms, updates


def decay_config(config, updates):
    """Map one endpoint to integral WSD phases. Stable history ends at fork."""
    decay = round(0.15 * updates)
    fork = updates - decay
    if fork <= 20 or decay < 1:
        raise ValueError('Endpoint too short for warmup and decay')
    return replace(config, max_steps=updates, warmup_steps=20,
                   wsd_stable_frac=(fork - 20) / updates, wsd_decay_frac=decay / updates), fork
