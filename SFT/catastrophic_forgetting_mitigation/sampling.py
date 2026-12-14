"""Deterministic token-share replay without concatenating unrelated examples."""
import json
import random
from pathlib import Path


def upgrade_first_epoch_state(state):
    """Align unused RNG draws only when no past high-example order can change.

    Legacy first-epoch checkpoints still have the exact post-initial-shuffle
    RNG state. Verify BOTH that state and the permutation. Advancing the RNG
    by two draws per already-seen row then reproduces the historical trainer's
    future reshuffles without changing any example that produced the weights.
    Later legacy epochs are rejected rather than silently mixing recipes.
    """
    recipe = 'token_deficit_naive_high_order_v1'
    if state.get('recipe') == recipe: return state
    if state.get('recipe') is not None: raise ValueError('Unknown sampling recipe')
    rng = random.Random(42)
    order = list(range(len(state['order'])))
    rng.shuffle(order)
    if state['order'] != order or state['rngs']['high'] != rng.getstate():
        raise ValueError('Legacy checkpoint has passed its first epoch; cannot change historical example order')
    for _ in range(state['cursor']):
        rng.random()
        rng.random()
    updated = dict(state,recipe=recipe,rngs=dict(state['rngs']))
    updated['rngs']['high'] = rng.getstate()
    return updated


class ReplaySampler:
    """Track source-token deficits rather than treating documents as equal size.

    One selected document is consumed whole. Source totals therefore approach
    requested token shares within approximately a document, not exact examples.
    Independent source RNGs keep high-example order fixed across replay arms.
    """
    def __init__(self, spec, high, low, direct, abstention, pretrain_path=None):
        self.spec = spec
        self.high = sorted(high, key=lambda r:r['example_id'])
        self.low = sorted(low, key=lambda r:r['example_id'])
        self.direct = sorted(direct.values(), key=lambda r:r['example_id'])
        self.abstention = abstention
        self.anchors = sorted(abstention['abstention','zero'])
        self.pretrain = json.loads(Path(pretrain_path).read_text()) if spec['pretrain'] else []
        if spec['pretrain'] and not self.pretrain:
            raise ValueError('Pretraining replay requires a verified original-corpus pool')
        self.rngs = {name:random.Random(42) for name in ('high','old','pretrain')}
        self.order = list(range(len(self.high)))
        self.rngs['high'].shuffle(self.order)
        self.cursor = 0
        self.tokens = dict(high=0, old=0, pretrain=0)

    def next(self):
        """Return a complete row and update durable source input-token counters."""
        total = sum(self.tokens.values())
        sources = [name for name in self.tokens if self.spec[name]>0]
        source = max(sources, key=lambda name:self.spec[name]*(total+1)-self.tokens[name])
        rng = self.rngs[source]
        if source == 'high':
            # The historical high-only trainer consumed two source-choice
            # coins before each SQL row, even when both alternatives had zero
            # probability. Preserve those draws so later epoch reshuffles,
            # not just the first permutation, match the existing baseline.
            rng.random()
            rng.random()
            if self.cursor == len(self.order):
                rng.shuffle(self.order)
                self.cursor = 0
            row = self.high[self.order[self.cursor]]
            self.cursor += 1
        elif source == 'old':
            if rng.random() < .05:
                row = self.abstention['abstention',rng.choice(('zero','low'))][rng.choice(self.anchors)]
            elif rng.random() < .5:
                row = rng.choice(self.direct)
            else:
                row = rng.choice(self.low)
        else:
            row = rng.choice(self.pretrain)
        self.tokens[source] += row['sequence_length']
        return dict(row, replay_source=source)

    def state_dict(self):
        return dict(recipe='token_deficit_naive_high_order_v1', tokens=self.tokens.copy(), order=self.order.copy(), cursor=self.cursor,
                    rngs={name:r.getstate() for name,r in self.rngs.items()})

    def load_state_dict(self, state):
        state = upgrade_first_epoch_state(state)
        if sorted(state['order']) != list(range(len(self.high))):
            raise ValueError('Cannot resume with a changed high-thinking pool')
        self.tokens, self.order, self.cursor = state['tokens'], state['order'], state['cursor']
        for name, rng in self.rngs.items():
            rng.setstate(state['rngs'][name])
