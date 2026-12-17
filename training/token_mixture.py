"""Whole-example sampling with deterministic non-padding input-token shares."""
import hashlib
import json
import math
import random


class TokenShareSampler:
    """Consume the bucket furthest below its requested cumulative token share.

    pools maps bucket names to complete encoded SFT rows; shares maps those
    names to positive fractions summing to one. A 100-token and a 400-token
    bucket at 50/50 therefore supply about four and one examples respectively.
    Whole rows preserve prompt/answer boundaries, so shares are approximate
    within document-sized overshoot, not exact at every optimizer update.
    Each bucket cycles through shuffled epochs rather than sampling replacement
    rows on every draw. Input and supervised exposure are recorded separately.
    """
    def __init__(self, pools, shares, seed=42):
        if set(pools) != set(shares) or not shares:
            raise ValueError('Pools and shares must have the same nonempty keys')
        if any(not math.isfinite(v) or v <= 0 for v in shares.values()) or not math.isclose(sum(shares.values()), 1., abs_tol=1e-10):
            raise ValueError('Positive token shares must sum to one')
        self.names = sorted(shares)
        self.shares = dict(shares)
        self.pools = {k: sorted(pools[k], key=lambda r: r['example_id']) for k in self.names}
        if any(not rows for rows in self.pools.values()):
            raise ValueError('Every active token bucket needs examples')
        identities = {}
        for name, rows in self.pools.items():
            if len({r['example_id'] for r in rows}) != len(rows):
                raise ValueError('Duplicate example ID in token bucket')
            if any(not 0 < r['supervised_tokens'] < r['sequence_length'] for r in rows):
                raise ValueError('Expected positive assistant and prompt token counts')
            identities[name] = [(r['example_id'], r['sequence_length'], r['supervised_tokens']) for r in rows]
        self.identity = hashlib.sha256(json.dumps(dict(pools=identities, shares=shares, seed=seed), sort_keys=True).encode()).hexdigest()
        self.rngs = {k: random.Random(f'{seed}:{k}') for k in self.names}
        self.orders = {k: list(range(len(self.pools[k]))) for k in self.names}
        for k in self.names:
            self.rngs[k].shuffle(self.orders[k])
        self.cursors = dict.fromkeys(self.names, 0)
        self.tokens = dict.fromkeys(self.names, 0)
        self.supervised = dict.fromkeys(self.names, 0)
        self.examples = dict.fromkeys(self.names, 0)

    def next(self):
        """Return one unchanged encoded row, annotated with its mixture bucket."""
        total = sum(self.tokens.values())
        name = max(self.names, key=lambda k: self.shares[k]*(total+1)-self.tokens[k])
        if self.cursors[name] == len(self.orders[name]):
            self.rngs[name].shuffle(self.orders[name])
            self.cursors[name] = 0
        row = self.pools[name][self.orders[name][self.cursors[name]]]
        self.cursors[name] += 1
        self.tokens[name] += row['sequence_length']
        self.supervised[name] += row['supervised_tokens']
        self.examples[name] += 1
        return dict(row, mixture_bucket=name)

    def state_dict(self):
        """Save counters, epoch permutations and RNGs for the exact next draw."""
        return dict(recipe='sft_input_token_deficit_v1', identity=self.identity,
                    orders={k:list(v) for k,v in self.orders.items()}, cursors=self.cursors.copy(),
                    tokens=self.tokens.copy(), supervised=self.supervised.copy(), examples=self.examples.copy(),
                    rngs={k:r.getstate() for k,r in self.rngs.items()})

    def load_state_dict(self, state):
        """Reject a changed mixture or pool rather than silently changing resume."""
        if state.get('recipe') != 'sft_input_token_deficit_v1' or state['identity'] != self.identity:
            raise ValueError('Token mixture pool or configuration changed')
        for k in self.names:
            if sorted(state['orders'][k]) != list(range(len(self.pools[k]))) or not 0 <= state['cursors'][k] <= len(self.pools[k]):
                raise ValueError('Invalid saved token sampler cursor/order')
        for key in ('orders','cursors','tokens','supervised','examples'):
            setattr(self, key, {k:list(v) if isinstance(v,list) else v for k,v in state[key].items()})
        for k in self.names:
            self.rngs[k].setstate(state['rngs'][k])

    def metrics(self):
        """Return cumulative exposure suitable for logging on the token axis."""
        total = sum(self.tokens.values())
        supervised = sum(self.supervised.values())
        result = {}
        for k in self.names:
            prefix = 'mixture/'+k.replace('/', '_')
            result.update({prefix+'/input_tokens':self.tokens[k], prefix+'/examples':self.examples[k],
                           prefix+'/supervised_tokens':self.supervised[k],
                           prefix+'/input_share':self.tokens[k]/total if total else 0.,
                           prefix+'/supervised_share':self.supervised[k]/supervised if supervised else 0.})
        return result
