"""Reconstruct historical mixture B token exposure without training a model."""
from collections import Counter
import json
from pathlib import Path
import random

import modal
from SFT.sql_finetuning.qwen_sft import train

app = modal.App('sqlgen-mixture-b-exposure-replay')


@app.function(image=train.image, cpu=2, memory=16384, timeout=900, volumes={'/vol':train.volume})
def replay():
    """Replay saved recipe RNG draws, verifying archived totals before reporting.

    This is an accounting reconstruction, not another training experiment.
    Bucket shares are valid only if the exact recorded example and token totals
    are reproduced; a changed recipe or pool fails that check explicitly.
    """
    from training.sft_dataset import iter_examples
    buckets,traces,questions,anchors = train.pools()
    direct = {r['source_id']:r for r in iter_examples(train.SQL,'sql/train/zero')}
    direct_ids = sorted(direct)
    rng = random.Random(42)
    rng.shuffle(questions)
    cursor = tokens = 0
    exposure, examples, supervised = Counter(),Counter(),Counter()
    while tokens < train.TOTAL:
        if rng.random() < .05:
            anchor = rng.choice(anchors)
            row = buckets['abstention',rng.choice(('zero','low','medium'))][anchor]
        elif rng.random() < .25:
            row = direct[rng.choice(direct_ids)]
        else:
            if cursor == len(questions):
                rng.shuffle(questions)
                cursor = 0
            row = traces[questions[cursor]]
            cursor += 1
        key = row['kind']+'/'+row['budget']
        exposure[key] += row['sequence_length']
        examples[key] += 1
        supervised[key] += row['supervised_tokens']
        tokens += row['sequence_length']
    totals = dict(tokens=tokens,
        sql_examples=sum(v for k,v in examples.items() if k.startswith('sql/')),
        abstention_examples=sum(v for k,v in examples.items() if k.startswith('abstention/')),
        sql_tokens=sum(v for k,v in exposure.items() if k.startswith('sql/')),
        abstention_tokens=sum(v for k,v in exposure.items() if k.startswith('abstention/')),
        zero_examples=examples['sql/zero'])
    expected = dict(tokens=8000121,sql_examples=41575,abstention_examples=2138,
                    sql_tokens=7645104,abstention_tokens=355017,zero_examples=10339)
    if totals != expected:
        raise ValueError(f'Historical replay differs: {totals}, expected {expected}')
    result = dict(verified_against_archived_totals=True,totals=totals,examples=dict(examples),
                  input_tokens=dict(exposure),supervised_tokens=dict(supervised),
                  input_shares={k:v/tokens for k,v in exposure.items()})
    path = Path('/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/baseline-exposure.json')
    path.write_text(json.dumps(result,indent=2))
    train.volume.commit()
    print(json.dumps(result,indent=2),flush=True)
    return result
