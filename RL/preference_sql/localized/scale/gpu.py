"""Mine step-8 predictions and run a single localized preference arm."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import modal

from RL.baseline_goldilocks.common import TOKENIZER, volume, write_json
from RL.full_cycle.plan import CAPS
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.contrast.evaluate import evaluate_checkpoint
from RL.preference_sql.contrast.train import train_policy
from RL.preference_sql.mined.evaluate import load_sampler
from RL.preference_sql.settings import INITIAL
from .settings import MOUNT, OUTPUT, PAYLOAD, TARGET, lane_index

app = modal.App('sqlgen-sft1-localized-dpo-1000-gpu')

THOUGHT = re.compile(r'<think>\s*([^<]*)')
SENTENCES = re.compile(r'(?<=[.!?])\s+|[\r\n]+')
WORDS = re.compile(r"\b[\w'-]+\b")


def first_thought(tokenizer, alternatives):
    """Recover a short opening written by step 8, before SQL-specific plans."""
    for seq in alternatives:
        text = tokenizer.decode(seq,skip_special_tokens=False)
        match = THOUGHT.search(text)
        if match is None:
            continue
        sentence = SENTENCES.split(match[1].strip(),maxsplit=1)[0].strip()
        words = list(WORDS.finditer(sentence))
        if len(words) < 5 or re.search(r'\bSELECT\s|\bFROM\s',sentence,re.I):
            continue
        length = len(tokenizer.encode(sentence,add_special_tokens=False).ids)
        if length > 32:
            sentence = sentence[:words[min(11,len(words)-1)].end()].strip(' ,:;')
        if 4 <= len(tokenizer.encode(sentence,add_special_tokens=False).ids) <= 32:
            return sentence
    return None


def generate(llm, panel, *, samples, bump=0, prefix=None, capped=False):
    """Sample actual token IDs, retaining any supplied decision prefix verbatim."""
    from vllm import SamplingParams

    options, inputs = [], []
    for i,item in enumerate(panel):
        history = prefix[i] if prefix else []
        cap = CAPS[item['budget']] - len(history)
        if capped and item['budget'] == 'high':
            cap = min(cap,160)
        options.append(SamplingParams(n=samples,temperature=1.,top_p=1.,top_k=-1,
                                      seed=item['seed']+bump,max_tokens=cap,
                                      stop_token_ids=[0],detokenize=False))
        inputs.append(dict(prompt_token_ids=item['ids']+history))
    outputs = llm.generate(inputs,options,use_tqdm=False)
    return [[(prefix[i] if prefix else []) + list(r.token_ids)
             for r in sorted(item.outputs,key=lambda r:r.index)] for i,item in enumerate(outputs)]


def groups_for(panel, predictions, mode):
    return [dict(example=item['example'],budget=item['budget'],
                 answers=[dict(ids=ids,sample_mode=mode) for ids in samples])
            for item,samples in zip(panel,predictions,strict=True)]


def anchored_deck(panel, generated, have, tokenizer, *, anchored):
    """Re-sample a complete suffix after natural thinking and an optional SQL stem.

    A verified stem is shared across sibling alternatives from its family. The
    suffix is produced by the model at temperature 1. No wrong SQL is authored
    or patched into the rejected response.
    """
    batch, prefixes = [], []
    for item, attempts in zip(panel,generated,strict=True):
        if item['example'] in have:
            continue
        budget = item['budget']
        thought = None if budget == 'zero' else first_thought(tokenizer,attempts)
        if thought is None and budget != 'zero':
            continue
        prefix = f'<budget>{budget}</budget>\n'
        if thought is not None:
            prefix += f'<think>\n{thought}\n</think>\n'
        prefix += '<sql>\n'
        if anchored:
            prefix += item['sql_anchor']
        encoded = tokenizer.encode(prefix,add_special_tokens=False).ids
        if len(encoded)+16 < CAPS[budget]:
            batch.append(item)
            prefixes.append(encoded)
    return batch,prefixes


@app.function(image=runtime.add_local_file(str(PAYLOAD),str(MOUNT)),gpu='A10',cpu=(2,4),memory=16384,
              timeout=2600,startup_timeout=420,volumes={'/vol':volume},retries=0,
              single_use_containers=True,max_containers=4)
def mine(score, receipt, lane, lanes, wave, limit=0):
    """Save native-proven pairs and screening counts in resumable shards."""
    from tokenizers import Tokenizer

    volume.reload()
    raw = MOUNT.read_bytes()
    if sha256(raw).hexdigest() != receipt['candidate_sha256']:
        raise ValueError('Mining and native fixtures have different candidate identity')
    panels = [r for r in json.loads(raw)['prompts']
              if r['wave'] == wave and lane_index(r['example'],lanes) == lane]
    if limit:
        panels = panels[:limit]
    dest = OUTPUT / ('smoke' if limit else f'wave-{wave}') / f'lane-{lane:02}'
    llm,_ = load_sampler(INITIAL)
    tokenizer = Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    start = time.monotonic()
    count, modes = 0, Counter()
    for off in range(0,len(panels),32):
        if time.monotonic()-start>2300:
            raise TimeoutError('Mining exceeded its per-worker bound')
        path = dest/f'part-{off:04}.json'
        panel = panels[off:off+32]
        if not path.exists():
            free = generate(llm,panel,samples=3,capped=True)
            accepted, counts = score.remote(groups_for(panel,free,'free'))
            have = {r['example_id'] for r in accepted}
            subset,prefixes = anchored_deck(panel,free,have,tokenizer,anchored=True)
            if subset:
                new = generate(llm,subset,samples=8,bump=113_009,prefix=prefixes)
                extra, screened = score.remote(groups_for(subset,new,'decision_prefix'))
                accepted.extend(extra)
                counts.update({f'decision_{k}':v for k,v in screened.items()})
                have.update(r['example_id'] for r in extra)
            # A small fallback recovers failures that need a less restrictive
            # SQL context. Both responses still share the same natural thought.
            subset,prefixes = anchored_deck(panel,free,have,tokenizer,anchored=False)
            if subset and wave == 1:
                new = generate(llm,subset,samples=4,bump=187_310,prefix=prefixes)
                extra, screened = score.remote(groups_for(subset,new,'natural_prefix'))
                accepted.extend(extra)
                counts.update({f'resampled_{k}':v for k,v in screened.items()})
            write_json(path,dict(candidate_sha256=receipt['candidate_sha256'],
                                 panel=[r['example'] for r in panel],pairs=accepted,counts=counts))
            volume.commit()
        saved = json.loads(path.read_text())
        if saved['candidate_sha256']!=receipt['candidate_sha256'] or saved['panel']!=[r['example'] for r in panel]:
            raise ValueError('Cached mining part belongs to another candidate release')
        count+=len(saved['pairs'])
        modes.update(r['sample_mode'] for r in saved['pairs'])
        print('SCALE_MINING',wave,lane,min(off+32,len(panels)),len(panels),count,dict(modes),flush=True)
    result=dict(wave=wave,lane=lane,rows=len(panels),pairs=count,modes=dict(modes),
                candidate_sha256=receipt['candidate_sha256'],native=receipt)
    write_json(dest/'finished.json',result)
    volume.commit()
    return result


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=1750,
              startup_timeout=420,volumes={'/vol':volume},retries=0,single_use_containers=True)
def train_scaled(identity):
    """Use the prior local objective and optimizer on precisely TARGET pairs."""
    volume.reload()
    raw = (OUTPUT/'selection.json').read_bytes()
    selection = json.loads(raw)
    if sha256(raw).hexdigest()!=identity or selection['audit']['selected_pairs']!=TARGET:
        raise ValueError('The learner requires exactly the frozen native-audited pairs')
    return train_policy('local_dpo',identity,selection['rows'],OUTPUT,
                        checkpoint_steps=(13,),max_steps=200,timeout_seconds=1550)


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=1750,
              startup_timeout=420,volumes={'/vol':volume},retries=0,max_containers=4,
              single_use_containers=True)
def evaluate_scaled(score, training, checkpoint_name, lane):
    """Evaluate the step-13 and final checkpoints on the original panel."""
    volume.reload()
    checkpoint = OUTPUT/'arms'/'local_dpo'/f'{checkpoint_name}.pt'
    selection = OUTPUT/'selection.json'
    if (str(checkpoint) not in training['checkpoints'] or
            sha256(selection.read_bytes()).hexdigest()!=training['identity']['selection_sha256']):
        raise ValueError('Evaluation checkpoint or selection identity changed')
    dest = checkpoint.parent/'validation'/checkpoint_name/f'lane-{lane:02}'
    return dict(evaluate_checkpoint(score,training,checkpoint,selection,dest,lane,2),
                checkpoint=checkpoint_name)
