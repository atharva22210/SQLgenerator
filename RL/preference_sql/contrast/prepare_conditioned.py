"""Prepare compatible natural reasoning prefixes on the CPU."""
from hashlib import sha256
import json
from pathlib import Path
import re

from tokenizers import Tokenizer

from .pairing import THINK, compatible, query_ast, repair_pair
from .settings import CONDITIONED_LOCAL, LOCAL

WORDS=re.compile(r"[a-zA-Z]+")
FIRST_SENTENCE=re.compile(r"^([^\n]+?[.!?])(?:\s|$)")


def natural_prefix(tokenizer, case, group):
    """Keep a model-written opening sentence before any incompatible plan.

    We use the exact same shortened prefix for the new sampled SQL and the
    authored SQL. The old wrong continuation is never moved under new context.
    """
    candidates=[]
    ref=query_ast(case['reference_sql'])
    topic=set(WORDS.findall(case['question'].casefold()))-{'the','a','how','is','and','for','with','what','of','to','in','are'}
    for a in group['answers']:
        old=tokenizer.decode(a['ids'],skip_special_tokens=False)
        thinking=THINK.search(old)
        if not thinking:
            continue
        first=FIRST_SENTENCE.search(thinking[1].strip())
        if not first:
            continue
        sentence=first[1]
        words=set(WORDS.findall(sentence.casefold()))
        if len(words)<6 or not words & topic or not compatible(sentence,case['question'],ref,ref):
            continue
        ids=tokenizer.encode(sentence,add_special_tokens=False).ids
        if len(ids)>40:
            continue
        candidates.append((a['reward']!=1,len(ids),sentence))
    if not candidates:
        return None
    return min(candidates)[2]


def main():
    raw=Path(LOCAL).read_bytes()
    bundle=json.loads(raw)
    cases={r['example_id']:r for r in bundle['rows']}
    original={r['example']:r for f in sorted((Path(LOCAL).parent/'mined').glob('lane-*/part-*.json'))
              for r in json.loads(f.read_text())}
    tokenizer=Tokenizer.from_file('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    deck=[]
    for prompt in bundle['prompts']:
        case=cases[prompt['example']]
        if case['split']!='train' or case['bucket']=='replay' or prompt['budget']=='zero':
            continue
        prior=original[prompt['example']]
        if any(repair_pair(tokenizer,case,prior,dict(a,draw=i)) for i,a in enumerate(prior['answers'])):
            continue
        sentence=natural_prefix(tokenizer,case,prior)
        if sentence is not None:
            prefix=f"<budget>{prompt['budget']}</budget>\n<think>\n{sentence}\n</think>\n<sql>\n"
            deck.append(dict(prompt,prefix=tokenizer.encode(prefix,add_special_tokens=False).ids,
                             original_thinking_sentence=sentence))
    Path(CONDITIONED_LOCAL).write_text(json.dumps(dict(candidate_sha256=sha256(raw).hexdigest(),panel=deck))+'\n')
    print('Prepared',len(deck),'conditional prompts')


if __name__=='__main__':
    main()
