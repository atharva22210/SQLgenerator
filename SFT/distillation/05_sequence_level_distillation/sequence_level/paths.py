"""Search tokenizations of fixed bytes, never alternate SQL answers."""
from dataclasses import dataclass
import math
import torch
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

BYTE_DECODER={v:k for k,v in bytes_to_unicode().items()}

class InvalidText(ValueError):
    """A response cannot be scored as the requested complete text event."""

class VocabularyIndex:
    """Byte trie built once per tokenizer, including partial UTF-8 tokens.

    Non-text controls are excluded. Project response tags (<sql>, <think>,
    etc.) are deliberately allowed: although marked special by our tokenizer,
    they are literal response text. Unknown controls fail instead of acquiring
    an invented textual meaning. No decode/strip/normalization is used here.
    """
    def __init__(self,tokenizer,eos_id,text_specials=('<think>','</think>','<sql>','</sql>')):
        if not isinstance(eos_id,int) or eos_id not in tokenizer.get_vocab().values():
            raise ValueError('An explicit tokenizer EOS ID is required')
        self.tokenizer=tokenizer;self.eos_id=eos_id;self.trie={};self.pieces={}
        special=set(tokenizer.all_special_ids)
        for token,idx in tokenizer.get_vocab().items():
            if idx==eos_id:continue
            if idx in special:
                if token not in text_specials:continue
                piece=token.encode('utf8')
            else:
                try:piece=bytes(BYTE_DECODER[c] for c in token)
                except KeyError as exc:raise ValueError('Only validated ByteLevel BPE is supported') from exc
            if not piece:raise ValueError('Zero-byte vocabulary token')
            self.pieces[idx]=piece;node=self.trie
            for byte in piece:node=node.setdefault(byte,{})
            node.setdefault(None,[]).append(idx)

    def matching(self,target,offset):
        """Return all vocabulary IDs matching remaining target bytes exactly."""
        node=self.trie;result=[]
        for byte in target[offset:]:
            if byte not in node:break
            node=node[byte];result.extend(node.get(None,()))
        return result

    def raw_bytes(self,path):
        try:return b''.join(self.pieces[x] for x in path)
        except KeyError as exc:raise InvalidText('Non-text control in response path') from exc

    def canonical(self,target):
        try:text=target.decode('utf8',errors='strict')
        except UnicodeDecodeError as exc:raise InvalidText('Response is not valid UTF-8') from exc
        ids=tuple(self.tokenizer.encode(text,add_special_tokens=False))
        if self.raw_bytes(ids)!=target:raise InvalidText('Canonical encoding changes response bytes')
        return ids

@dataclass(frozen=True)
class PathScore:
    ids: tuple
    log_probability: float

@dataclass(frozen=True)
class TextMass:
    paths: tuple
    log_mass: float
    canonical_log_probability: float
    sampled_log_probability: float | None
    discovered_paths: int


def logsumexp(values):
    if not values:raise InvalidText('No complete tokenization paths')
    m=max(values)
    if not math.isfinite(m):raise InvalidText('Nonfinite path probability')
    return m+math.log(sum(math.exp(x-m) for x in values))


@torch.no_grad()
def estimate_text_log_probability(scorer,index,prompt_ids,target_text,num_paths=3,
                                  beam_width=16,required_paths=(),search=True):
    """Approximate log P(exact text followed by EOS) from distinct paths.

    scorer.next_log_probs(histories) returns FULL-vocabulary log-softmax rows,
    never candidate-renormalized probabilities. scorer.path_log_prob scores a
    complete content path plus EOS. Detached beam selection retains independent
    token histories even at the same byte offset. Completed paths include each
    path's own EOS score before ranking. Canonical and required paths are always
    scored, but may fall outside the returned top K. K=1 search is distinct from
    canonical-only scoring. Beam pruning is approximate, with no global optimum
    guarantee. Caller must clear model caches between responses/weight updates.
    """
    if num_paths<1 or beam_width<num_paths:raise ValueError('Invalid path search width')
    target=target_text.encode('utf8') if isinstance(target_text,str) else target_text
    canonical=index.canonical(target)
    required=[tuple(p) for p in required_paths]
    for path in required:
        if index.raw_bytes(path)!=target:raise InvalidText('Required path changes target bytes')
    candidates={canonical,*required};finished={}
    if search:
        active=[((),0,0.)]
        # Every ordinary token consumes >=1 byte. Completed paths are retained
        # separately so shorter tokenizations are not lost to a depth-based beam.
        for _ in range(len(target)+1):
            active=[state for state in active if len(prompt_ids)+len(state[0])<=getattr(scorer,'context',float('inf'))]
            if not active:break
            rows=scorer.next_log_probs([tuple(prompt_ids)+ids for ids,_,_ in active])
            extensions=[]
            for (ids,offset,score),probs in zip(active,rows,strict=True):
                if offset==len(target):
                    finished[ids]=score+float(probs[index.eos_id]);continue
                matches=index.matching(target,offset)
                # At most beam_width children of any parent can survive global
                # pruning. This bounds Python objects without changing the beam.
                matches=sorted(matches,key=lambda x:float(probs[x]),reverse=True)[:beam_width]
                for token in matches:
                    extensions.append((ids+(token,),offset+len(index.pieces[token]),score+float(probs[token])))
            active=sorted(extensions,key=lambda x:(-x[2],x[0]))[:beam_width]
        candidates.update(finished)
    scores={}
    for path in candidates:
        value=finished.get(path)
        if value is None:value=float(scorer.path_log_prob(prompt_ids,path,index.eos_id))
        if not math.isfinite(value):raise InvalidText('Nonfinite completed path score')
        scores[path]=value
    if not search:
        # Canonical mode may use an actual sampled path on the source model.
        # The caller supplies that choice explicitly; no hidden path search.
        chosen=required[0] if required else canonical
        selected=[PathScore(chosen,scores[chosen])]
    else:
        selected=[PathScore(p,v) for p,v in sorted(scores.items(),key=lambda x:(-x[1],x[0]))[:num_paths]]
    return TextMass(tuple(selected),logsumexp([p.log_probability for p in selected]),
                    scores[canonical],scores[required[0]] if required else None,len(scores))
