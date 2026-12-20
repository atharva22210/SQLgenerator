"""Native/HF causal adapters: response-only scoring and independent KV states."""
from collections import OrderedDict
from contextlib import nullcontext
import copy
import torch
from .paths import InvalidText

class CausalScorer:
    """Wrap native Transformer or HF CausalLM without projecting prompt logits.

    Native uses full-history recomputation, its existing public encoder and tied
    readout. HF reuses a bounded LRU of KV prefixes for beam/rollout inference.
    A cached state is deep-copied before a branch extends it; siblings never
    mutate shared DynamicCache storage. Cache entries must be cleared after an
    optimizer update. Dropout is always disabled, including gradient scoring.
    """
    def __init__(self,model,native=False,context=4096,cache_entries=32,head_chunk=64):
        self.model=model;self.native=native;self.context=context
        self.cache_entries=cache_entries;self.head_chunk=head_chunk;self.cache=OrderedDict()
        self.model.eval()
        for module in model.modules():
            if isinstance(module,torch.nn.Dropout):module.p=0.

    @property
    def device(self):return next(self.model.parameters()).device

    def autocast(self):
        return torch.autocast('cuda',dtype=torch.bfloat16) if self.device.type=='cuda' else nullcontext()

    def clear(self):self.cache.clear()

    def _hidden(self,ids):
        if len(ids)>self.context or not ids:raise InvalidText('Causal context exceeded or empty')
        values=torch.tensor([ids],device=self.device,dtype=torch.long)
        if self.native:return self.model.forward_hidden(values)[0]
        return self.model.model(input_ids=values,use_cache=False,return_dict=True).last_hidden_state[0]

    def _head(self,hidden):
        return self.model._vocabulary_logits(hidden) if self.native else self.model.lm_head(hidden)

    @torch.no_grad()
    def next_log_probs(self,histories):
        """Full-vocabulary next-token log probabilities, returned on CPU.

        HF histories keep separate KV states even for equal decoded byte offsets.
        The prompt is encoded once when prefixes stay in the cache. Sequential
        calls bound peak memory; differentiable path scoring chunks head logits.
        """
        rows=[]
        # Native beam histories at one search depth have equal token lengths.
        # Batch those compatible full-history encodes; no [B,T,V] tensor.
        fresh=list(dict.fromkeys(tuple(h) for h in histories if tuple(h) not in self.cache))
        if self.native and self.cache_entries:
            by_length={}
            for h in fresh:by_length.setdefault(len(h),[]).append(h)
            with self.autocast():
                for length,group in by_length.items():
                    if not 0<length<=self.context:raise InvalidText('Invalid scoring context')
                    for start in range(0,len(group),8):
                        chunk=group[start:start+8]
                        ids=torch.tensor(chunk,device=self.device,dtype=torch.long)
                        hidden=self.model.forward_hidden(ids)[:,-1]
                        probabilities=self._head(hidden).float().log_softmax(-1).cpu()
                        if not torch.isfinite(probabilities).all():raise FloatingPointError('Nonfinite next-token probabilities')
                        for key,value in zip(chunk,probabilities,strict=True):
                            self.cache[key]=(value,None)
            # Do not evict until the current beam has consumed all its rows.
        with self.autocast():
            for history in histories:
                key=tuple(history)
                if len(key)>self.context or not key:raise InvalidText('Invalid scoring context')
                if key in self.cache:
                    self.cache.move_to_end(key);rows.append(self.cache[key][0]);continue
                state=None
                if self.native:
                    hidden=self._hidden(key)[-1]
                else:
                    parent=self.cache.get(key[:-1])
                    kwargs={}
                    if parent is not None and parent[1] is not None:
                        kwargs['past_key_values']=copy.deepcopy(parent[1]);values=key[-1:]
                    else:values=key
                    output=self.model.model(input_ids=torch.tensor([values],device=self.device),
                        use_cache=True,return_dict=True,**kwargs)
                    hidden=output.last_hidden_state[0,-1];state=output.past_key_values
                probabilities=self._head(hidden).float().log_softmax(-1).cpu()
                if not torch.isfinite(probabilities).all():raise FloatingPointError('Nonfinite next-token probabilities')
                rows.append(probabilities)
                if self.cache_entries:
                    self.cache[key]=(probabilities,state)
                    while len(self.cache)>self.cache_entries:self.cache.popitem(last=False)
        while len(self.cache)>self.cache_entries:self.cache.popitem(last=False)
        return rows

    def path_log_prob(self,prompt_ids,content_ids,eos_id):
        """Differentiable SUM of response log probabilities, including real EOS.

        Prompt [P] plus content [R] supplies predictors P-1 .. P+R-1 for
        content+EOS [R+1]. Padding and prompt targets never enter the sum.
        No vocabulary alignment or response-length normalization is performed.
        """
        prompt=tuple(prompt_ids);content=tuple(content_ids)
        if not prompt:raise ValueError('Empty conditioning prompt')
        with self.autocast():
            hidden=self._hidden(prompt+content)
            target=torch.tensor(content+(eos_id,),device=self.device,dtype=torch.long)
            predictors=hidden[len(prompt)-1:]
            total=hidden.new_zeros((),dtype=torch.float32)
            for start in range(0,len(target),self.head_chunk):
                logits=self._head(predictors[start:start+self.head_chunk]).float()
                ids=target[start:start+self.head_chunk]
                total=total+logits.log_softmax(-1).gather(-1,ids[:,None]).sum()
            return total
