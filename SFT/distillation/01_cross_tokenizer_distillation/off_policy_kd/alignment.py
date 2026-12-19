"""Strict full-completion alignment around pinned GOLD numerical kernels."""
from types import SimpleNamespace
import torch
from .gold_reference import ULDLoss


def align_offsets(student,teacher):
    """Pair contiguous byte spans; require full coverage including terminal EOS.

    Unlike a positional zip, a teacher token covering bytes [0,4] aligns with
    two student tokens [0,2],[2,4]. A zero-width final span is the EOS event.
    Never silently discard a mismatched suffix or an empty alignment group.
    """
    for offsets in (student,teacher):
        if not offsets: raise ValueError('Empty completion')
        end=0
        for i,(start,stop) in enumerate(offsets):
            if start!=end or stop<start or (stop==start and i!=len(offsets)-1):
                raise ValueError('Noncontiguous or invalid byte offsets')
            end=stop
        if offsets[-1][0]!=offsets[-1][1]: raise ValueError('Expected explicit EOS span')
    if student[-1][1]!=teacher[-1][1]: raise ValueError('Completion byte lengths differ')
    sg,tg=ULDLoss._align_by_byte_offsets(student,teacher)
    if any(not a or not b for a,b in zip(sg,tg,strict=True)):
        raise ValueError('Unscorable alignment tail')
    if [i for g in sg for i in g]!=list(range(len(student))) or [i for g in tg for i in g]!=list(range(len(teacher))):
        raise ValueError('Alignment dropped completion positions')
    for a,b in zip(sg,tg,strict=True):
        if (student[a[0]][0],student[a[-1]][1])!=(teacher[b[0]][0],teacher[b[-1]][1]):
            raise ValueError('Aligned spans cover different bytes')
    return sg,tg


class AlignedGOLD(ULDLoss):
    """Pinned hybrid GOLD with causal shift and explicit shared EOS semantics.

    beta=0 is teacher-to-student on matched vocabulary. The upstream kernel
    operates on subprobability masses, so its matched term may be negative;
    log it as a matched loss, not as a guaranteed nonnegative exact KL.
    """
    def __init__(self,student_tokenizer,teacher_tokenizer,config,device='cpu'):
        options=SimpleNamespace(uld_crossentropy_weight=0.,uld_distillation_weight=1.,
            uld_student_temperature=config.temperature,uld_teacher_temperature=config.temperature,
            uld_skip_student_eos=False,uld_skip_teacher_eos=False,use_extended_uld=True,
            uld_token_merge_strategy='bayesian',uld_use_hybrid_loss=True,beta=0.,
            uld_hybrid_matched_weight=config.matched_weight,
            uld_hybrid_unmatched_weight=config.unmatched_weight)
        super().__init__(options,student_tokenizer,teacher_tokenizer,device=device)
        # EOS spellings differ (student EOS versus Qwen im_end), but both are
        # the explicit end-of-assistant event. Keep this semantic alias one-to-one.
        se,te=student_tokenizer.eos_token_id,teacher_tokenizer.eos_token_id
        self._vocab_mapping={t:s for t,s in self._vocab_mapping.items() if t!=te and s!=se}
        self._vocab_mapping[te]=se
        self._teacher_matched_ids=set(self._vocab_mapping)
        self._student_matched_ids=set(self._vocab_mapping.values())
        self.mapping_tensor=torch.full((max(self._vocab_mapping)+1,),-1,dtype=torch.long,device=device)
        for t,s in self._vocab_mapping.items():self.mapping_tensor[t]=s
