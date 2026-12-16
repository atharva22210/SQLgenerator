"""Chunked, assistant-only GOLD with no hard-target CE for any source."""
import torch
from torch.utils.checkpoint import checkpoint
from .alignment import align_offsets


def chunked_gold(student_hidden,teacher_hidden,student_head,teacher_head,pair,kernel,groups_per_chunk=8):
    """Return differentiable loss and detached analytical component metrics.

    Hidden inputs are [sequence,width] for ONE unpacked row. Each aligned group
    selects predictor t-1 for target t, including the first answer token and EOS.
    Group chunking/recomputation bounds student head activations. Teacher head
    projections have no autograd graph; only student parameters receive updates.
    Reduction matches the upstream mean over aligned groups within a row.
    """
    if groups_per_chunk<=0:raise ValueError('Positive group chunk size required')
    sg,tg=align_offsets(pair.student_offsets,pair.teacher_offsets)
    total=student_hidden.new_zeros(5,dtype=torch.float32)
    tmatched=torch.tensor(sorted(kernel._teacher_matched_ids),device=student_hidden.device)
    for start in range(0,len(sg),groups_per_chunk):
        a,b=sg[start:start+groups_per_chunk],tg[start:start+groups_per_chunk]
        si=[i for g in a for i in g];ti=[i for g in b for i in g]
        # Remap global completion indices into this chunk's compact probability rows.
        def local(groups):
            offset=0;out=[]
            for g in groups:out.append(list(range(offset,offset+len(g))));offset+=len(g)
            return out
        sa,tb=local(a),local(b)
        sids=[pair.student_targets[i] for i in si];tids=[pair.teacher_targets[i] for i in ti]
        sh=student_hidden[[pair.student_start+i-1 for i in si]]
        th=teacher_hidden[[pair.teacher_start+i-1 for i in ti]].detach()
        def compute(s_hidden,t_hidden,sa=sa,tb=tb,sids=sids,tids=tids):
            sp=torch.softmax(student_head(s_hidden).float()/kernel.student_temperature,dim=-1)
            with torch.no_grad():
                tp=torch.softmax(teacher_head(t_hidden).float()/kernel.teacher_temperature,dim=-1)
                teacher_mass=tp[:,tmatched].sum(-1).mean()
            s_aligned=kernel._merge_probabilities_with_alignment_groups(sp,sa,sids)
            t_aligned=kernel._merge_probabilities_with_alignment_groups(tp,tb,tids)
            value=kernel._compute_hybrid_uld_loss(s_aligned,t_aligned)
            return torch.stack([value,kernel.last_matched_loss,kernel.last_unmatched_loss,
                teacher_mass,sp.new_tensor(1.)])
        values=checkpoint(compute,sh,th,use_reentrant=False,preserve_rng_state=False) if torch.is_grad_enabled() else compute(sh,th)
        group_weight=len(a)/len(sg)
        # Loss is an aligned-group mean; probability mass is a teacher-target
        # mean. Their denominators differ for split-token groups.
        weights=values.new_tensor([group_weight,group_weight,group_weight,
            len(ti)/len(pair.teacher_targets),0.])
        total=total+values*weights
    metrics=dict(aligned_loss=total[0].detach().item(),matched_loss=total[1].detach().item(),
        unmatched_loss=total[2].detach().item(),teacher_matched_mass=total[3].detach().item(),
        alignment_coverage=1.,aligned_groups=len(sg),student_targets=pair.target_count)
    return total[0],metrics
