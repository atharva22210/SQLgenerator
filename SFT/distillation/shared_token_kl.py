"""Direct token-level KL for models with identical vocabulary IDs."""

from typing import Literal

import torch


def shared_token_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target_mask: torch.Tensor,
    direction: Literal["forward", "reverse"],
) -> torch.Tensor:
    """Average KL over scored next-token positions.

    Logits have shape [batch, positions, vocabulary] and must already be
    shifted to predict the corresponding targets. The boolean [batch,
    positions] mask selects assistant targets, including EOS when scored.
    The caller verifies that every vocabulary ID means the same thing in
    both models. Teacher logits are treated as fixed targets.
    """
    if student_logits.ndim != 3 or student_logits.shape != teacher_logits.shape:
        raise ValueError("Expected both logits tensors to have the same 3D shape")
    if target_mask.dtype != torch.bool or target_mask.shape != student_logits.shape[:-1]:
        raise ValueError("Expected a boolean mask with one entry per prediction")
    if not target_mask.any():
        raise ValueError("At least one assistant prediction must be scored")

    student = student_logits[target_mask].float().log_softmax(dim=-1)
    teacher = teacher_logits.detach()[target_mask].float().log_softmax(dim=-1)
    # Reverse KL needs gradients through the student probabilities as well as
    # their log probabilities. Only the teacher distribution stays fixed.
    if direction == "forward":
        return (teacher.exp() * (teacher - student)).sum(dim=-1).mean()
    if direction == "reverse":
        return (student.exp() * (student - teacher)).sum(dim=-1).mean()
    raise ValueError(f"Unknown KL direction {direction!r}")
