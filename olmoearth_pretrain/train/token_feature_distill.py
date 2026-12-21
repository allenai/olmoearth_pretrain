"""Distill a frozen teacher encoder's patch tokens into a narrower student encoder.

The teacher (e.g. a 768-wide Base encoder) runs on the UNMASKED sample at the
student's patch size, so its tokens sit on the student's token grid. A training-only
linear projector (``LatentMIM.feature_distill_projector``) maps the student's encoder
output tokens to the teacher's width, and the loss is a smooth-L1 between the
projected student tokens and the LayerNorm'd (no affine) teacher tokens at the
positions the student encoder saw (its masked positions hold no encoder tokens).

The teacher forward costs about one unmasked forward of the teacher, so it runs on the
first ``n`` samples of each microbatch, with ``n`` set by the same cost budget as the
fine-patch distillation (``fine_patch_distill.num_distill_samples``).
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from olmoearth_pretrain.datatypes import (
    MaskedOlmoEarthSample,
    MaskValue,
    TokensAndMasks,
)


def first_samples(
    sample: MaskedOlmoEarthSample, modalities: list[str], n: int
) -> MaskedOlmoEarthSample:
    """The first ``n`` samples of ``sample``, restricted to ``modalities``."""
    updates: dict[str, Tensor | None] = {}
    for name in sample.modalities:
        mask_name = sample.get_masked_modality_name(name)
        for field in (name, mask_name):
            value = getattr(sample, field)
            if name not in modalities or value is None:
                updates[field] = None
            else:
                updates[field] = value[:n]
    updates["timestamps"] = sample.timestamps[:n]
    return sample._replace(**updates)


def token_feature_distill_loss(
    student: TokensAndMasks,
    teacher: TokensAndMasks,
    projector: nn.Module,
    beta: float = 1.0,
) -> tuple[Tensor, Tensor, int]:
    """Smooth-L1 between projected student tokens and LayerNorm'd teacher tokens.

    ``teacher`` holds the first ``n`` samples of the student's batch on the same token
    grid (its modalities are the distilled ones). Only positions that are encoder
    inputs of both count. Computed in float32.

    Returns:
        ``(loss, mean cosine, number of tokens)``; the loss is a zero that still
        depends on the projector when no position counts.
    """
    visible = MaskValue.ONLINE_ENCODER.value
    student_tokens, teacher_tokens = [], []
    for name in teacher.modalities:
        mask_name = MaskedOlmoEarthSample.get_masked_modality_name(name)
        t = getattr(teacher, name)
        n = t.shape[0]
        s = getattr(student, name)[:n]
        if s.shape[:-1] != t.shape[:-1]:
            raise ValueError(
                f"{name}: student token grid {tuple(s.shape[:-1])} != teacher "
                f"{tuple(t.shape[:-1])}"
            )
        keep = (getattr(student, mask_name)[:n] == visible) & (
            getattr(teacher, mask_name) == visible
        )
        student_tokens.append(s[keep])
        teacher_tokens.append(t[keep])
    s = torch.cat(student_tokens).float()
    t = torch.cat(teacher_tokens).float()
    projected = projector(s)
    if projected.shape[0] == 0:
        zero = projected.sum()
        return zero, zero.detach(), 0
    target = F.layer_norm(t, (t.shape[-1],))
    loss = F.smooth_l1_loss(projected, target, beta=beta)
    cosine = F.cosine_similarity(projected.detach(), target, dim=-1).mean()
    return loss, cosine, int(projected.shape[0])
