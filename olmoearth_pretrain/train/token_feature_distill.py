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

The teacher may also run at a finer patch size than the student (e.g. a ps4 teacher
for a ps8 student): its ``r x r`` tokens per student cell are then average-pooled onto
the student's grid (``pool_to_coarse_grid``) before the loss.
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


def pool_to_coarse_grid(tokens: TokensAndMasks, ratio: int) -> TokensAndMasks:
    """Average-pool each ``ratio x ratio`` block of spatial tokens to one token.

    ``tokens.<modality>`` is ``[B, H * ratio, W * ratio, T, S, D]`` (e.g. a ps4
    teacher's grid); returns ``[B, H, W, T, S, D]`` (the ps8 student's grid). A pooled
    token is an encoder input (``ONLINE_ENCODER``) only if all of its sub-tokens are;
    otherwise it is ``MISSING`` and the loss skips it.
    """
    visible = MaskValue.ONLINE_ENCODER.value
    fields: dict[str, Tensor] = {}
    for name in tokens.modalities:
        mask_name = TokensAndMasks.get_masked_modality_name(name)
        t = getattr(tokens, name)
        mask = getattr(tokens, mask_name)
        if t.dim() != 6:
            raise ValueError(f"{name}: pooling needs spatial tokens, got {t.shape}")
        b, hr, wr, steps, sets, dim = t.shape
        if hr % ratio or wr % ratio:
            raise ValueError(
                f"{name}: token grid {hr} x {wr} is not divisible by {ratio}"
            )
        h, w = hr // ratio, wr // ratio
        fields[name] = t.reshape(b, h, ratio, w, ratio, steps, sets, dim).mean(
            dim=(2, 4)
        )
        all_visible = (
            (mask == visible)
            .reshape(b, h, ratio, w, ratio, steps, sets)
            .all(dim=4)
            .all(dim=2)
        )
        fields[mask_name] = torch.where(
            all_visible,
            torch.full_like(all_visible, visible, dtype=mask.dtype),
            torch.full_like(all_visible, MaskValue.MISSING.value, dtype=mask.dtype),
        )
    return TokensAndMasks(**fields)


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
