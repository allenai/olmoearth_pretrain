"""Distill a frozen fine-patch teacher's per-pixel location tokens into the student.

The student trains at a coarse patch size (e.g. 8). A frozen teacher encoder (e.g.
OlmoEarth v1.3 at patch size 2) produces per-pixel location tokens
(``location_query_patch_size=1``) on the UNMASKED input; the student's AttentionPooler
regresses them with per-pixel location queries on the same pixels.

A teacher forward at patch size 2 on the whole crop costs ~16x the student's tokens,
so it runs on one random ``W x W`` pixel window per sample (the teacher sees only the
window), on the first ``n`` samples of each microbatch, with ``n`` set by a cost budget
in "linear-equivalent tokens" (``tokens * (1 + tokens / attn_tokens)``: past
~``attn_tokens`` tokens per sample the attention dominates). The student queries the
same window but reads all of its (masked) tokens.
"""

import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample

logger = logging.getLogger(__name__)

# Tokens per sample at which the attention costs as much as the rest of a block
# (~6 * d for the 768-wide encoder).
ATTN_TOKENS = 4608


def load_frozen_teacher_encoder(
    checkpoint_dir: str | Path, device: torch.device | None
) -> torch.nn.Module:
    """The encoder of a pretraining checkpoint, in eval mode with grads off."""
    from olmoearth_pretrain.model_loader import load_pretrain_checkpoint

    model = load_pretrain_checkpoint(checkpoint_dir)
    encoder = model.encoder
    del model
    if getattr(encoder, "attention_pooler", None) is None:
        raise ValueError("the distillation teacher needs an AttentionPooler")
    if device is not None:
        encoder.to(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder


def sample_side(sample: MaskedOlmoEarthSample, modalities: list[str]) -> int:
    """Pixel side of the (square) spatial modalities among ``modalities``."""
    for name in modalities:
        value = getattr(sample, name)
        if value is not None and Modality.get(name).is_spatial:
            return int(value.shape[1])
    raise ValueError(f"no spatial modality among {modalities}")


def teacher_tokens_per_sample(
    sample: MaskedOlmoEarthSample,
    modalities: list[str],
    window: int,
    patch_size: int,
) -> int:
    """Teacher tokens of one sample: window cells x (timesteps x band sets), padded."""
    groups = 0
    for name in modalities:
        mask = getattr(sample, sample.get_masked_modality_name(name))
        if mask is None:
            continue
        # [B, H, W, T, num_band_sets]
        groups += int(mask.shape[-2]) * int(mask.shape[-1])
    return (window // patch_size) ** 2 * groups


def num_distill_samples(
    batch_size: int, tokens_per_sample: int, cost_budget: float
) -> int:
    """How many samples the teacher runs on: ``budget / cost(tokens)``, at least 1."""
    if tokens_per_sample <= 0:
        return 0
    cost = tokens_per_sample * (1.0 + tokens_per_sample / ATTN_TOKENS)
    return max(1, min(batch_size, int(cost_budget // cost)))


def crop_pixel_window(
    sample: MaskedOlmoEarthSample,
    modalities: list[str],
    rows0: Tensor,
    cols0: Tensor,
    window: int,
) -> MaskedOlmoEarthSample:
    """The first ``n = len(rows0)`` samples, restricted to ``modalities``, cropped.

    Sample ``b``'s spatial fields (and masks) keep pixels
    ``[rows0[b], rows0[b] + window) x [cols0[b], cols0[b] + window)``; non-spatial
    fields and the timestamps are sliced to the first ``n`` samples. Every other
    modality is dropped.
    """
    n = rows0.shape[0]
    device = rows0.device
    k = torch.arange(window, device=device)
    rows = (rows0[:, None] + k[None, :])[:, :, None]  # [n, W, 1]
    cols = (cols0[:, None] + k[None, :])[:, None, :]  # [n, 1, W]
    batch_index = torch.arange(n, device=device).view(n, 1, 1)
    updates: dict[str, Tensor | None] = {}
    for name in sample.modalities:
        mask_name = sample.get_masked_modality_name(name)
        if name not in modalities:
            updates[name] = None
            updates[mask_name] = None
            continue
        spatial = Modality.get(name).is_spatial
        for field in (name, mask_name):
            value = getattr(sample, field)
            if value is None:
                continue
            value = value[:n]
            updates[field] = value[batch_index, rows, cols] if spatial else value
    updates["timestamps"] = sample.timestamps[:n]
    return sample._replace(**updates)


def fine_patch_distill_loss(
    student: Tensor, teacher: Tensor, beta: float = 1.0
) -> tuple[Tensor, Tensor]:
    """Smooth-L1 between the LayerNorm'd (no affine) student and teacher tokens.

    Both are ``[..., D]``; computed in float32. Returns ``(loss, mean cosine)``.
    """
    d = student.shape[-1]
    s = F.layer_norm(student.float(), (d,))
    t = F.layer_norm(teacher.float(), (d,))
    loss = F.smooth_l1_loss(s, t, beta=beta)
    cosine = F.cosine_similarity(s.detach(), t, dim=-1).mean()
    return loss, cosine


def gram_distill_loss(student: Tensor, teacher: Tensor, center: bool = True) -> Tensor:
    """Gram-anchoring loss between the student's and the teacher's window tokens.

    DINOv3's Gram objective with a finer-patch teacher: both ``[n, W, W, D]`` grids
    are flattened to ``[n, W*W, D]`` and L2-normalized per token; the loss is the
    mean squared difference of the two ``W*W x W*W`` cosine-similarity (Gram)
    matrices of each sample. It constrains the similarity structure between the
    window's pixels, not the feature values. Computed in float32.

    With ``center`` each window's mean token is subtracted first (on both sides).
    The location tokens of one window share a large common component (cosine ~0.73
    between any two pixels of the arm-E teacher), and a student whose window tokens
    are all alike sits at a zero-gradient point of the uncentered loss: every
    similarity is 1 and the cosine's gradient vanishes there.
    """
    n, d = student.shape[0], student.shape[-1]
    s = student.float().reshape(n, -1, d)
    t = teacher.float().reshape(n, -1, d)
    if center:
        s = s - s.mean(dim=1, keepdim=True)
        t = t - t.mean(dim=1, keepdim=True)
    s = F.normalize(s, dim=-1)
    t = F.normalize(t, dim=-1)
    gram_s = s @ s.transpose(1, 2)
    gram_t = t @ t.transpose(1, 2)
    return F.mse_loss(gram_s, gram_t)
