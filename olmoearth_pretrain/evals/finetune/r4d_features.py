"""Round-4 FTD fine-tuning knobs (2026-12-22): free at inference and in FT compute.

Changes that cost nothing at inference and run no
extra forward passes during FT. All are off by default (DownstreamTaskConfig.ft_random_transpose,
ft_drop_path, ft_head_lr_mult, ft_l2sp_alpha, ft_warmup_epochs, ft_label_smoothing).
"""

from __future__ import annotations

from logging import getLogger
from typing import Any

import torch
import torch.nn as nn

from olmoearth_pretrain.nn.attention import DropPath
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample

logger = getLogger(__name__)

HEAD_PREFIX = "_head."


def random_transpose(
    masked: MaskedOlmoEarthSample, label: torch.Tensor
) -> tuple[MaskedOlmoEarthSample, torch.Tensor]:
    """Per-sample random H <-> W swap (p 0.5) of the imagery and its spatial label.

    Applied after random_flip, the flips and the transpose generate all 8 rotations and
    reflections of the square (90-degree rotations included) with equal probability. The
    transpose keeps pixel (H // 2, W // 2) in place, so center-token tasks need no
    correction. Every (B, H, W, ...) tensor is transposed; timestamps, scalar labels and
    non-spatial modalities are left as they are. A batch with a non-square spatial tensor
    is returned unchanged.
    """
    d = masked.as_dict()
    spatial = [
        k
        for k, v in d.items()
        if k != "timestamps" and isinstance(v, torch.Tensor) and v.dim() >= 4
    ]
    tensors = [d[k] for k in spatial] + ([label] if label.dim() >= 3 else [])
    if any(t.shape[1] != t.shape[2] for t in tensors):
        logger.warning("random_transpose: non-square spatial tensor, batch unchanged")
        return masked, label
    b = label.shape[0]
    swap = torch.rand(b, device=label.device) < 0.5

    def tr(x: torch.Tensor) -> torch.Tensor:
        shape = (b,) + (1,) * (x.dim() - 1)
        return torch.where(swap.to(x.device).view(shape), x.transpose(1, 2), x)

    for k in spatial:
        d[k] = tr(d[k])
    if label.dim() >= 3:
        label = tr(label)
    return MaskedOlmoEarthSample.from_dict(d), label


def set_linear_drop_path(backbone: nn.Module, max_rate: float) -> list[nn.Module]:
    """Stochastic depth with the linear rule over the encoder blocks (as MAE / BEiT FT).

    Block i of N drops its residual branches with probability max_rate * i / (N - 1).
    Replaces each block's ``drop_path`` module and returns the previous modules, so the
    caller can restore them (the encoder object is shared across tasks).
    """
    blocks = backbone.blocks
    n = len(blocks)
    rates = [max_rate * i / max(n - 1, 1) for i in range(n)]
    old = [blk.drop_path for blk in blocks]
    for blk, rate in zip(blocks, rates):
        blk.drop_path = DropPath(rate) if rate > 0 else nn.Identity()
    logger.info(
        f"FT drop path (linear over {n} blocks): {[round(r, 4) for r in rates]}"
    )
    return old


def restore_drop_path(backbone: nn.Module, old: list[nn.Module]) -> None:
    """Put back the modules set_linear_drop_path replaced."""
    for blk, mod in zip(backbone.blocks, old):
        blk.drop_path = mod


def split_head_groups(
    groups: list[dict[str, Any]],
    ft: nn.Module,
    head_lr_mult: float,
    backbone_weight_decay: float | None,
) -> list[dict[str, Any]]:
    """Move the FT head's parameters out of the LLRD groups into their own group.

    The head group gets the top LLRD LR (the base lr) x head_lr_mult and AdamW's default
    weight decay; with backbone_weight_decay set, every other group gets that decay (0 for
    L2-SP, which replaces AdamW's decay toward zero by a pull toward the pretrained weights).
    """
    head_ids = {id(p) for n, p in ft.named_parameters() if n.startswith(HEAD_PREFIX)}
    top_lr = max(g["lr"] for g in groups)
    out = []
    head_params: list[nn.Parameter] = []
    for g in groups:
        keep = [p for p in g["params"] if id(p) not in head_ids]
        head_params += [p for p in g["params"] if id(p) in head_ids]
        if keep:
            ng = {**g, "params": keep}
            if backbone_weight_decay is not None:
                ng["weight_decay"] = backbone_weight_decay
            out.append(ng)
    if len(head_params) != len(head_ids):
        raise ValueError("head parameters missing from the LLRD groups")
    out.append({"params": head_params, "lr": top_lr * head_lr_mult})
    logger.info(
        f"FT head group: {len(head_params)} params at lr {top_lr * head_lr_mult:.3e} "
        f"(x{head_lr_mult}); backbone weight decay "
        f"{'AdamW default' if backbone_weight_decay is None else backbone_weight_decay}"
    )
    return out


class L2SP:
    """L2-SP (Li, Grandvalet & Davoine, ICML 2018): alpha / 2 * ||w - w0||^2 over the backbone.

    w0 = the pretrained backbone weights at the start of FT (fp32 copy on the device). The
    penalty's gradient alpha * (w - w0) is added to .grad right before each optimizer step
    (identical to adding the penalty to the loss, without an autograd graph over the
    weights). Parameters without a gradient (frozen) are skipped.
    """

    def __init__(self, ft: nn.Module, alpha: float) -> None:
        """Snapshot the pretrained (non-head) parameters."""
        self.alpha = alpha
        self.params = [
            p
            for n, p in ft.named_parameters()
            if not n.startswith(HEAD_PREFIX) and p.requires_grad
        ]
        self.ref = [p.detach().float().clone() for p in self.params]
        logger.info(
            f"L2-SP alpha {alpha}: {len(self.params)} backbone tensors, "
            f"{sum(p.numel() for p in self.params) / 1e6:.1f}M weights"
        )

    @torch.no_grad()
    def add_grad(self, log: bool = False) -> None:
        """Add alpha * (w - w0) to each gradient.

        log: also log ||w - w0||, ||alpha (w - w0)|| and the task gradient norm (one host
        sync; call it rarely).
        """
        pairs = [(p, r) for p, r in zip(self.params, self.ref) if p.grad is not None]
        if not pairs:
            return
        params = [p for p, _ in pairs]
        diffs = torch._foreach_sub([p.float() for p in params], [r for _, r in pairs])
        if log:
            dist = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(diffs)))
            gnorm = torch.linalg.vector_norm(
                torch.stack(torch._foreach_norm([p.grad.float() for p in params]))
            )
            logger.info(
                f"L2-SP ||w - w0|| {dist.item():.4e}, penalty grad norm "
                f"{self.alpha * dist.item():.4e}, task grad norm {gnorm.item():.4e}"
            )
        torch._foreach_mul_(diffs, self.alpha)
        torch._foreach_add_([p.grad for p in params], diffs)
