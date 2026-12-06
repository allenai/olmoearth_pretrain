"""Multi-level dense FT head: location tokens fused with intermediate encoder blocks.

The linear head reads only the final location-token grid. This head adds the encoder's
intermediate representations (FPN / UPerNet-style), which keep more local detail:

    location tokens (B, Hq, Wq, D) ----------------> LN -> Linear(D, C) ----------+
    block k tokens -> masked mean over (T, bandset, modality) -> (B, Hp, Wp, D)    |
                   -> LN -> Linear(D, C) -> bilinear upsample to (Hq, Wq) --------+-> sum
    sum -> bilinear upsample to input pixels (H, W) [-> concat conv_skip (B, 64, H, W)]
        -> 2 x (3x3 conv, GN, GELU) -> 1x1 conv -> (B, num_classes, H, W)

The intermediate block outputs come from the encoder (``capture_block_outputs``, set by
BackboneWithHead; ``intermediate_tokens_and_masks`` in the encoder output) and are pooled
with the same masked mean the encoder-token probes use. Default levels: after blocks 3, 6
and 9 of 12, plus the final location tokens. With ``use_conv_skip`` the backbone's
pretrained per-pixel conv path (arms B/C, ``encoder.conv_skip``) is concatenated at pixel
resolution before the refinement.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from olmoearth_pretrain.datatypes import TokensAndMasks
from olmoearth_pretrain.evals.finetune.conv_skip_head import _conv_block
from olmoearth_pretrain.nn.pooling import PoolingType, pool_unmasked_tokens
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample


def input_hw(batch: MaskedOlmoEarthSample) -> tuple[int, int]:
    """Pixel height/width of the batch's spatial (B, H, W, T, C) modalities."""
    for m in batch.modalities:
        x = getattr(batch, m)
        if isinstance(x, torch.Tensor) and x.dim() == 5:
            return int(x.shape[1]), int(x.shape[2])
    raise ValueError("batch has no spatial (B, H, W, T, C) modality")


class _LevelProj(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        """(B, h, w, D) -> (B, out_dim, h, w)."""
        return self.proj(self.norm(grid)).permute(0, 3, 1, 2).contiguous()


class MultiLevelHead(nn.Module):
    """Fuse the location-token grid with pooled intermediate encoder blocks (module doc)."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        num_intermediate: int,
        fuse_dim: int = 256,
        use_conv_skip: bool = False,
    ) -> None:
        """Initialize; the refinement input width is resolved on first forward."""
        super().__init__()
        self.final_proj = _LevelProj(in_dim, fuse_dim)
        self.level_projs = nn.ModuleList(
            [_LevelProj(in_dim, fuse_dim) for _ in range(num_intermediate)]
        )
        self.fuse_dim = fuse_dim
        self.num_classes = num_classes
        self.use_conv_skip = use_conv_skip
        self.refine: nn.Module | None = None

    def forward(
        self,
        emb: torch.Tensor,
        intermediates: list[TokensAndMasks],
        batch: MaskedOlmoEarthSample,
        stem: nn.Module | None = None,
    ) -> torch.Tensor:
        """Map grid (B, Hq, Wq, D) + intermediate blocks to per-pixel logits (B, C, H, W)."""
        if len(intermediates) != len(self.level_projs):
            raise ValueError(
                f"expected {len(self.level_projs)} intermediate block outputs, got "
                f"{len(intermediates)} (encoder.capture_block_outputs not set?)"
            )
        x = self.final_proj(emb)
        for proj, tam in zip(self.level_projs, intermediates):
            grid = pool_unmasked_tokens(tam, PoolingType.MEAN, spatial_pooling=True)
            lvl = proj(grid.to(emb.dtype))
            if lvl.shape[-2:] != x.shape[-2:]:
                lvl = F.interpolate(
                    lvl, size=x.shape[-2:], mode="bilinear", align_corners=False
                )
            x = x + lvl
        hw = input_hw(batch)
        if x.shape[-2:] != hw:
            x = F.interpolate(x, size=hw, mode="bilinear", align_corners=False)
        if self.use_conv_skip:
            if stem is None:
                raise ValueError(
                    "multilevel head with conv skip needs a backbone with a pretrained "
                    "conv_skip (arms B/C)"
                )
            x = torch.cat([x, stem(batch).to(x.dtype)], dim=1)
        if self.refine is None:
            self.refine = nn.Sequential(
                *_conv_block(x.shape[1], self.fuse_dim),
                *_conv_block(self.fuse_dim, self.fuse_dim),
                nn.Conv2d(self.fuse_dim, self.num_classes, kernel_size=1),
            ).to(x.device)
        return self.refine(x)
