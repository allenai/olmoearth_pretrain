"""Conv-skip segmentation/regression head: token features fused with a per-pixel conv path.

Large patch sizes lose fine spatial detail. This head gives the decoder direct access to
the raw (normalized) input pixels through a small conv stem, and fuses the stem's
full-resolution features with the backbone's output grid upsampled to label resolution
(U-Net-style skip, single scale):

    grid (B, Hg, Wg, D) -> 1x1 conv -> bilinear upsample to (H, W) --+
                                                                     +-> 2 x (3x3 conv, GN, GELU) -> 1x1 -> logits
    raw inputs -> stem -> (B, C_s, H, W) -----------------------------+

Center mode (per-sample classification with ``use_center_token``, ``emb`` is the center
token (B, D)): the same fuse convs run on a CENTER_CROP x CENTER_CROP crop of the stem
features around the center pixel (H // 2, W // 2) with the projected center token
broadcast over it, and the logits at the crop's center pixel are returned (B, C).

Stem: if the backbone (encoder) has a pretrained conv path ``conv_skip`` (the
efficient-model pretraining arms B/C, olmoearth_pretrain/nn/conv_skip.py:
``conv_skip(sample, visible_only=False)["mean"]`` is [B, H, W, 64]) it is used and
fine-tuned with the backbone; otherwise
the head builds a randomly initialized stem: for every modality a shared per-timestep
two-layer conv over its bands, masked mean over valid timesteps, concatenated across
modalities and projected to ``stem_dim``. A pretrained stem must map a
``MaskedOlmoEarthSample`` (normalized imagery, (B, H, W, T, C) per modality, with
``<modality>_mask``) to ``(B, C_s, H, W)`` features at input resolution.
"""

from __future__ import annotations

from logging import getLogger

import torch
import torch.nn as nn
import torch.nn.functional as F

from olmoearth_pretrain.datatypes import MaskValue
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample

logger = getLogger(__name__)

# Center mode: side of the stem-feature crop around the labeled center pixel (odd).
CENTER_CROP = 5


def _conv_block(cin: int, cout: int, k: int = 3) -> list[nn.Module]:
    return [
        nn.Conv2d(cin, cout, kernel_size=k, padding=k // 2),
        nn.GroupNorm(8, cout),
        nn.GELU(),
    ]


class RandomInitConvStem(nn.Module):
    """Per-modality shared per-timestep conv, masked temporal mean, fused across modalities.

    Submodules are created on the first forward (band counts and modalities come from the
    batch), so run one forward before building the optimizer (run_finetune_eval's dry
    pass does).
    """

    def __init__(self, out_dim: int = 128, hidden: int = 64) -> None:
        """Initialize (lazily) with output and per-modality hidden widths."""
        super().__init__()
        self.out_dim = out_dim
        self.hidden = hidden
        self.per_modality = nn.ModuleDict()
        self.proj: nn.Module | None = None

    def _modalities(self, batch: MaskedOlmoEarthSample) -> list[str]:
        return [
            m
            for m in sorted(batch.modalities)
            if isinstance(getattr(batch, m), torch.Tensor)
            and getattr(batch, m).dim() == 5
        ]

    def forward(self, batch: MaskedOlmoEarthSample) -> torch.Tensor:
        """Return (B, out_dim, H, W) per-pixel features."""
        mods = self._modalities(batch)
        feats = []
        for m in mods:
            x = getattr(batch, m)  # (B, H, W, T, C)
            mask = getattr(batch, MaskedOlmoEarthSample.get_masked_modality_name(m))
            b, h, w, t, c = x.shape
            valid = (
                (mask != MaskValue.MISSING.value).any(-1)
                if mask is not None
                else torch.ones(b, h, w, t, dtype=torch.bool, device=x.device)
            )  # (B, H, W, T)
            if m not in self.per_modality:
                self.per_modality[m] = nn.Sequential(
                    *_conv_block(c, self.hidden), *_conv_block(self.hidden, self.hidden)
                ).to(x.device)
            xt = (x * valid.unsqueeze(-1).to(x.dtype)).permute(0, 3, 4, 1, 2)
            f = self.per_modality[m](xt.reshape(b * t, c, h, w)).reshape(
                b, t, self.hidden, h, w
            )
            v = valid.permute(0, 3, 1, 2).unsqueeze(2).to(f.dtype)  # (B, T, 1, H, W)
            feats.append((f * v).sum(1) / v.sum(1).clamp(min=1.0))
        if self.proj is None:
            self.proj = nn.Sequential(
                *_conv_block(self.hidden * len(feats), self.out_dim, k=1)
            ).to(feats[0].device)
        return self.proj(torch.cat(feats, dim=1))


class SummaryConvStem(nn.Module):
    """Temporal-summary stem: one conv pass per modality instead of one per timestep.

    Per modality and pixel: the masked mean and standard deviation of every band over the
    valid timesteps plus the valid-time fraction (2C + 1 channels), then the same 2-layer
    3x3 conv as RandomInitConvStem; concatenated across modalities and projected to
    ``out_dim``. Lazily built like RandomInitConvStem.
    """

    def __init__(self, out_dim: int = 128, hidden: int = 64) -> None:
        """Initialize (lazily) with output and per-modality hidden widths."""
        super().__init__()
        self.out_dim = out_dim
        self.hidden = hidden
        self.per_modality = nn.ModuleDict()
        self.proj: nn.Module | None = None

    def forward(self, batch: MaskedOlmoEarthSample) -> torch.Tensor:
        """Return (B, out_dim, H, W) per-pixel features."""
        mods = [
            m
            for m in sorted(batch.modalities)
            if isinstance(getattr(batch, m), torch.Tensor)
            and getattr(batch, m).dim() == 5
        ]
        feats = []
        for m in mods:
            x = getattr(batch, m).float()  # (B, H, W, T, C)
            mask = getattr(batch, MaskedOlmoEarthSample.get_masked_modality_name(m))
            b, h, w, t, c = x.shape
            valid = (
                (mask != MaskValue.MISSING.value).any(-1)
                if mask is not None
                else torch.ones(b, h, w, t, dtype=torch.bool, device=x.device)
            )
            v = valid.unsqueeze(-1).to(x.dtype)  # (B, H, W, T, 1)
            n = v.sum(3).clamp(min=1.0)  # (B, H, W, 1)
            mean = (x * v).sum(3) / n
            var = ((x - mean.unsqueeze(3)) ** 2 * v).sum(3) / n
            frac = v.sum(3) / t
            summ = torch.cat([mean, var.clamp(min=0).sqrt(), frac], dim=-1)
            if m not in self.per_modality:
                self.per_modality[m] = nn.Sequential(
                    *_conv_block(2 * c + 1, self.hidden),
                    *_conv_block(self.hidden, self.hidden),
                ).to(x.device)
            conv = self.per_modality[m]
            dtype = next(conv.parameters()).dtype
            feats.append(conv(summ.permute(0, 3, 1, 2).contiguous().to(dtype)))
        if self.proj is None:
            self.proj = nn.Sequential(
                *_conv_block(self.hidden * len(feats), self.out_dim, k=1)
            ).to(feats[0].device)
        return self.proj(torch.cat(feats, dim=1))


class _PretrainedConvSkip(nn.Module):
    """Adapter: encoder.conv_skip(...)["mean"] [B, H, W, C] -> [B, C, H, W] (no own params)."""

    def __init__(self, conv_skip: nn.Module) -> None:
        super().__init__()
        # Not registered as a submodule: it belongs to (and is saved/frozen with) the backbone.
        self.__dict__["conv_skip"] = conv_skip

    def forward(self, batch: MaskedOlmoEarthSample) -> torch.Tensor:
        return (
            self.conv_skip(batch, visible_only=False)["mean"]
            .permute(0, 3, 1, 2)
            .contiguous()
        )


def pretrained_conv_skip_stem(backbone: nn.Module) -> nn.Module | None:
    """The backbone's pretrained per-pixel conv path as a stem, or None if it has none."""
    conv_skip = getattr(backbone, "conv_skip", None)
    return _PretrainedConvSkip(conv_skip) if conv_skip is not None else None


class ConvSkipHead(nn.Module):
    """Fuse the backbone output grid with per-pixel conv features (see module docstring)."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        token_dim: int = 256,
        stem_dim: int = 128,
        fuse_dim: int = 256,
        summary_stem: bool = False,
    ) -> None:
        """Initialize; the stem and the fuse input width are resolved on first forward.

        summary_stem: the random-init stem is SummaryConvStem (temporal mean/std, one
        conv pass per modality) instead of RandomInitConvStem (one per timestep).
        """
        super().__init__()
        self.token_proj = nn.Conv2d(in_dim, token_dim, kernel_size=1)
        self.token_dim = token_dim
        self.stem_dim = stem_dim
        self.fuse_dim = fuse_dim
        self.num_classes = num_classes
        self.summary_stem = summary_stem
        self.stem: nn.Module | None = None
        self.fuse: nn.Module | None = None

    def forward(
        self,
        emb: torch.Tensor,
        batch: MaskedOlmoEarthSample,
        stem: nn.Module | None = None,
    ) -> torch.Tensor:
        """Map grid (B, Hg, Wg, D) + raw inputs to per-pixel logits (B, C, H, W).

        ``stem``: a pretrained conv path owned by the backbone (``conv_skip_stem``);
        when None the head's own randomly initialized stem is used.
        """
        if self.fuse is None:
            logger.info(
                "ConvSkipHead stem: "
                + (
                    "pretrained encoder.conv_skip"
                    if stem is not None
                    else "random init"
                    + (" (temporal summary)" if self.summary_stem else " (per timestep)")
                )
            )
        if stem is None:
            if self.stem is None:
                stem_cls = SummaryConvStem if self.summary_stem else RandomInitConvStem
                self.stem = stem_cls(out_dim=self.stem_dim).to(emb.device)
            stem = self.stem
        skip = stem(batch)  # (B, C_s, H, W)
        if emb.dim() == 2:
            return self._forward_center(emb, skip)
        tok = self.token_proj(emb.permute(0, 3, 1, 2).contiguous())
        if tok.shape[-2:] != skip.shape[-2:]:
            tok = F.interpolate(
                tok, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        if self.fuse is None:
            self.fuse = nn.Sequential(
                *_conv_block(self.token_dim + skip.shape[1], self.fuse_dim),
                *_conv_block(self.fuse_dim, self.fuse_dim),
                nn.Conv2d(self.fuse_dim, self.num_classes, kernel_size=1),
            ).to(emb.device)
        return self.fuse(torch.cat([tok, skip.to(tok.dtype)], dim=1))

    def _build_fuse(self, in_ch: int, device: torch.device) -> None:
        self.fuse = nn.Sequential(
            *_conv_block(in_ch, self.fuse_dim),
            *_conv_block(self.fuse_dim, self.fuse_dim),
            nn.Conv2d(self.fuse_dim, self.num_classes, kernel_size=1),
        ).to(device)

    def _forward_center(self, emb: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Center token (B, D) + stem features (B, C_s, H, W) -> logits (B, C)."""
        r = CENTER_CROP // 2
        h, w = skip.shape[-2:]
        cy, cx = h // 2, w // 2
        crop = F.pad(skip, (r, r, r, r))[:, :, cy : cy + 2 * r + 1, cx : cx + 2 * r + 1]
        tok = self.token_proj(emb[:, :, None, None]).expand(-1, -1, *crop.shape[-2:])
        if self.fuse is None:
            self._build_fuse(self.token_dim + skip.shape[1], emb.device)
        assert self.fuse is not None
        return self.fuse(torch.cat([tok, crop.to(tok.dtype)], dim=1))[:, :, r, r]
