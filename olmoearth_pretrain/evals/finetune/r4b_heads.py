"""Round-4 FT head ideas (R4B, 2026-12-21): multi-layer, deconv pyramid, pixel-guided, adapter.

All are off by default and selected through ``DownstreamTaskConfig.ft_r4b_head``. Every
head builds a per-pixel feature map (B, H, W, F) that a single linear layer maps to the
classes; segmentation and per-pixel regression use every pixel, center-pixel
classification (``use_center_token``) reads pixel ``[H // 2, W // 2]`` of the same map
(other per-sample tasks average the map).

"Readout" below is the model's location-token grid. ``*r`` (replace) heads run the
attention pooler with one location query per patch (``location_query_patch_size =
patch_size``, far cheaper than per-pixel queries) and upsample it themselves; ``*a`` (add)
heads keep the per-pixel readout and concatenate their features with it.

* FT2 ``ml`` / ``mlr``: multi-layer head. The patch tokens after encoder blocks at 1/4,
  2/4, 3/4 of the depth and the final (normalized) patch tokens are pooled over time,
  band sets and modalities, mapped by LayerNorm -> Linear(D, 128) -> LayerNorm,
  upsampled bilinearly to the pixels and concatenated with the readout (``ml``: the
  per-pixel readout; ``mlr``: the per-patch readout, bilinear).
* FT3 ``dcr`` / ``dca``: deconv pyramid (ViTDet simple pyramid style). A chain of 2x
  transposed convolutions from the patch grid down to the pixels (256 -> 128 -> 64 -> 32
  channels at strides 8, 4, 2, 1 for patch size 8); all levels are upsampled bilinearly
  to the pixels and concatenated. ``dcr``: pyramid over the per-patch readout, alone.
  ``dca``: pyramid over the pooled final patch tokens, concatenated with the per-pixel
  readout.
* FT4 ``pgr`` / ``pga``: pixel-guided upsampler (JAFAR / LoftUp style). Per-pixel
  queries from the raw normalized bands of all timesteps (per-pixel MLP + one 3x3 conv)
  cross-attend over the coarse tokens (keys carry the patch centers' positions, queries
  the pixels'). ``pgr``: over the per-patch readout, alone. ``pga``: over the pooled
  final patch tokens, concatenated with the per-pixel readout.
* FT5 ``adr`` / ``ada``: ViT-Adapter-lite. A conv spatial-prior branch on the pixels of
  every timestep (shared over time, averaged over valid timesteps) gives maps at stride
  1, 2 and 4; the stride-4 map interacts twice with the ViT tokens: [inject] before
  block 1, [extract, inject] after the middle block, [extract] after the last block
  (cross-attention with pixel-coordinate position encodings; injector outputs start at
  zero so FT starts from the pretrained ViT). The stride-4 map is then upsampled with
  the stride-2 and stride-1 maps (FPN style) and concatenated with the readout
  (``adr``: per-patch readout, bilinear; ``ada``: per-pixel readout).

Layers whose width depends on the batch (number of bands / timesteps) are created on
the first forward: run one forward before building the optimizer (run_finetune_eval's
dry pass does). The heads live outside ``backbone.``, so llrd_param_groups gives them
the full learning rate.
"""

from __future__ import annotations

import math
from logging import getLogger
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from olmoearth_pretrain.datatypes import MaskValue, TokensAndMasks
from olmoearth_pretrain.evals.finetune.r3a_features import (
    PixelSkipMLP,
    _spatial_modalities,
)
from olmoearth_pretrain.nn.pooling import PoolingType, pool_unmasked_tokens
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample

logger = getLogger(__name__)

R4B_HEADS = ("ml", "mlr", "dcr", "dca", "pgr", "pga", "adr", "ada")
# Heads that run the attention pooler with one location query per patch.
_COARSE_READOUT = ("mlr", "dcr", "pgr", "adr")
_LEVEL_DIM = 128


def _input_hw(batch: MaskedOlmoEarthSample) -> tuple[int, int]:
    """Pixel height/width of the largest spatial (B, H, W, T, C) modality."""
    sizes = [getattr(batch, m).shape[1:3] for m in _spatial_modalities(batch)]
    h, w = max(sizes, key=lambda s: s[0] * s[1])
    return int(h), int(w)


def _up(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """Bilinear resize of (B, C, h, w) to ``hw`` (no-op when already there)."""
    if tuple(x.shape[-2:]) == tuple(hw):
        return x
    return F.interpolate(x, size=hw, mode="bilinear", align_corners=False)


def sincos_2d(pos: torch.Tensor, dim: int, temperature: float = 1000.0) -> torch.Tensor:
    """Sin-cos encoding of (..., 2) (row, col) pixel coordinates -> (..., dim)."""
    n = dim // 4
    omega = torch.exp(
        -math.log(temperature)
        * torch.arange(n, device=pos.device, dtype=torch.float32)
        / max(n - 1, 1)
    )
    ang = pos.float().unsqueeze(-1) * omega  # (..., 2, n)
    return torch.cat([ang.sin(), ang.cos()], dim=-1).flatten(-2)


def _grid_positions(
    hw: tuple[int, int], stride: float, device: torch.device
) -> torch.Tensor:
    """Pixel coordinates (h * w, 2) of the cell centers of a grid with this stride."""
    rows = (torch.arange(hw[0], device=device, dtype=torch.float32) + 0.5) * stride
    cols = (torch.arange(hw[1], device=device, dtype=torch.float32) + 0.5) * stride
    grid = torch.stack(torch.meshgrid(rows - 0.5, cols - 0.5, indexing="ij"), dim=-1)
    return grid.reshape(-1, 2)


class _TokenLevel(nn.Module):
    """(B, h, w, D) token grid -> LayerNorm -> Linear -> LayerNorm -> (B, out, h, w)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim)
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        return self.out_norm(self.proj(self.norm(grid))).permute(0, 3, 1, 2)


class DeconvPyramid(nn.Module):
    """Chain of 2x transposed convs from the patch grid to the pixels; all levels concatenated."""

    def __init__(self, in_dim: int, patch_size: int, width: int = 256) -> None:
        super().__init__()
        n = int(round(math.log2(patch_size)))
        if 2**n != patch_size:
            raise ValueError(f"deconv pyramid needs a power-of-two patch size, got {patch_size}")
        self.stem = _TokenLevel(in_dim, width)
        stages = []
        dims = [width]
        for _ in range(n):
            out = max(dims[-1] // 2, 32)
            stages.append(
                nn.Sequential(
                    nn.ConvTranspose2d(dims[-1], out, kernel_size=2, stride=2),
                    nn.GroupNorm(8, out),
                    nn.GELU(),
                )
            )
            dims.append(out)
        self.stages = nn.ModuleList(stages)
        self.out_dim = sum(dims)

    def forward(self, grid: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        """(B, h, w, D) -> (B, out_dim, H, W)."""
        x = self.stem(grid)
        levels = [x]
        for stage in self.stages:
            x = stage(x)
            levels.append(x)
        return torch.cat([_up(lvl, hw) for lvl in levels], dim=1)


class _CrossAttention(nn.Module):
    """Multi-head cross-attention with separate query / key / value input widths."""

    def __init__(
        self,
        q_dim: int,
        kv_dim: int,
        attn_dim: int,
        out_dim: int,
        v_dim: int | None = None,
        num_heads: int = 4,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        v_dim = v_dim or attn_dim
        self.num_heads = num_heads
        self.q = nn.Linear(q_dim, attn_dim)
        self.k = nn.Linear(kv_dim, attn_dim)
        self.v = nn.Linear(kv_dim, v_dim)
        self.proj = nn.Linear(v_dim, out_dim)
        if zero_init:
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        q_pos: torch.Tensor | None = None,
        k_pos: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """q (B, Nq, q_dim), kv (B, Nk, kv_dim); positions are added after projection.

        key_mask: (B, Nk) bool, True = the key takes part.
        """
        b, nq, _ = q.shape
        h = self.num_heads
        qp, kp = self.q(q), self.k(kv)
        if q_pos is not None:
            qp = qp + q_pos.to(qp.dtype)
        if k_pos is not None:
            kp = kp + k_pos.to(kp.dtype)
        v = self.v(kv)
        qh = qp.view(b, nq, h, -1).transpose(1, 2)
        kh = kp.view(b, kp.shape[1], h, -1).transpose(1, 2)
        vh = v.view(b, v.shape[1], h, -1).transpose(1, 2)
        mask = key_mask[:, None, None, :] if key_mask is not None else None
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(b, nq, -1))


class PixelGuidedUpsampler(nn.Module):
    """Per-pixel queries from the raw bands cross-attend over a coarse token grid."""

    def __init__(self, in_dim: int, q_dim: int = 128, out_dim: int = 256) -> None:
        super().__init__()
        self.pixels = PixelSkipMLP(out_dim=q_dim, hidden=256)
        self.context = nn.Sequential(
            nn.Conv2d(q_dim, q_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, q_dim),
            nn.GELU(),
        )
        self.kv_norm = nn.LayerNorm(in_dim)
        self.attn = _CrossAttention(q_dim, in_dim, q_dim, out_dim, v_dim=out_dim)
        self.out_norm = nn.LayerNorm(out_dim)
        self.q_dim = q_dim
        self.out_dim = out_dim + q_dim

    def forward(
        self, grid: torch.Tensor, batch: MaskedOlmoEarthSample, patch_size: int
    ) -> torch.Tensor:
        """Coarse grid (B, h, w, D) + batch -> (B, out_dim, H, W)."""
        q = self.pixels(batch).to(grid.dtype).permute(0, 3, 1, 2)  # (B, q, H, W)
        q = q + self.context(q)
        b, c, hh, ww = q.shape
        stride = hh / grid.shape[1]
        q_pos = sincos_2d(_grid_positions((hh, ww), 1.0, q.device), self.q_dim)
        k_pos = sincos_2d(
            _grid_positions(tuple(grid.shape[1:3]), stride, q.device), self.q_dim
        )
        qs = q.flatten(2).transpose(1, 2)
        out = self.attn(qs, self.kv_norm(grid).flatten(1, 2), q_pos, k_pos)
        out = self.out_norm(out).transpose(1, 2).reshape(b, -1, hh, ww)
        return torch.cat([out, q], dim=1)


def _conv(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1),
        nn.GroupNorm(8, cout),
        nn.GELU(),
    )


class SpatialPrior(nn.Module):
    """Conv branch on the pixels of every timestep -> maps at stride 1, 2 and 4.

    Per modality, each timestep's bands (+ a validity flag; missing values filled with
    the band mean) go through two shared 3x3 convs (stride 1 then 2); the maps are
    averaged over the valid timesteps and summed over modalities. A third conv gives the
    stride-4 map. The per-modality first convs are created on the first forward.
    """

    def __init__(self, dims: tuple[int, int, int] = (32, 64, 128)) -> None:
        super().__init__()
        self.dims = dims
        self.stem1 = nn.ModuleDict()
        self.stem2 = nn.ModuleDict()
        self.down = _conv(dims[1], dims[2], stride=2)

    def forward(
        self, batch: MaskedOlmoEarthSample
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (c1 (B, d1, H, W), c2 (B, d2, H/2, W/2), c4 (B, d3, H/4, W/4))."""
        hw = _input_hw(batch)
        c1 = c2 = None
        for m in _spatial_modalities(batch):
            x = getattr(batch, m).float()  # (B, H, W, T, C)
            mask = getattr(batch, MaskedOlmoEarthSample.get_masked_modality_name(m))
            b, h, w, t, c = x.shape
            present = (
                mask != MaskValue.MISSING.value
                if mask is not None
                else torch.ones(b, h, w, t, 1, dtype=torch.bool, device=x.device)
            )
            valid = present.any(-1)  # (B, H, W, T)
            fill_ok = present if present.shape[-1] == c else valid.unsqueeze(-1)
            x = torch.where(fill_ok, x, torch.full_like(x, 0.5))
            x = torch.cat([x, valid.unsqueeze(-1).float()], dim=-1)
            x = x.permute(0, 3, 4, 1, 2).reshape(b * t, c + 1, h, w)
            if m not in self.stem1:
                self.stem1[m] = _conv(c + 1, self.dims[0]).to(x.device)
                self.stem2[m] = _conv(self.dims[0], self.dims[1], stride=2).to(x.device)
            f1 = self.stem1[m](x)
            f2 = self.stem2[m](f1)
            # Average over the timesteps that have any valid pixel.
            wt = valid.flatten(1, 2).any(1).float()  # (B, T)
            wt = (wt / wt.sum(1, keepdim=True).clamp(min=1)).view(b, t, 1, 1, 1)
            f1 = (f1.view(b, t, *f1.shape[1:]) * wt.to(f1.dtype)).sum(1)
            f2 = (f2.view(b, t, *f2.shape[1:]) * wt.to(f2.dtype)).sum(1)
            f1 = _up(f1, hw)
            f2 = _up(f2, (hw[0] // 2, hw[1] // 2))
            c1 = f1 if c1 is None else c1 + f1
            c2 = f2 if c2 is None else c2 + f2
        assert c1 is not None and c2 is not None
        return c1, c2, self.down(c2)


class AdapterLite(nn.Module):
    """ViT-Adapter-lite: spatial prior + 2 injector / extractor interactions (module doc).

    ``begin(batch)`` must be called before the encoder forward and ``finish()`` after it;
    in between, hooks on the encoder blocks run the interactions.
    """

    def __init__(self, backbone: nn.Module, patch_size: int, dim: int = 128) -> None:
        super().__init__()
        blocks = backbone.blocks
        if getattr(backbone, "use_flash_attn", False):
            raise NotImplementedError("adapter head does not support packed (flash) tokens")
        embed = blocks[0].norm1.normalized_shape[0]
        self.patch_size = patch_size
        self.dim = dim
        self.num_register = int(getattr(backbone, "num_register_tokens", 0) or 0)
        self.rope_scale = float(getattr(backbone, "rope_coordinate_scale", 1.0))
        self.prior = SpatialPrior((32, 64, dim))
        self.inj_norm = nn.ModuleList([nn.LayerNorm(embed) for _ in range(2)])
        self.injectors = nn.ModuleList(
            [_CrossAttention(embed, dim, dim, embed, zero_init=True) for _ in range(2)]
        )
        self.ext_norm = nn.ModuleList([nn.LayerNorm(embed) for _ in range(2)])
        self.extractors = nn.ModuleList(
            [_CrossAttention(dim, embed, dim, dim) for _ in range(2)]
        )
        self.ffn_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
                for _ in range(2)
            ]
        )
        self.up2 = nn.ConvTranspose2d(dim, 64, kernel_size=2, stride=2)
        self.fuse2 = nn.Sequential(nn.GroupNorm(8, 64), nn.GELU())
        self.up1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.lat1 = nn.Conv2d(32, 64, kernel_size=1)
        self.fuse1 = nn.Sequential(nn.GroupNorm(8, 64), nn.GELU())
        self.out_dim = 64
        self._state: dict[str, Any] | None = None
        mid = len(blocks) // 2
        # The hooks hold the backbone -> head reference; the backbone is a private
        # copy (run_finetune_eval), so they do not outlive the fine-tuning.
        blocks[0].register_forward_pre_hook(self._pre_first, with_kwargs=True)
        blocks[mid - 1].register_forward_hook(self._after_mid, with_kwargs=True)
        blocks[-1].register_forward_hook(self._after_last, with_kwargs=True)

    def begin(self, batch: MaskedOlmoEarthSample) -> None:
        """Compute the spatial prior for this batch and arm the hooks."""
        c1, c2, c4 = self.prior(batch)
        b, d, h, w = c4.shape
        pos = sincos_2d(_grid_positions((h, w), 4.0, c4.device), self.dim)
        self._state = {
            "c1": c1,
            "c2": c2,
            "c": c4.flatten(2).transpose(1, 2),  # (B, h * w, dim)
            "hw": (h, w),
            "c_pos": pos,
        }

    def _token_pos(self, kwargs: dict[str, Any], n: int) -> torch.Tensor:
        pos = kwargs.get("rope_positions")
        if pos is None:
            raise NotImplementedError("adapter head needs a RoPE encoder (token positions)")
        if kwargs.get("cu_seqlens") is not None:
            raise NotImplementedError("adapter head does not support packed tokens")
        pix = pos[..., -2:].float() / self.rope_scale + (self.patch_size - 1) / 2
        return sincos_2d(pix, self.dim)

    def _inject(self, i: int, tokens: torch.Tensor, kwargs: dict[str, Any]) -> torch.Tensor:
        st = self._state
        assert st is not None
        delta = self.injectors[i](
            self.inj_norm[i](tokens),
            st["c"].to(tokens.dtype),
            self._token_pos(kwargs, tokens.shape[1]),
            st["c_pos"],
        )
        if self.num_register:
            delta = torch.cat(
                [torch.zeros_like(delta[:, : self.num_register]), delta[:, self.num_register :]],
                dim=1,
            )
        return tokens + delta.to(tokens.dtype)

    def _extract(self, i: int, tokens: torch.Tensor, kwargs: dict[str, Any]) -> None:
        st = self._state
        assert st is not None
        mask = kwargs.get("attn_mask")
        if mask is not None and (mask.dim() != 2 or mask.dtype != torch.bool):
            mask = None
        c = st["c"].to(tokens.dtype)
        c = c + self.extractors[i](
            c, self.ext_norm[i](tokens), st["c_pos"], self._token_pos(kwargs, tokens.shape[1]), mask
        )
        st["c"] = c + self.ffns[i](self.ffn_norm[i](c))

    def _pre_first(self, module: nn.Module, args: tuple, kwargs: dict[str, Any]) -> Any:
        if self._state is None:
            return None
        if "x" in kwargs:
            kwargs = dict(kwargs)
            kwargs["x"] = self._inject(0, kwargs["x"], kwargs)
            return args, kwargs
        return (self._inject(0, args[0], kwargs), *args[1:]), kwargs

    def _after_mid(
        self, module: nn.Module, args: tuple, kwargs: dict[str, Any], output: torch.Tensor
    ) -> Any:
        if self._state is None:
            return None
        self._extract(0, output, kwargs)
        return self._inject(1, output, kwargs)

    def _after_last(
        self, module: nn.Module, args: tuple, kwargs: dict[str, Any], output: torch.Tensor
    ) -> Any:
        if self._state is None:
            return None
        self._extract(1, output, kwargs)
        return None

    def finish(self, hw: tuple[int, int]) -> torch.Tensor:
        """Fuse the adapter maps into per-pixel features (B, out_dim, H, W); disarm the hooks."""
        st = self._state
        if st is None:
            raise RuntimeError("AdapterLite.finish without begin")
        self._state = None
        b = st["c"].shape[0]
        c4 = st["c"].transpose(1, 2).reshape(b, self.dim, *st["hw"])
        c2 = st["c2"].to(c4.dtype)
        x = self.fuse2(_up(self.up2(c4), tuple(c2.shape[-2:])) + c2)
        c1 = st["c1"].to(c4.dtype)
        x = self.fuse1(_up(self.up1(x), tuple(c1.shape[-2:])) + self.lat1(c1))
        return _up(x, hw)


class R4BHead(nn.Module):
    """One of the R4B heads (module doc): per-pixel features -> linear."""

    def __init__(
        self, mode: str, num_classes: int, patch_size: int, backbone: nn.Module
    ) -> None:
        """Initialize; the width-dependent layers are built on the first forward."""
        super().__init__()
        if mode not in R4B_HEADS:
            raise ValueError(f"unknown ft_r4b_head {mode!r}; expected one of {R4B_HEADS}")
        self.mode = mode
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.coarse_readout = mode in _COARSE_READOUT
        depth = len(backbone.blocks)
        # Encoder blocks (1-indexed counts) whose outputs the multi-layer head reads.
        self.capture_blocks: tuple[int, ...] = (
            tuple(depth * k // 4 for k in (1, 2, 3)) if mode in ("ml", "mlr") else ()
        )
        # Whether the head reads the encoder's final patch tokens.
        self.needs_final_tokens = mode in ("ml", "mlr", "dca", "pga")
        self.adapter: AdapterLite | None = (
            AdapterLite(backbone, patch_size) if mode in ("adr", "ada") else None
        )
        self.levels: nn.ModuleList | None = None
        self.pyramid: DeconvPyramid | None = None
        self.upsampler: PixelGuidedUpsampler | None = None
        self.out: nn.Linear | None = None

    def begin(self, batch: MaskedOlmoEarthSample) -> None:
        """Call before the encoder forward (arms the adapter hooks)."""
        if self.adapter is not None:
            self.adapter.begin(batch)

    @staticmethod
    def _pooled(tam: TokensAndMasks, dtype: torch.dtype) -> torch.Tensor:
        return pool_unmasked_tokens(tam, PoolingType.MEAN, spatial_pooling=True).to(dtype)

    def features(
        self,
        readout: torch.Tensor,
        batch: MaskedOlmoEarthSample,
        intermediates: list[TokensAndMasks] | None,
        final_tokens: TokensAndMasks | None,
    ) -> torch.Tensor:
        """Per-pixel features (B, F, H, W)."""
        hw = _input_hw(batch)
        dim = readout.shape[-1]
        dev = readout.device
        if self.needs_final_tokens and final_tokens is None:
            raise ValueError(f"r4b head {self.mode} needs the encoder's final patch tokens")
        parts: list[torch.Tensor] = []
        if self.mode not in ("dcr", "pgr"):
            parts.append(_up(readout.permute(0, 3, 1, 2), hw))
        if self.mode in ("ml", "mlr"):
            intermediates = intermediates or []
            if len(intermediates) != len(self.capture_blocks):
                raise ValueError(
                    f"expected {len(self.capture_blocks)} intermediate block outputs, got "
                    f"{len(intermediates)} (encoder.capture_block_outputs not set?)"
                )
            if self.levels is None:
                self.levels = nn.ModuleList(
                    [_TokenLevel(dim, _LEVEL_DIM) for _ in range(len(intermediates) + 1)]
                ).to(dev)
            assert final_tokens is not None
            for lvl, tam in zip(self.levels, [*intermediates, final_tokens]):
                parts.append(_up(lvl(self._pooled(tam, readout.dtype)), hw))
        elif self.mode in ("dcr", "dca"):
            if self.pyramid is None:
                self.pyramid = DeconvPyramid(dim, self.patch_size).to(dev)
            src = readout if self.mode == "dcr" else self._pooled(final_tokens, readout.dtype)
            parts.append(self.pyramid(src, hw))
        elif self.mode in ("pgr", "pga"):
            if self.upsampler is None:
                self.upsampler = PixelGuidedUpsampler(dim).to(dev)
            src = readout if self.mode == "pgr" else self._pooled(final_tokens, readout.dtype)
            parts.append(self.upsampler(src, batch, self.patch_size))
        else:
            assert self.adapter is not None
            parts.append(self.adapter.finish(hw))
        return torch.cat(parts, dim=1)

    def forward(
        self,
        readout: torch.Tensor,
        batch: MaskedOlmoEarthSample,
        intermediates: list[TokensAndMasks] | None = None,
        final_tokens: TokensAndMasks | None = None,
        reduce: str | None = None,
    ) -> torch.Tensor:
        """Readout grid (B, h, w, D) -> logits.

        reduce None: every pixel, (B, C, H, W). "center": pixel [H // 2, W // 2],
        (B, C). "mean": the mean over pixels, (B, C).
        """
        feats = self.features(readout, batch, intermediates, final_tokens)
        if self.out is None:
            self.out = nn.Linear(feats.shape[1], self.num_classes).to(feats.device)
            n = sum(p.numel() for p in self.parameters())
            logger.info(
                f"R4B head {self.mode}: {feats.shape[1]} features per pixel, "
                f"{n / 1e6:.2f}M head parameters"
            )
        if reduce == "center":
            return self.out(feats[:, :, feats.shape[2] // 2, feats.shape[3] // 2])
        if reduce == "mean":
            return self.out(feats.mean(dim=(2, 3)))
        return self.out(feats.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
