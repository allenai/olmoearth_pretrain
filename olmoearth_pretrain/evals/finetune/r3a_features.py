"""Round-3 FT options (R3A, 2026-12-10): pixel skip head, extra pooler blocks, timestep stride.

All are off by default and selected through DownstreamTaskConfig:

* ``ft_pixel_skip`` (:class:`PixelSkipMLP`): a per-pixel MLP over the raw normalized
  input bands of every timestep and modality gives a small feature per pixel, which is
  concatenated with the location token of that pixel before the linear head. Per-pixel
  heads only: segmentation (every pixel) and center-pixel tasks (``use_center_token``,
  the center pixel); pooled heads ignore it.
* ``ft_extra_pooler_blocks`` (:func:`add_extra_pooler_blocks`): N freshly initialized
  ``[read -> self-attend]`` layers appended to the attention pooler (total depth
  ``pooler_depth + N``). Their residual output projections start at zero, so FT starts
  from the pretrained location tokens.
* ``ft_timestep_stride`` (:func:`stride_timesteps`): keep every k-th timestep of samples
  with more than :data:`MIN_STRIDE_TIMESTEPS` - 1 timesteps (train, val and test alike).
"""

from __future__ import annotations

import copy
from logging import getLogger

import torch
import torch.nn as nn
import torch.nn.functional as F

from olmoearth_pretrain.datatypes import MaskValue
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample

logger = getLogger(__name__)

# Normalized value of the band mean (NORM_NO_CLIP_2_STD maps mean - 2 std .. mean + 2 std
# to 0 .. 1); missing timesteps are filled with it.
MEAN_FILL = 0.5
# ft_timestep_stride applies only to samples with at least this many timesteps (> 6).
MIN_STRIDE_TIMESTEPS = 7


def _spatial_modalities(batch: MaskedOlmoEarthSample) -> list[str]:
    return [
        m
        for m in sorted(batch.modalities)
        if isinstance(getattr(batch, m), torch.Tensor) and getattr(batch, m).dim() == 5
    ]


class PixelSkipMLP(nn.Module):
    """Per-pixel MLP over the raw input bands: (B, H, W, T, C) per modality -> (B, H, W, out_dim).

    Per modality the T x C band values (missing bands / timesteps filled with :data:`MEAN_FILL`)
    and the T validity flags are flattened; all modalities are concatenated and mapped
    by Linear -> GELU -> Linear -> LayerNorm (the location tokens also end in a
    LayerNorm, so both halves of the head input start at the same scale). The first
    Linear is created on the first forward (its width depends on the batch), so run one
    forward before building the optimizer (run_finetune_eval's dry pass does).
    """

    def __init__(self, out_dim: int = 64, hidden: int = 256) -> None:
        """Initialize (lazily) with the output and hidden widths."""
        super().__init__()
        self.out_dim = out_dim
        self.hidden = hidden
        self.mlp: nn.Module | None = None
        self.in_dim: int | None = None

    def features(self, batch: MaskedOlmoEarthSample) -> torch.Tensor:
        """Raw per-pixel input features (B, H, W, F) in float32."""
        mods = _spatial_modalities(batch)
        hw = max(
            (getattr(batch, m).shape[1:3] for m in mods), key=lambda s: s[0] * s[1]
        )
        feats = []
        for m in mods:
            x = getattr(batch, m).float()  # (B, H, W, T, C)
            mask = getattr(batch, MaskedOlmoEarthSample.get_masked_modality_name(m))
            b, h, w, t, c = x.shape
            present = (
                mask != MaskValue.MISSING.value
                if mask is not None
                else torch.ones(b, h, w, t, 1, dtype=torch.bool, device=x.device)
            )  # (B, H, W, T, C) per band, or (B, H, W, T, S) per band set
            valid = present.any(-1)  # (B, H, W, T)
            fill_ok = present if present.shape[-1] == c else valid.unsqueeze(-1)
            x = torch.where(fill_ok, x, torch.full_like(x, MEAN_FILL))
            f = torch.cat([x.reshape(b, h, w, t * c), valid.float()], dim=-1)
            if (h, w) != tuple(hw):
                f = F.interpolate(
                    f.permute(0, 3, 1, 2), size=tuple(hw), mode="nearest"
                ).permute(0, 2, 3, 1)
            feats.append(f)
        return torch.cat(feats, dim=-1)

    def forward(self, batch: MaskedOlmoEarthSample) -> torch.Tensor:
        """Return (B, H, W, out_dim) per-pixel features."""
        f = self.features(batch)
        if self.mlp is None:
            self.in_dim = f.shape[-1]
            logger.info(
                f"PixelSkipMLP: {self.in_dim} raw inputs per pixel -> {self.out_dim}"
            )
            self.mlp = nn.Sequential(
                nn.Linear(self.in_dim, self.hidden),
                nn.GELU(),
                nn.Linear(self.hidden, self.out_dim),
                nn.LayerNorm(self.out_dim),
            ).to(f.device)
        elif f.shape[-1] != self.in_dim:
            raise ValueError(
                f"PixelSkipMLP built for {self.in_dim} inputs per pixel, got {f.shape[-1]}"
            )
        return self.mlp(f)


def center_pixel_batch(batch: MaskedOlmoEarthSample) -> MaskedOlmoEarthSample:
    """The 1 x 1 center pixel ([H // 2, W // 2], as EvalWrapper's center token) of every spatial field."""
    d = batch.as_dict()
    for k, v in d.items():
        if isinstance(v, torch.Tensor) and v.dim() == 5:
            h, w = v.shape[1] // 2, v.shape[2] // 2
            d[k] = v[:, h : h + 1, w : w + 1]
    return MaskedOlmoEarthSample.from_dict(d)


def stride_timesteps(
    batch: MaskedOlmoEarthSample, stride: int
) -> MaskedOlmoEarthSample:
    """Keep every ``stride``-th timestep when the batch has >= MIN_STRIDE_TIMESTEPS timesteps.

    Slices ``timestamps`` (B, T, 3) and every 5-D modality / mask field whose time axis
    (dim 3) has length T; static fields (T = 1) are kept.
    """
    if stride <= 1 or batch.timestamps is None:
        return batch
    t = batch.timestamps.shape[1]
    if t < MIN_STRIDE_TIMESTEPS:
        return batch
    d = batch.as_dict()
    for k, v in d.items():
        if k == "timestamps":
            d[k] = v[:, ::stride]
        elif isinstance(v, torch.Tensor) and v.dim() == 5 and v.shape[3] == t:
            d[k] = v[:, :, :, ::stride]
    return MaskedOlmoEarthSample.from_dict(d)


def _fresh_copy(block: nn.Module) -> nn.Module:
    """A re-initialized copy of a pooler Block, residual output projections zeroed.

    Linear: xavier_uniform weights, zero bias (the encoder's _init_weights); LayerNorm
    and other modules with reset_parameters: their defaults. ``attn.proj`` and
    ``mlp.fc2`` are then zeroed, so the new block is the identity at the start of FT.
    """
    new = copy.deepcopy(block)
    for mod in new.modules():
        if isinstance(mod, nn.Linear):
            nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif mod is not new and hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    for name in ("attn.proj", "mlp.fc2"):
        lin = new.get_submodule(name)
        nn.init.zeros_(lin.weight)
        if lin.bias is not None:
            nn.init.zeros_(lin.bias)
    return new


def add_extra_pooler_blocks(model: nn.Module, n: int) -> nn.Module:
    """Append ``n`` fresh ``[read -> self-attend]`` layers to the model's attention pooler (in place).

    ``model`` is the encoder (or has one at ``.encoder``). A pooler with a shared input
    norm / K/V projection (depth 1, or per_depth_read_proj off) is switched to per-depth
    ones, the pretrained pair staying with the pretrained reads; each new read gets a
    copy of the last pretrained input norm (so it reads the same normalized source) and
    a fresh K/V projection (Identity when ``attn_dim`` is set, as in v1.3).
    """
    enc = getattr(model, "encoder", model)
    pooler = getattr(enc, "attention_pooler", None)
    if pooler is None:
        raise ValueError(
            "ft_extra_pooler_blocks needs a model with an attention pooler"
        )
    depth = len(pooler.read_blocks)
    if not pooler.per_depth_read_proj:
        pooler.input_norms = nn.ModuleList(
            [copy.deepcopy(pooler.input_norm) for _ in range(depth)]
        )
        pooler.kv_projs = nn.ModuleList(
            [copy.deepcopy(pooler.kv_proj) for _ in range(depth)]
        )
        del pooler.input_norm
        del pooler.kv_proj
        pooler.per_depth_read_proj = True
    for _ in range(n):
        pooler.input_norms.append(copy.deepcopy(pooler.input_norms[depth - 1]))
        kv = copy.deepcopy(pooler.kv_projs[depth - 1])
        if isinstance(kv, nn.Linear):
            nn.init.xavier_uniform_(kv.weight)
            if kv.bias is not None:
                nn.init.zeros_(kv.bias)
        pooler.kv_projs.append(kv)
        pooler.read_blocks.append(_fresh_copy(pooler.read_blocks[depth - 1]))
        pooler.self_attn_blocks.append(_fresh_copy(pooler.self_attn_blocks[depth - 1]))
    logger.info(
        f"Attention pooler depth {depth} -> {len(pooler.read_blocks)} "
        f"({n} fresh [read -> self-attend] layers, residual outputs zero-initialized)"
    )
    return model
