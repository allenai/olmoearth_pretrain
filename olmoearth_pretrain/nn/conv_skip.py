"""Conv skip path: a small conv stem on raw 10 m pixels of the encoder-visible inputs.

The ViT tokenizes at a coarse patch size (8 px = 80 m), which is cheap but loses
sub-patch detail. The conv skip path keeps that detail at pixel resolution:

* a per-modality 2-layer 3x3 conv stem runs on every (modality, timestep) image;
* inputs the online encoder does not see are zeroed BEFORE the stem, and each
  (modality, timestep) feature map is weighted by its per-pixel visibility, so a
  pixel whose token is masked (or missing) contributes nothing (no leakage of
  decoder targets into the decoder's queries);
* the per-modality features are averaged over the visible modalities per timestep
  (``per_t``, ``[B, T, H, W, C]``) and over all visible (modality, timestep) pairs
  (``mean``, ``[B, H, W, C]``).

In pretraining the decoder adds a projection of these features, read at the pixel
each masked token is scored on (pixel targets), to that token's query, so the
per-pixel prediction fuses token context (via cross-attention to the location
tokens) with local pixel features. In fine-tuning the same module runs on unmasked
inputs (``visible_only=False``) and its features feed a U-Net-style head.
"""

import logging
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch import Tensor

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.tokenization import TokenizationConfig

logger = logging.getLogger(__name__)

DEFAULT_CONV_SKIP_MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]


class ConvSkip(nn.Module):
    """Per-modality conv stems pooled over visible (modality, timestep) pairs."""

    def __init__(
        self,
        modalities: list[str],
        hidden_dim: int = 64,
        out_dim: int = 64,
        tokenization_config: TokenizationConfig | None = None,
    ):
        """Build one 2-layer conv stem per modality.

        Args:
            modalities: multitemporal spatial modalities to run the stem on.
            hidden_dim: width of the first conv layer.
            out_dim: output feature width.
            tokenization_config: band grouping (decides which channels belong to
                which token, i.e. which mask applies to each channel).
        """
        super().__init__()
        self.modalities = list(modalities)
        self.out_dim = out_dim
        self.tokenization_config = tokenization_config or TokenizationConfig()
        self.stems = nn.ModuleDict()
        for name in self.modalities:
            spec = Modality.get(name)
            if not (spec.is_spatial and spec.is_multitemporal):
                raise ValueError(
                    f"conv skip supports multitemporal spatial modalities, got {name}"
                )
            in_ch = spec.num_bands + 1  # +1: the pixel's visibility flag
            self.stems[name] = nn.Sequential(
                nn.Conv2d(in_ch, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(hidden_dim, out_dim, kernel_size=3, padding=1),
            )
            # Channel -> band-set index (-1 = channel not in any band set).
            channel_to_bandset = torch.full((spec.num_bands,), -1, dtype=torch.long)
            for bs_idx, idxs in enumerate(
                self.tokenization_config.get_bandset_indices(name)
            ):
                channel_to_bandset[torch.tensor(idxs, dtype=torch.long)] = bs_idx
            self.register_buffer(f"_ch2bs_{name}", channel_to_bandset, persistent=False)
        self.norm_t = nn.LayerNorm(out_dim)
        self.norm_mean = nn.LayerNorm(out_dim)

    def forward(
        self, sample: MaskedOlmoEarthSample, visible_only: bool = True
    ) -> dict[str, Tensor | None]:
        """Compute pixel features.

        Args:
            sample: the (masked) input sample; spatial fields ``[B, H, W, T, C]``,
                masks ``[B, H, W, T, num_bandsets]``.
            visible_only: use only ONLINE_ENCODER inputs (pretraining). False uses
                every non-MISSING input (fine-tuning / inference).

        Returns:
            ``per_t`` ``[B, T, H, W, C]`` (per-timestep features, mean over visible
            modalities), ``mean`` ``[B, H, W, C]`` (mean over visible modality and
            timestep pairs), ``count_t`` ``[B, T, H, W]`` (visible modalities per
            pixel and timestep).
        """
        sum_t: Tensor | None = None
        count_t: Tensor | None = None
        for name in self.modalities:
            data = getattr(sample, name, None)
            if data is None:
                continue
            mask = getattr(sample, sample.get_masked_modality_name(name))
            if visible_only:
                bs_visible = mask == MaskValue.ONLINE_ENCODER.value
            else:
                bs_visible = mask != MaskValue.MISSING.value
            ch2bs = getattr(self, f"_ch2bs_{name}")
            in_any_bs = ch2bs >= 0
            ch_visible = bs_visible[..., ch2bs.clamp(min=0)] & in_any_bs
            pixel_visible = bs_visible.any(dim=-1)  # [B, H, W, T]
            x = torch.where(ch_visible, data, torch.zeros_like(data))
            x = torch.cat([x, pixel_visible.unsqueeze(-1).to(x.dtype)], dim=-1)
            b, h, w, t, c = x.shape
            x = x.permute(0, 3, 4, 1, 2).reshape(b * t, c, h, w)
            feats = self.stems[name](x)
            feats = feats.reshape(b, t, self.out_dim, h, w).permute(0, 1, 3, 4, 2)
            vis = pixel_visible.permute(0, 3, 1, 2)  # [B, T, H, W]
            feats = feats * vis.unsqueeze(-1).to(feats.dtype)
            if sum_t is None:
                sum_t = feats
                count_t = vis.to(feats.dtype)
            else:
                if feats.shape != sum_t.shape:
                    raise ValueError(
                        f"conv skip modalities disagree on shape: {name} "
                        f"{tuple(feats.shape)} vs {tuple(sum_t.shape)}"
                    )
                sum_t = sum_t + feats
                count_t = count_t + vis.to(feats.dtype)
        if sum_t is None or count_t is None:
            raise ValueError("conv skip found none of its modalities in the sample")
        per_t = sum_t / count_t.clamp(min=1.0).unsqueeze(-1)
        mean = sum_t.sum(dim=1) / count_t.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
        return {
            "per_t": self.norm_t(per_t),
            "mean": self.norm_mean(mean),
            "count_t": count_t,
        }


def gather_conv_features(
    feats: dict[str, Tensor | None],
    patch_size: int,
    pixel_offsets: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Read conv features at one pixel per token cell.

    Args:
        feats: ``ConvSkip.forward`` output.
        patch_size: token patch size.
        pixel_offsets: ``[B, h_p, w_p, 2]`` (row, col) pixel offsets inside each cell
            (pixel targets); None reads the cell's center pixel.

    Returns:
        ``(per_t_q [B, h_p, w_p, T, C], mean_q [B, h_p, w_p, C])``.
    """
    per_t = feats["per_t"]
    mean = feats["mean"]
    assert per_t is not None and mean is not None
    b, _, h, w, _ = per_t.shape
    h_p, w_p = h // patch_size, w // patch_size
    device = per_t.device
    if pixel_offsets is None:
        pixel_offsets = torch.full(
            (b, h_p, w_p, 2), patch_size // 2, dtype=torch.long, device=device
        )
    rows = (
        torch.arange(h_p, device=device).view(1, h_p, 1) * patch_size
        + pixel_offsets[..., 0]
    )
    cols = (
        torch.arange(w_p, device=device).view(1, 1, w_p) * patch_size
        + pixel_offsets[..., 1]
    )
    bidx = torch.arange(b, device=device).view(b, 1, 1)
    # per_t: [B, T, H, W, C] -> [B, H, W, T, C] then gather.
    per_t_q = per_t.permute(0, 2, 3, 1, 4)[bidx, rows, cols]
    mean_q = mean[bidx, rows, cols]
    return per_t_q, mean_q


@dataclass
class ConvSkipConfig(Config):
    """Configuration for :class:`ConvSkip`."""

    modalities: list[str] = field(
        default_factory=lambda: list(DEFAULT_CONV_SKIP_MODALITIES)
    )
    hidden_dim: int = 64
    out_dim: int = 64

    def build(self, tokenization_config: TokenizationConfig | None = None) -> ConvSkip:
        """Build the module."""
        return ConvSkip(
            modalities=self.modalities,
            hidden_dim=self.hidden_dim,
            out_dim=self.out_dim,
            tokenization_config=tokenization_config,
        )


class PixelReconHead(nn.Module):
    """Per (modality, band set) linear head: decoded token -> that token's raw bands.

    With pixel targets each decoded token is a prediction at one pixel, so this
    reconstructs the pixel's normalized band values (MAE-style auxiliary target).
    """

    def __init__(
        self,
        modalities: list[str],
        in_dim: int,
        tokenization_config: TokenizationConfig | None = None,
    ):
        """Build the heads."""
        super().__init__()
        self.modalities = list(modalities)
        self.tokenization_config = tokenization_config or TokenizationConfig()
        self.heads = nn.ModuleDict()
        for name in self.modalities:
            for bs_idx, idxs in enumerate(
                self.tokenization_config.get_bandset_indices(name)
            ):
                self.heads[f"{name}__{bs_idx}"] = nn.Linear(in_dim, len(idxs))

    def forward(self, decoded) -> dict[str, Tensor]:  # decoded: TokensAndMasks
        """``decoded.<m>`` ``[B, h, w, T, bs, D]`` -> ``{m: [B, h, w, T, C], m_mask: ...}``."""
        out: dict[str, Tensor] = {}
        for name in self.modalities:
            tokens = getattr(decoded, name, None)
            if tokens is None:
                continue
            num_bands = Modality.get(name).num_bands
            pred = tokens.new_zeros((*tokens.shape[:4], num_bands))
            for bs_idx, idxs in enumerate(
                self.tokenization_config.get_bandset_indices(name)
            ):
                pred[..., idxs] = self.heads[f"{name}__{bs_idx}"](
                    tokens[..., bs_idx, :]
                ).to(pred.dtype)
            out[name] = pred
            mask_name = MaskedOlmoEarthSample.get_masked_modality_name(name)
            out[mask_name] = getattr(decoded, mask_name)
        return out
