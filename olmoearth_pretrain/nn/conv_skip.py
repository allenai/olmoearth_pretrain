"""Conv skip path: a small conv stem on raw 10 m pixels of the encoder-visible inputs.

The ViT tokenizes at a coarse patch size (8 px = 80 m), which is cheap but loses
sub-patch detail. The conv skip path keeps that detail at pixel resolution:

* per modality, a temporal summary of the encoder-visible inputs: the masked mean
  and masked standard deviation of every band over the timesteps where that band's
  token is visible, plus the fraction of visible timesteps (``2 * num_bands + 1``
  channels);
* inputs the online encoder does not see never enter the summary, and a pixel with
  no visible timestep of a modality drops out of that modality's features (no
  leakage of decoder targets into the decoder's queries);
* a per-modality 2-layer 3x3 conv on that summary, averaged over the modalities
  visible at each pixel (``mean``, ``[B, H, W, C]``).

Running the convs once per modality on a temporal summary, rather than on every
timestep's image, keeps the stem cheap at inference (the per-timestep stem cost
more than the ViT itself on 32 px tiles); per-timestep information still flows
through the token path.

In pretraining the decoder adds a projection of these features, read at the pixel
each masked token is scored on (pixel targets), to that token's query, so the
per-pixel prediction fuses token context (via cross-attention to the location
tokens) with local pixel features. In fine-tuning the same module runs on unmasked
inputs (``visible_only=False``) and its features feed a U-Net-style head.
"""

import logging
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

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
    """Per-modality conv stems on masked temporal summaries, averaged over modalities."""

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
            in_ch = 2 * spec.num_bands + 1  # mean, std per band + visible fraction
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
        self.norm = nn.LayerNorm(out_dim)

    @staticmethod
    def temporal_summary(data: Tensor, ch_visible: Tensor) -> Tensor:
        """Masked per-band mean and std over time plus the visible-time fraction.

        Args:
            data: ``[B, H, W, T, C]`` inputs.
            ch_visible: ``[B, H, W, T, C]`` bool, which inputs may be used.

        Returns:
            ``[B, H, W, 2C + 1]`` float32.
        """
        vis = ch_visible.to(torch.float32)
        x = torch.where(ch_visible, data, torch.zeros_like(data)).to(torch.float32)
        n = vis.sum(dim=3)  # [B, H, W, C]
        n_safe = n.clamp(min=1.0)
        mean = x.sum(dim=3) / n_safe
        var = (x * x).sum(dim=3) / n_safe - mean * mean
        # std is 0 with fewer than two visible timesteps; the eps keeps sqrt's
        # gradient finite.
        std = torch.sqrt(var.clamp(min=0.0) + 1e-6) * (n > 1).to(torch.float32)
        frac = ch_visible.any(dim=-1).to(torch.float32).mean(dim=3, keepdim=True)
        return torch.cat([mean, std, frac], dim=-1)

    def forward(
        self, sample: MaskedOlmoEarthSample, visible_only: bool = True
    ) -> dict[str, Tensor]:
        """Compute pixel features.

        Args:
            sample: the (masked) input sample; spatial fields ``[B, H, W, T, C]``,
                masks ``[B, H, W, T, num_bandsets]``.
            visible_only: use only ONLINE_ENCODER inputs (pretraining). False uses
                every non-MISSING input (fine-tuning / inference).

        Returns:
            ``mean`` ``[B, H, W, C]`` (features averaged over the modalities with
            a visible timestep at that pixel) and ``count`` ``[B, H, W]`` (number
            of such modalities).
        """
        feat_sum: Tensor | None = None
        count: Tensor | None = None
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
            summary = self.temporal_summary(data, ch_visible)  # [B, H, W, 2C+1]
            dtype = (
                torch.get_autocast_dtype(summary.device.type)
                if torch.is_autocast_enabled(summary.device.type)
                else summary.dtype
            )
            # NCHW view of NHWC memory (channels_last) for the convs.
            feats = self.stems[name](summary.to(dtype).permute(0, 3, 1, 2))
            feats = feats.permute(0, 2, 3, 1)  # [B, H, W, C]
            vis = (ch_visible.any(dim=-1).any(dim=-1)).to(feats.dtype)  # [B, H, W]
            feats = feats * vis.unsqueeze(-1)
            if feat_sum is None or count is None:
                feat_sum, count = feats, vis
            else:
                if feats.shape != feat_sum.shape:
                    raise ValueError(
                        f"conv skip modalities disagree on shape: {name} "
                        f"{tuple(feats.shape)} vs {tuple(feat_sum.shape)}"
                    )
                feat_sum, count = feat_sum + feats, count + vis
        if feat_sum is None or count is None:
            raise ValueError("conv skip found none of its modalities in the sample")
        mean = feat_sum / count.clamp(min=1.0).unsqueeze(-1)
        return {"mean": self.norm(mean), "count": count}


def gather_conv_features(
    feats: dict[str, Tensor],
    patch_size: int,
    pixel_offsets: Tensor | None,
) -> Tensor:
    """Read conv features at one pixel per token cell.

    Args:
        feats: ``ConvSkip.forward`` output.
        patch_size: token patch size.
        pixel_offsets: ``[B, h_p, w_p, 2]`` (row, col) pixel offsets inside each cell
            (pixel targets); None reads the cell's center pixel.

    Returns:
        ``[B, h_p, w_p, C]``.
    """
    mean = feats["mean"]
    b, h, w, _ = mean.shape
    h_p, w_p = h // patch_size, w // patch_size
    device = mean.device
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
    return mean[bidx, rows, cols]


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
