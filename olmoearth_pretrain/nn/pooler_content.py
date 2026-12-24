"""Content-conditioned location queries for the AttentionPooler (opt-in).

Without this option every location query of the
:class:`~olmoearth_pretrain.nn.flexi_vit.AttentionPooler` starts as the same learned
vector, and only 2D RoPE tells the queries apart. A per-pixel query (location-query
patch size below the token patch size) must then rebuild its pixel's detail from
attention over patch tokens that average that pixel with its neighbours.

:class:`PixelContentQuery` adds a small MLP of the query cell's own **encoder-visible**
input values to its query, as LoftUp's upsampler does (high-resolution queries from
coordinates plus pixel content, cross-attending low-resolution features):

* the Sentinel-2 L2A, Sentinel-1 and Landsat values of the cell's pixels, in 12
  calendar-month slots (by each timestep's timestamp month, as the encoder's month
  encoding reads it; several timesteps in one month are averaged);
* only values the online encoder saw: a band counts only where the mask of its band
  set is ``MaskValue.ONLINE_ENCODER`` both at the pixel and at the token the pixel
  belongs to (the encoder reads a token's mask at its first pixel). Decoder,
  target-encoder-only and missing values are zeroed, so no decoded target reaches
  the query;
* one visibility bit per (month, band set), so an unseen value (0) is not confused
  with a value at the mean;
* averaged over the cell's ``s x s`` pixels (``s`` = the location-query patch size).

The MLP's last layer is zero-initialized, so at initialization the queries (and every
output) are exactly those of the model without the option. In training, the content
term is dropped for a random ``dropout`` share of the samples, so the pooler cannot rely
on the raw spectra alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.tokenization import TokenizationConfig

# The modalities whose values condition the queries, in feature order (those the
# encoder supports).
CONTENT_QUERY_MODALITIES: tuple[str, ...] = (
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
)
NUM_MONTHS = 12
# The datasets' 2-std normalization maps the pretraining mean to 0.5.
CENTER = 0.5
# Normalized values this far from the mean (8 pretraining stds) are fill values.
CLAMP = 3.0
ENC = MaskValue.ONLINE_ENCODER.value


def _cell_sum(z: Tensor, s: int) -> Tensor:
    """``[B, H, W, t, C]`` summed over each ``s x s`` pixel cell: ``[B, H/s, W/s, t, C]``."""
    b, h, w, t, c = z.shape
    return z.reshape(b, h // s, s, w // s, s, t, c).sum((2, 4))


@dataclass(frozen=True)
class ContentModality:
    """Which of a modality's values enter the content features.

    Attributes:
        name: Modality name.
        bands: Data channels used: every band in some band set of the tokenization.
        band_set_of: For each used band, the first band set holding it (its
            visibility is that band set's).
        num_bandsets: Band sets of the modality (one visibility bit each per month).
    """

    name: str
    bands: tuple[int, ...]
    band_set_of: tuple[int, ...]
    num_bandsets: int

    @classmethod
    def build(
        cls, name: str, tokenization_config: TokenizationConfig
    ) -> ContentModality:
        """The layout of ``name`` under ``tokenization_config``."""
        spec = Modality.get(name)
        if not spec.is_spatial or spec.image_tile_size_factor != 1:
            raise ValueError(
                f"content queries need base-grid spatial modalities, not {name}"
            )
        band_sets = tokenization_config.get_bandset_indices(name)
        bands, band_set_of = [], []
        for band in range(spec.num_bands):
            sets = [k for k, members in enumerate(band_sets) if band in members]
            if sets:
                bands.append(band)
                band_set_of.append(sets[0])
        return cls(name, tuple(bands), tuple(band_set_of), len(band_sets))


class PixelContentQuery(nn.Module):
    """Zero-initialized MLP of each location query's visible pixel values (see the module docstring).

    Args:
        modalities: The content modalities, in feature order.
        tokenization_config: The encoder's tokenization (its band sets).
        pooler_dim: Width of the location queries.
        hidden_dim: Width of the MLP's hidden layer.
        dropout: Probability, per sample in training, of dropping the content term.
    """

    def __init__(
        self,
        modalities: list[str],
        tokenization_config: TokenizationConfig,
        pooler_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        """Build the MLP: xavier-uniform first layer, all-zero last layer."""
        super().__init__()
        if not modalities:
            raise ValueError(
                f"content queries need one of {list(CONTENT_QUERY_MODALITIES)}"
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"content query dropout must be in [0, 1), got {dropout}")
        self.layouts = [
            ContentModality.build(m, tokenization_config) for m in modalities
        ]
        self.dropout = float(dropout)
        num_bands = sum(len(m.bands) for m in self.layouts)
        num_bandsets = sum(m.num_bandsets for m in self.layouts)
        self.in_dim = NUM_MONTHS * (num_bands + num_bandsets)
        for m in self.layouts:
            # Buffers, so the index tensors follow the module's device (a CUDA graph
            # cannot capture a host-to-device copy).
            self.register_buffer(
                f"_bands_{m.name}", torch.tensor(m.bands), persistent=False
            )
            self.register_buffer(
                f"_band_sets_{m.name}", torch.tensor(m.band_set_of), persistent=False
            )
        self.in_proj = nn.Linear(self.in_dim, hidden_dim)
        self.act = nn.GELU()
        self.out_proj = nn.Linear(hidden_dim, pooler_dim)
        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.zeros_(self.in_proj.bias)
        # Zero: the content term starts at exactly 0 (the model without the option).
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def calendar_features(
        self,
        x: MaskedOlmoEarthSample,
        patch_size: int,
        spatial_grid: tuple[int, int],
        query_patch_size: int,
        only_decode_modalities: list[str] | tuple[str, ...] = (),
    ) -> Tensor:
        """The MLP input ``[B, q_h, q_w, in_dim]`` of every location query (float32).

        Per query cell and calendar month: the mean of each used band over the cell's
        visible (pixel, timestep) values, centred and clamped (0 if none), then one
        bit per band set: whether any of its values in the cell and month is visible.
        A modality the sample does not carry, or one in ``only_decode_modalities``,
        contributes zeros.
        """
        h, w = spatial_grid
        s = query_patch_size
        pixels_h, pixels_w = h * patch_size, w * patch_size
        q_h, q_w = pixels_h // s, pixels_w // s
        timestamps = x.timestamps
        if timestamps is None:
            raise ValueError("content queries need the sample's timestamps")
        batch, device = timestamps.shape[0], timestamps.device
        month = timestamps[..., 1].long().clamp(0, NUM_MONTHS - 1)  # [B, T]
        means: list[Tensor] = []
        bits: list[Tensor] = []
        with torch.autocast(device.type, enabled=False):
            for m in self.layouts:
                data = getattr(x, m.name, None)
                nb, nk = len(m.bands), m.num_bandsets
                if data is None or m.name in only_decode_modalities:
                    means.append(
                        torch.zeros(batch, q_h, q_w, NUM_MONTHS, nb, device=device)
                    )
                    bits.append(
                        torch.zeros(batch, q_h, q_w, NUM_MONTHS, nk, device=device)
                    )
                    continue
                mask = getattr(
                    x, MaskedOlmoEarthSample.get_masked_modality_name(m.name)
                )
                if data.shape[1] < pixels_h or data.shape[2] < pixels_w:
                    raise ValueError(
                        f"{m.name} is {tuple(data.shape)}, smaller than the token "
                        f"grid's {pixels_h}x{pixels_w} pixels"
                    )
                data = data[:, :pixels_h, :pixels_w]
                mask = mask[:, :pixels_h, :pixels_w]
                t = data.shape[3]
                # Band-set visibility: channel k of the mask, as the patch embedding
                # reads band set k (a per-band mask is uniform over a band set).
                visible = mask[..., :nk] == ENC  # [B, H, W, t, nk]
                token = visible[:, ::patch_size, ::patch_size]  # [B, h, w, t, nk]
                token = (
                    token[:, :, None, :, None]
                    .expand(batch, h, patch_size, w, patch_size, t, nk)
                    .reshape(batch, pixels_h, pixels_w, t, nk)
                )
                visible = visible & token
                values = data.float()
                if m.bands != tuple(range(data.shape[-1])):
                    values = values.index_select(-1, getattr(self, f"_bands_{m.name}"))
                band_visible = visible.index_select(
                    -1, getattr(self, f"_band_sets_{m.name}")
                ) & torch.isfinite(values)
                v = torch.where(
                    band_visible,
                    (values - CENTER).clamp(-CLAMP, CLAMP),
                    torch.zeros_like(values),
                )

                slots = F.one_hot(month[:, :t], NUM_MONTHS).float()  # [B, t, 12]
                total = torch.einsum("bijtc,btk->bijkc", _cell_sum(v, s), slots)
                count = torch.einsum(
                    "bijtc,btk->bijkc", _cell_sum(band_visible.float(), s), slots
                )
                seen = torch.einsum(
                    "bijtc,btk->bijkc", _cell_sum(visible.float(), s), slots
                )
                means.append(total / count.clamp(min=1.0))
                bits.append((seen > 0).float())
            features = torch.cat([*means, *bits], dim=-1)  # [B, q_h, q_w, 12, F_m]
        return features.flatten(3)

    def _draw_keep(self, batch: int, device: torch.device) -> Tensor:
        """``[B]`` bool: the samples whose content term is kept (training)."""
        return torch.rand(batch, device=device) >= self.dropout

    def forward(
        self,
        x: MaskedOlmoEarthSample,
        patch_size: int,
        spatial_grid: tuple[int, int],
        query_patch_size: int,
        only_decode_modalities: list[str] | tuple[str, ...] = (),
    ) -> Tensor:
        """The content term ``[B, q_h * q_w, pooler_dim]`` of each location query.

        Row-major over the query grid, as the pooler's location queries.
        """
        features = self.calendar_features(
            x, patch_size, spatial_grid, query_patch_size, only_decode_modalities
        )
        out = self.out_proj(self.act(self.in_proj(features)))
        if self.training and self.dropout > 0:
            keep = self._draw_keep(out.shape[0], out.device)
            out = out * keep[:, None, None, None].to(out.dtype)
        return out.flatten(1, 2)
