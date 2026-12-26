"""Batch assembly and ``random_time_with_decode`` masking on the GPU, at static shapes.

The v1.3 data path normalizes, fills missing values and masks each sample on the CPU
(dataset ``__getitem__`` and the collator's per-sample masking loop). The lean path
ships the stored crops in their storage dtypes and does all of that here, vectorized
over the batch, with no host synchronization and no data-dependent shapes, so it can be
captured in the train step's CUDA graph.

Missing values in the compact crop set are per (sample, modality, timestep): a modality
is absent, or a timestep slot of a multitemporal modality holds no data. Pixel values are
never ``MISSING_VALUE`` inside a present slot. Token missingness is therefore uniform over
space and band sets, which is what lets the masking below follow
:class:`~olmoearth_pretrain.train.masking.RandomTimeWithDecodeMaskingStrategy` rule for
rule with batched tensor ops (it draws from the same distributions, from a different
random stream).

Opt-in encoder modality dropout (``encoder_subset_prob``, default 0): with that
probability per sample, the online encoder sees only the ``encoder_subset`` modalities
(e.g. Sentinel-2 alone, the input of the S2-only evals); see :meth:`GpuBatchAssembler.token_masks`.

Opt-in season-block time masking (``time_block = k``, default 0): in time mode the
decoded timesteps are alternating blocks of ``k`` consecutive months instead of a random
half; see :meth:`GpuBatchAssembler._time_block_keys`.

Opt-in full-sensor encode masking, per bucket (``LeanBucket.all_sensors``, passed as
``all_sensors=True``): every encodable band set encodes, time-masked; see
:meth:`GpuBatchAssembler.token_masks`.

Opt-in decoding of unused tokens (``decode_unused = f``, default 0) and of a fraction of
the decode-only maps (``map_decode_frac = g``, default 1): see
:meth:`GpuBatchAssembler.token_masks`.

Side layers (the loader's ``LeanRawBatch.side``, e.g. OSM land-use bit flags) are not
modalities: they pass through untouched. :func:`crop_columns` gives them the maps'
column crop and :func:`pool_cells` averages per-pixel values over each location query's
pixels, for training-only targets on the location tokens.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload

import numpy as np
import torch
from torch import Tensor

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.data.normalize import Normalizer, Strategy
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.tokenization import TokenizationConfig

ENC = MaskValue.ONLINE_ENCODER.value
TGT = MaskValue.TARGET_ENCODER_ONLY.value
DEC = MaskValue.DECODER.value
MIS = MaskValue.MISSING.value
# The modality the S2-only encoder dropout keeps (``encoder_subset``'s default).
SENTINEL2 = Modality.SENTINEL2_L2A.name
# ``decode_unused_kind``: which unused tokens may be decoded (see token_masks).
DECODE_UNUSED_KINDS = ("temporal", "cross", "both")
# The kinds of the DECODER tokens (``token_masks(return_kinds=True)``): the masking's own,
# added by ``decode_unused`` from an encode-role band set (temporal), from a decode-role
# one (cross).
KIND_ORIG, KIND_TEMPORAL, KIND_CROSS = 0, 1, 2
KIND_NAMES = ("orig", "temporal", "cross")

# Cloud/snow flags (:meth:`GpuBatchAssembler.cloud_snow_flags`): per optical modality,
# the stored value -> surface reflectance scale and offset, and the bands the flags read.
CLOUD_SNOW_BANDS: dict[str, tuple[float, float, dict[str, str]]] = {
    Modality.SENTINEL2_L2A.name: (
        1e-4,
        0.0,
        {"blue": "B02", "green": "B03", "nir": "B08", "swir": "B11"},
    ),
    # Landsat Collection 2 Level-2 surface reflectance.
    Modality.LANDSAT.name: (
        2.75e-5,
        -0.2,
        {"blue": "B2", "green": "B3", "nir": "B5", "swir": "B6"},
    ),
}


def masked_median(x: Tensor, valid: Tensor) -> Tensor:
    """Median of ``x`` over its ``valid`` entries along the last dim, keepdim.

    As ``numpy.nanmedian`` (the mean of the two middle values for an even count), with
    static shapes and no host synchronization; 0 where no entry is valid.
    """
    n = valid.sum(-1, keepdim=True)
    ordered = torch.where(valid, x, torch.inf).sort(dim=-1).values
    lower = ordered.gather(-1, ((n - 1) // 2).clamp(min=0))
    upper = ordered.gather(-1, (n // 2).clamp(max=x.shape[-1] - 1))
    return torch.where(n > 0, (lower + upper) / 2, 0.0)


def cloud_snow_flags(
    blue: Tensor,
    green: Tensor,
    nir: Tensor,
    swir: Tensor,
    valid: Tensor,
    snow: bool = True,
) -> Tensor:
    """Cloud (and snow) flags of reflectance time series ``[..., T]`` (bool, same shape).

    The monthly composites carry clouds and snow with no mask; this flags them per
    observation (``research/innovation_round1.md`` #4):

    * snow: NDSI ``(green - swir) / (green + swir) > 0.4``, ``nir > 0.11`` and
      ``green > 0.1``;
    * cloud: not snow, ``blue > 0.12`` and ``blue`` more than 0.08 above the median of
      the series' valid observations (a temporal outlier, so that surfaces that are
      always bright, such as deserts and roofs, are not flagged).

    Args:
        blue: ``[..., T]`` blue surface reflectance (S2 B02, Landsat B2).
        green: ``[..., T]`` green (B03, B3).
        nir: ``[..., T]`` near infrared (B08, B5).
        swir: ``[..., T]`` shortwave infrared 1.6 um (B11, B6).
        valid: ``[..., T]`` the observations with data (others are never flagged and
            do not enter the median).
        snow: Also flag snow (False: cloud only).
    """
    ndsi = (green - swir) / (green + swir + 1e-6)
    is_snow = (ndsi > 0.4) & (nir > 0.11) & (green > 0.1)
    cloud = (blue > masked_median(blue, valid) + 0.08) & (blue > 0.12) & ~is_snow
    flags = (cloud | is_snow) if snow else cloud
    return flags & valid


def crop_columns(x: Tensor, col0: Tensor, pixels: int) -> Tensor:
    """The column crop of :meth:`GpuBatchAssembler.assemble`, for a pass-through tensor.

    ``x``: ``[B, P, S, ...]`` stored rows of the crop (``P = pixels`` rows of the
    ``S``-column stored window, as the loader reads every layer); returns ``[B, P, P,
    ...]``, columns ``col0 .. col0 + P - 1`` of each sample, in ``x``'s dtype.
    """
    batch, p = x.shape[:2]
    cols = col0[:, None] + torch.arange(pixels, device=col0.device)  # [B, P]
    rest = x.shape[3:]
    index = cols.view(batch, 1, pixels, *([1] * len(rest))).expand(
        batch, p, pixels, *rest
    )
    return x.gather(2, index)


def pool_cells(x: Tensor, cell: int) -> Tensor:
    """Means over ``cell x cell`` pixel blocks: ``[B, H, W, K]`` -> ``[B, N, K]``.

    ``N = (H / cell) * (W / cell)`` cells in row-major order: the order of the location
    tokens of a bucket whose location-query patch size is ``cell``.
    """
    b, height, width, k = x.shape
    if height % cell or width % cell:
        raise ValueError(f"cell size {cell} does not divide {height}x{width}")
    h, w = height // cell, width // cell
    return x.view(b, h, cell, w, cell, k).mean((2, 4)).reshape(b, h * w, k)


def normalization_bounds(modality: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-band ``(min, max)`` the pretraining dataset normalizes ``modality`` with.

    ``OlmoEarthDataset.normalize_image`` uses the computed stats (mean +- 2 std) and
    falls back to the predefined min/max when the modality has no computed entry.
    """
    spec = Modality.get(modality)
    try:
        config = Normalizer(Strategy.COMPUTED).norm_config[spec.name]
        mean = np.array([config[b]["mean"] for b in spec.band_order], dtype=np.float64)
        std = np.array([config[b]["std"] for b in spec.band_order], dtype=np.float64)
        return mean - 2 * std, mean + 2 * std
    except KeyError:
        config = Normalizer(Strategy.PREDEFINED).norm_config[spec.name]
        lo = np.array([config[b]["min"] for b in spec.band_order], dtype=np.float64)
        hi = np.array([config[b]["max"] for b in spec.band_order], dtype=np.float64)
        return lo, hi


@dataclass
class ModalityLayout:
    """How one modality is stored in a lean batch and masked.

    Attributes:
        name: Modality name.
        multitemporal: Stored with the 12-slot timeline (else one timestep).
        num_bands: Bands, in ``Modality.get(name).band_order``.
        num_bandsets: Token band sets (from the tokenization config).
        decode_only: Never encoded: every valid token is decoded.
        unsigned16: Stored as uint16 (shipped as int16 bits, widened on the GPU).
    """

    name: str
    multitemporal: bool
    num_bands: int
    num_bandsets: int
    decode_only: bool
    unsigned16: bool = False


def build_layouts(
    modalities: list[str],
    multitemporal: list[str],
    only_decode_modalities: list[str],
    tokenization_config: TokenizationConfig | None,
    unsigned16: list[str],
) -> list[ModalityLayout]:
    """Layouts for the training modalities, in the given order."""
    tokenization_config = tokenization_config or TokenizationConfig()
    layouts = []
    for name in modalities:
        spec = Modality.get(name)
        if not spec.is_spatial or spec.image_tile_size_factor != 1:
            raise ValueError(
                f"lean batches support base-grid spatial modalities, not {name}"
            )
        layouts.append(
            ModalityLayout(
                name=name,
                multitemporal=name in multitemporal,
                num_bands=spec.num_bands,
                num_bandsets=tokenization_config.get_num_bandsets(name),
                decode_only=name in only_decode_modalities,
                unsigned16=name in unsigned16,
            )
        )
    return layouts


class GpuBatchAssembler(torch.nn.Module):
    """Normalize, crop, time-gather and mask a lean raw batch on the GPU.

    Holds the per-band normalization constants as buffers. Not part of the model: it
    has no parameters and is never saved.

    Args:
        layouts: The training modalities' layouts.
        encode_ratio: The masking strategy's encode ratio.
        decode_ratio: The masking strategy's decode ratio.
        random_ratio: The masking strategy's random-fill probability.
        encoder_subset_prob: Probability, per sample, that the online encoder sees only
            the ``encoder_subset`` modalities (see :meth:`token_masks`). 0 (default):
            off, the masks and random draws exactly as without the option.
        encoder_subset: The encodable modalities such a sample keeps (default
            Sentinel-2 only).
        time_block: Season-block time masking (see :meth:`_time_block_keys`): in
            time mode, decode alternating blocks of ``time_block`` consecutive
            timesteps (months) with a random phase instead of a random subset, with
            the same numbers of encoded and decoded timesteps. 0 (default): off, the
            masks and random draws exactly as without the option.
        decode_unused: Decode unused tokens (see :meth:`token_masks`): the fraction
            ``f`` in ``[0, 1]`` of each encodable band set's eligible unused tokens
            that become DECODER. 0 (default): off, the masks and random draws exactly
            as without the option.
        decode_unused_kind: Which unused tokens are eligible: ``"temporal"``,
            ``"cross"`` or ``"both"`` (see :meth:`token_masks`).
        map_decode_frac: Decode only a random fraction ``g`` in ``(0, 1]`` of each
            decode-only modality's valid tokens (see :meth:`token_masks`). 1 (default):
            off, every valid token decoded and the random draws as without the option.
    """

    def __init__(
        self,
        layouts: list[ModalityLayout],
        encode_ratio: float,
        decode_ratio: float,
        random_ratio: float,
        encoder_subset_prob: float = 0.0,
        encoder_subset: Sequence[str] = (SENTINEL2,),
        time_block: int = 0,
        decode_unused: float = 0.0,
        decode_unused_kind: str = "both",
        map_decode_frac: float = 1.0,
    ) -> None:
        """Build the assembler for these modality layouts and masking ratios."""
        super().__init__()
        self.layouts = layouts
        self.encode_ratio = float(encode_ratio)
        self.decode_ratio = float(decode_ratio)
        self.random_ratio = float(random_ratio)
        self.encoder_subset_prob = float(encoder_subset_prob)
        self.encoder_subset = tuple(encoder_subset)
        if not 0.0 <= self.encoder_subset_prob <= 1.0:
            raise ValueError(
                f"encoder_subset_prob must be in [0, 1], got {encoder_subset_prob}"
            )
        self.time_block = int(time_block)
        if self.time_block < 0:
            raise ValueError(f"time_block must be >= 0, got {time_block}")
        self.decode_unused = float(decode_unused)
        if not 0.0 <= self.decode_unused <= 1.0:
            raise ValueError(f"decode_unused must be in [0, 1], got {decode_unused}")
        if decode_unused_kind not in DECODE_UNUSED_KINDS:
            raise ValueError(
                f"decode_unused_kind must be one of {DECODE_UNUSED_KINDS}, got "
                f"{decode_unused_kind!r}"
            )
        self.decode_unused_kind = decode_unused_kind
        self.map_decode_frac = float(map_decode_frac)
        if not 0.0 < self.map_decode_frac <= 1.0:
            raise ValueError(
                f"map_decode_frac must be in (0, 1], got {map_decode_frac}"
            )
        if not any(m.decode_only for m in layouts):
            # RandomTimeWithDecodeMaskingStrategy has a special case for a sample with a
            # single encodable band set and no decode-only modality in the batch; it is
            # unreachable whenever a decode-only modality is present, so it is not
            # implemented here.
            raise ValueError("lean masking requires at least one decode-only modality")
        self.multitemporal = [m.name for m in layouts if m.multitemporal]
        self.static = [m.name for m in layouts if not m.multitemporal]
        units_mt = [
            m.multitemporal
            for m in layouts
            if not m.decode_only
            for _ in range(m.num_bandsets)
        ]
        # A buffer, not a per-call tensor: creating a tensor from a Python list inside
        # the step would be a host-to-device copy, which a CUDA graph cannot capture.
        self.register_buffer(
            "_unit_mt", torch.tensor(units_mt, dtype=torch.bool), persistent=False
        )
        if self.encoder_subset_prob > 0:
            encodable = {m.name for m in layouts if not m.decode_only}
            unknown = set(self.encoder_subset) - encodable
            if unknown or not self.encoder_subset:
                raise ValueError(
                    f"encoder_subset {list(self.encoder_subset)} must be encodable "
                    f"training modalities ({sorted(encodable)})"
                )
            # [U] whether each encodable band set belongs to a kept modality.
            units_kept = [
                m.name in self.encoder_subset
                for m in layouts
                if not m.decode_only
                for _ in range(m.num_bandsets)
            ]
            self.register_buffer(
                "_unit_kept",
                torch.tensor(units_kept, dtype=torch.bool),
                persistent=False,
            )
        for m in layouts:
            lo, hi = normalization_bounds(m.name)
            self.register_buffer(
                f"_min_{m.name}",
                torch.tensor(lo, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                f"_scale_{m.name}",
                torch.tensor(1.0 / (hi - lo), dtype=torch.float32),
                persistent=False,
            )

    # ----------------------------------------------------------------- assembly

    def assemble(
        self,
        raw: dict[str, Tensor],
        col0: Tensor,
        slots: Tensor,
        valid_mt: Tensor,
        present: Tensor,
        pixels: int,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Crop, gather timesteps, normalize and fill missing values.

        Args:
            raw: Per modality ``[B, P, S, T_s, C]`` stored values: ``P = pixels`` rows of
                the stored ``S``-column crop, starting at the sample's crop row, and
                ``T_s`` the stored timeline (1 for single-timestep modalities).
            col0: ``[B]`` first column of each sample's crop.
            slots: ``[B, M_mt, T]`` stored timeline slot of each output timestep, per
                multitemporal modality (in ``self.multitemporal`` order).
            valid_mt: ``[B, M_mt, T]`` whether that slot holds data (and the modality is
                present).
            present: ``[B, M_static]`` whether each single-timestep modality is present.
            pixels: Crop side ``P``.

        Returns:
            Per modality the normalized float32 ``[B, P, P, T_m, C]`` data (with
            ``MISSING_VALUE`` where missing), and per modality the ``[B, T_m]`` token
            validity.
        """
        batch = col0.shape[0]
        cols = col0[:, None] + torch.arange(pixels, device=col0.device)  # [B, P]
        data: dict[str, Tensor] = {}
        valid: dict[str, Tensor] = {}
        for m in self.layouts:
            x = raw[m.name]
            _, p, _, t_stored, c = x.shape
            index = cols[:, None, :, None, None].expand(batch, p, pixels, t_stored, c)
            x = x.gather(2, index)
            if m.multitemporal:
                j = self.multitemporal.index(m.name)
                t = slots.shape[-1]
                index = slots[:, j][:, None, None, :, None].expand(
                    batch, p, pixels, t, c
                )
                x = x.gather(3, index)
                ok = valid_mt[:, j]
            else:
                ok = present[:, self.static.index(m.name)][:, None]
            if m.unsigned16:
                x = x.to(torch.int32) & 0xFFFF
            x = (x.float() - getattr(self, f"_min_{m.name}")) * getattr(
                self, f"_scale_{m.name}"
            )
            x = torch.where(ok[:, None, None, :, None], x, float(MISSING_VALUE))
            data[m.name] = x
            valid[m.name] = ok
        return data, valid

    def timeline_pixels(
        self,
        raw: dict[str, Tensor],
        col0: Tensor,
        name: str,
        pixels: int,
        bands: Tensor | None = None,
    ) -> Tensor:
        """A modality's crop over its whole stored timeline, unnormalized.

        As :meth:`assemble`'s column crop, but every stored slot and no normalization
        or missing-value fill: ``[B, P, P, T_s, C]`` float32 stored values (unsigned
        widened), with ``C`` the ``bands`` (an index tensor into the band order) or
        all bands. Slots without data hold whatever the set stores there.
        """
        unsigned16 = False
        for m in self.layouts:
            if m.name == name:
                unsigned16 = m.unsigned16
        x = raw[name]
        if bands is not None:
            x = x.index_select(-1, bands)
        batch, p, _, t_stored, c = x.shape
        cols = col0[:, None] + torch.arange(pixels, device=col0.device)
        index = cols[:, None, :, None, None].expand(batch, p, pixels, t_stored, c)
        x = x.gather(2, index)
        if unsigned16:
            x = x.to(torch.int32) & 0xFFFF
        return x.float()

    def cloud_snow_flags(self, name: str, x: Tensor, snow: bool = True) -> Tensor:
        """``[..., T]`` cloud (and snow) flags of normalized ``[..., T, C]`` values.

        ``x`` holds an optical modality (a key of :data:`CLOUD_SNOW_BANDS`) as
        :meth:`assemble` returns it (``MISSING_VALUE`` where missing); its normalization
        is undone to surface reflectance, then :func:`cloud_snow_flags` flags each
        observation against the series along ``T`` (the bucket's window of months).
        """
        refl_scale, refl_offset, bands = CLOUD_SNOW_BANDS[name]
        order = Modality.get(name).band_order
        minimum = getattr(self, f"_min_{name}")
        scale = getattr(self, f"_scale_{name}")

        def reflectance(band: str) -> Tensor:
            i = order.index(bands[band])
            return (x[..., i] / scale[i] + minimum[i]) * refl_scale + refl_offset

        return cloud_snow_flags(
            reflectance("blue"),
            reflectance("green"),
            reflectance("nir"),
            reflectance("swir"),
            x[..., 0] != MISSING_VALUE,
            snow=snow,
        )

    # ------------------------------------------------------------------ masking

    @staticmethod
    def _ranks(keys: Tensor) -> Tensor:
        """Position of each entry in an ascending sort of ``keys`` along the last dim."""
        order = keys.argsort(dim=-1)
        positions = torch.arange(keys.shape[-1], device=keys.device).expand_as(order)
        return torch.empty_like(order).scatter_(-1, order, positions)

    @staticmethod
    def _draw_mask_randoms(
        batch: int,
        timesteps: int,
        num_units: int,
        num_tokens: int,
        device: torch.device,
        encoder_subset: bool = False,
        time_block: bool = False,
        decode_unused: bool = False,
        map_tokens: int = 0,
    ) -> tuple[Tensor, ...]:
        """The uniform draws of :meth:`token_masks`, in its order.

        Per sample (random fill or not), per timestep, per band set and per token, then,
        with ``encoder_subset``, per sample (encoder subset or not), then, with
        ``time_block``, per sample (the block phase), then, with ``decode_unused``, per
        band set and token (which unused tokens to decode), then, with ``map_tokens >
        0``, per sample and decode-only token (which map tokens to decode). The
        optional ones are drawn last, so the draws before them are the same numbers as
        without them. One method, so a compiled caller can leave the draws to eager
        code.
        """
        draws: tuple[Tensor, ...] = (
            torch.rand(batch, device=device),
            torch.rand(batch, timesteps, device=device),
            torch.rand(batch, num_units, device=device),
            torch.rand(batch, num_units, num_tokens, device=device),
        )
        if encoder_subset:
            draws += (torch.rand(batch, device=device),)
        if time_block:
            draws += (torch.rand(batch, device=device),)
        if decode_unused:
            draws += (torch.rand(batch, num_units, num_tokens, device=device),)
        if map_tokens > 0:
            draws += (torch.rand(batch, map_tokens, device=device),)
        return draws

    @staticmethod
    def _time_block_keys(draw_time: Tensor, draw_phase: Tensor, k: int) -> Tensor:
        """``[B, T]`` sort keys in ``[0, 1)`` that decode alternating ``k``-month blocks.

        :meth:`token_masks` encodes the ``ceil(n_t * encode_ratio)`` timesteps with data
        that have the lowest keys and decodes the rest. Each sample draws a phase
        ``off`` uniform in ``{0, ..., 2k - 1}`` (from ``draw_phase``, ``[B]``), and
        timestep ``t`` has phase ``(t + off) mod 2k``: phases ``k .. 2k - 1`` form the
        decode blocks, ``0 .. k - 1`` the encode blocks between them. Every key of a
        decode block is above every key of an encode block, so when the decode blocks
        hold exactly the timesteps to decode (e.g. 12 timesteps with data and ``2k``
        dividing 12, as for ``k`` = 1, 2, 3 or 6 at encode ratio 0.5), they are the
        decoded ones. Otherwise (missing months, other window lengths) the counts still
        rule: if the blocks hold too many, a block gives up its last month(s) first; if
        too few, the month right after a decode block is decoded first (extending it),
        then the next. Ties go by ``draw_time`` (``[B, T]``, uniform). So the decoded
        months stay runs of consecutive months (missing months aside) of about ``k``,
        with visible months between them.

        The timesteps are consecutive months of the sample's window (the lean loader's
        ``T``-month window of its timeline), so blocks are clipped at the window's ends,
        not wrapped: its first and last months are up to 11 months apart. A window's
        first or last block can be shorter than ``k``.
        """
        timesteps = draw_time.shape[-1]
        t = torch.arange(timesteps, device=draw_time.device)
        # floor(u * 2k) can round to 2k in float32 for u just below 1.
        off = (draw_phase * (2 * k)).long().clamp(max=2 * k - 1)
        phase = (t[None, :] + off[:, None]) % (2 * k)
        decode_block = phase >= k
        position = torch.where(decode_block, phase - k, phase)
        within = (k - 1 - position + draw_time) / k  # [0, 1): by position, then draw
        return (decode_block.to(draw_time.dtype) + within) / 2

    @overload
    def token_masks(
        self,
        valid: dict[str, Tensor],
        grid: int,
        timesteps: int,
        all_sensors: bool = False,
        return_kinds: Literal[False] = False,
    ) -> dict[str, Tensor]: ...

    @overload
    def token_masks(
        self,
        valid: dict[str, Tensor],
        grid: int,
        timesteps: int,
        all_sensors: bool = False,
        *,
        return_kinds: Literal[True],
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]: ...

    def token_masks(
        self,
        valid: dict[str, Tensor],
        grid: int,
        timesteps: int,
        all_sensors: bool = False,
        return_kinds: bool = False,
    ) -> dict[str, Tensor] | tuple[dict[str, Tensor], dict[str, Tensor]]:
        """``random_time_with_decode`` token masks ``[B, grid, grid, T_m, band sets]``.

        Per sample, as :class:`~olmoearth_pretrain.train.masking.RandomTimeWithDecodeMaskingStrategy`:

        1. Decode-only modalities: every valid token DECODER.
        2. The encodable band sets with any valid token are shuffled; the first
           ``ceil(n * encode_ratio)`` encode, the rest decode.
        3. With probability ``random_ratio`` (always if at most one timestep has data in
           any multitemporal band set) the band sets are random-filled: ``int(N *
           ratio)`` of a band set's ``N`` valid tokens get its role (encode or decode),
           the rest TARGET_ENCODER_ONLY; a band set with ``N == 1`` encodes its token.
           Otherwise the timesteps with data are shuffled, the first ``ceil(n_t *
           encode_ratio)`` encode and the rest decode, and each multitemporal band set
           gives its role to its valid tokens at its role's timesteps (random fill if it
           has no data there; single-timestep band sets are always random-filled).
        4. Missing tokens are MISSING.

        With ``encoder_subset_prob > 0`` (S2-only encoder dropout): a sample is an
        encoder-subset sample with that probability if it has data in an
        ``encoder_subset`` band set (otherwise its encoder would see nothing). In such a
        sample the kept band sets take the encode roles first (step 2's shuffle puts
        them ahead of the others; the number of encode and decode roles is unchanged),
        then every ONLINE_ENCODER token of the other encodable modalities becomes
        TARGET_ENCODER_ONLY: the encoder sees only the kept modalities, whose tokens
        follow steps 3-4 as usual. The decode roles, the decoder targets and the
        decode-only modalities are as without the option: the other modalities'
        decode-role band sets are still decoded (predicted from the kept modalities
        alone). Every such mask is one the rules above can produce with some encode
        tokens turned TARGET_ENCODER_ONLY, so :func:`~olmoearth_pretrain.train.lean.buckets.token_bounds`
        still bounds it.

        With ``time_block = k > 0`` (season-block time masking): step 3's timestep
        shuffle uses :meth:`_time_block_keys` instead of uniform keys, so the decoded
        timesteps are alternating blocks of ``k`` consecutive months; the numbers of
        encoded and decoded timesteps (and so every token count and bound) are
        unchanged. Random-fill samples are unaffected.

        With ``all_sensors`` (full-sensor encode masking, an ``all_sensors`` bucket's
        steps; default False: the rules above): a sample with data at two or more
        timesteps skips step 2's band-set draw and step 3's random/time draw. Every
        present encodable band set takes the encode role and the sample is masked by
        whole timesteps (step 3's timestep split, ``time_block`` included): each
        multitemporal band set's valid tokens are ONLINE_ENCODER at the encoded
        timesteps and DECODER at the decoded ones, so all band sets share the same
        visible months and no month is visible in one sensor and decoded in another.
        Single-timestep encodable band sets (none in v1.3) are random-filled in the
        encode role. A sample with data at one timestep cannot be time-masked and
        follows the rules above. The encoder subset dropout skips these samples (they
        exist to show the encoder every sensor). Same draws, in the same order;
        :func:`~olmoearth_pretrain.train.lean.buckets.token_bounds` of an
        ``all_sensors`` bucket bounds the masks.

        With ``decode_unused = f > 0`` ("encode once, decode more"), after the rules
        above (and before the encoder subset dropout), a band set's eligible tokens are
        its valid TARGET_ENCODER_ONLY tokens (neither encoded nor decoded), and
        ``floor(f * n)`` of its ``n`` eligible tokens, drawn uniformly (all of them for
        ``f = 1``, without a draw), become DECODER. Eligible, by ``decode_unused_kind``:
        ``"temporal"``, the encode-role band sets' (in time mode: the encoded sensors
        at the hidden timesteps, same-sensor interpolation); ``"cross"``, the
        decode-role band sets' (in time mode: the decoded sensor at the encoded
        timesteps, cross-sensor translation); ``"both"``, either. In random-filled band
        sets these are the tokens the fill left unused. No encoded token is ever
        decoded, and the encoder input is unchanged; the decoder predicts more targets
        from the same encoder pass. Full-sensor samples (``all_sensors``) leave no
        valid multitemporal token unused, so they gain nothing; the encoder subset
        dropout's dropped encoder tokens stay TARGET_ENCODER_ONLY. With the encoder
        subset dropout, a band set it hides from the encoder (an encode-role band set
        of a dropped modality: no encoder token) is no encoded sensor: it is not
        eligible for ``"temporal"`` (so that kind stays same-sensor interpolation),
        and with ``"both"`` its added tokens (its hidden timesteps) are cross-sensor
        targets, kind :data:`KIND_CROSS`; ``"cross"`` takes the decode-role band sets
        only, as without the dropout (the bounds cover no more).
        :func:`~olmoearth_pretrain.train.lean.buckets.token_bounds` with the same
        ``decode_unused`` bounds the masks. ``return_kinds=True`` also returns, per
        encodable modality, the kind of each token in the masks' shape (uint8:
        :data:`KIND_TEMPORAL` / :data:`KIND_CROSS` for the added DECODER tokens of an
        encode-role band set the encoder sees / of any other band set,
        :data:`KIND_ORIG` otherwise).

        With ``map_decode_frac = g < 1``, each decode-only modality decodes
        ``ceil(g * n)`` of a sample's ``n`` valid tokens, drawn uniformly, instead of
        all of them (the others are TARGET_ENCODER_ONLY: not encoded, not decoded).

        The options' draws come after every other draw (:meth:`_draw_mask_randoms`), so
        the masks before them are the masks without them.
        """
        enc_layouts = [m for m in self.layouts if not m.decode_only]
        units: list[tuple[ModalityLayout, int]] = [
            (m, k) for m in enc_layouts for k in range(m.num_bandsets)
        ]
        any_valid = next(iter(valid.values()))
        batch, device = any_valid.shape[0], any_valid.device
        cells = grid * grid
        num_units = len(units)

        # Every random draw up front, in the order the rules below use them.
        subset_on = self.encoder_subset_prob > 0
        block_on = self.time_block > 0
        unused_on = self.decode_unused > 0
        unused_draw = unused_on and self.decode_unused < 1
        map_on = self.map_decode_frac < 1
        map_tokens = {
            m.name: cells * valid[m.name].shape[1] * m.num_bandsets
            for m in self.layouts
            if m.decode_only
        }
        draws = self._draw_mask_randoms(
            batch,
            timesteps,
            num_units,
            timesteps * cells,
            device,
            encoder_subset=subset_on,
            time_block=block_on,
            decode_unused=unused_draw,
            map_tokens=sum(map_tokens.values()) if map_on else 0,
        )
        draw_sample, draw_time, draw_unit, draw_token = draws[:4]
        optional = list(draws[4:])
        draw_subset = optional.pop(0) if subset_on else None
        draw_phase = optional.pop(0) if block_on else None
        draw_unused = optional.pop(0) if unused_draw else None
        draw_map = optional.pop(0) if map_on else None
        time_keys = draw_time
        if draw_phase is not None:
            time_keys = self._time_block_keys(draw_time, draw_phase, self.time_block)
        # [B, U, T] token validity per timestep (single-timestep units use t = 0).
        unit_valid = torch.zeros(
            (batch, num_units, timesteps), dtype=torch.bool, device=device
        )
        unit_mt = self._unit_mt
        for u, (m, _) in enumerate(units):
            v = valid[m.name]
            unit_valid[:, u, : v.shape[1]] = v
        n_valid = cells * unit_valid.sum(-1)  # [B, U] valid tokens
        unit_present = n_valid > 0

        # Timesteps with data in any present multitemporal band set.
        time_present = (unit_valid & (unit_present & unit_mt)[..., None]).any(
            1
        )  # [B, T]
        n_t = time_present.sum(-1)
        use_random = (n_t <= 1) | (draw_sample < self.random_ratio)
        if all_sensors:
            # [B] full-sensor samples: every sample that can be time-masked.
            full = n_t >= 2
            use_random = ~full
        time_rank = self._ranks(torch.where(time_present, time_keys, 2.0))
        num_encode_t = torch.ceil(n_t.double() * self.encode_ratio).long()
        encode_t = time_present & (time_rank < num_encode_t[:, None])
        decode_t = time_present & ~encode_t

        # Band-set roles.
        unit_keys = draw_unit
        # [B, U] the band sets the encoder subset dropout hides from the encoder.
        hidden_units: Tensor | None = None
        if draw_subset is not None:
            unit_kept = self._unit_kept
            # [B] encoder-subset samples: drawn, with data in a kept band set.
            subset = (draw_subset < self.encoder_subset_prob) & (
                unit_present & unit_kept
            ).any(-1)
            if all_sensors:
                subset = subset & ~full
            # Their kept band sets shuffle ahead of the others (keys in [-1, 0)).
            unit_keys = torch.where(
                subset[:, None] & unit_kept, draw_unit - 1.0, draw_unit
            )
            hidden_units = subset[:, None] & ~unit_kept
        unit_rank = self._ranks(torch.where(unit_present, unit_keys, 2.0))
        n_present = unit_present.sum(-1)
        num_encode_units = torch.ceil(n_present.double() * self.encode_ratio).long()
        encode_role = unit_present & (unit_rank < num_encode_units[:, None])
        if all_sensors:
            encode_role = torch.where(full[:, None], unit_present, encode_role)
        decode_role = unit_present & ~encode_role

        # Time masking where it applies: a multitemporal unit with data at its role's
        # timesteps (full-sensor samples: at any timestep with data).
        role_t = torch.where(
            encode_role[..., None], encode_t[:, None], decode_t[:, None]
        )
        if all_sensors:
            role_t = torch.where(full[:, None, None], time_present[:, None], role_t)
        time_mode = (
            ~use_random[:, None] & unit_mt[None] & (unit_valid & role_t).any(-1)
        )  # [B, U]

        # Random fill: counts per unit, then a random order over each unit's tokens.
        single = n_valid == 1
        n_f = n_valid.float()
        enc_count = torch.floor(n_f * self.encode_ratio).long()
        dec_count = torch.floor(n_f * self.decode_ratio).long()
        n_encode = torch.where(
            single, 1, torch.where(encode_role, enc_count, 0)
        )  # [B, U]
        n_decode = torch.where(decode_role & ~single, dec_count, 0)
        # Tokens of a unit in (t, cell) order: [B, U, T * cells].
        token_valid = (
            unit_valid[..., None]
            .expand(-1, -1, -1, cells)
            .reshape(batch, num_units, timesteps * cells)
        )
        token_rank = self._ranks(torch.where(token_valid, draw_token, 2.0))
        random_value = torch.where(
            token_rank < n_encode[..., None],
            ENC,
            torch.where(token_rank < (n_encode + n_decode)[..., None], DEC, TGT),
        )
        role_value = torch.where(encode_role, ENC, DEC)[..., None]  # [B, U, 1]
        time_value = torch.where(role_t, role_value, TGT)  # [B, U, T]
        if all_sensors:
            # Every band set: encoded at the encoded timesteps, decoded at the others.
            both = torch.where(encode_t, ENC, torch.where(decode_t, DEC, TGT))
            time_value = torch.where(
                full[:, None, None], both[:, None].to(time_value.dtype), time_value
            )
        time_value = (
            time_value[..., None]
            .expand(-1, -1, -1, cells)
            .reshape(batch, num_units, timesteps * cells)
        )
        value = torch.where(time_mode[..., None], time_value, random_value)
        added: Tensor | None = None
        # The encode-role band sets the encoder sees (the subset dropout hides the
        # others' tokens): the decode-unused kinds follow these roles.
        seen_encode = (
            encode_role if hidden_units is None else encode_role & ~hidden_units
        )
        if unused_on:
            # Decode unused tokens: the eligible band sets' valid target-only tokens.
            if self.decode_unused_kind == "temporal":
                eligible = seen_encode
            elif self.decode_unused_kind == "cross":
                eligible = decode_role
            else:
                eligible = unit_present
            unused = token_valid & (value == TGT) & eligible[..., None]
            if draw_unused is None:
                added = unused
            else:
                n_add = torch.floor(unused.sum(-1).float() * self.decode_unused).long()
                add_rank = self._ranks(torch.where(unused, draw_unused, 2.0))
                added = unused & (add_rank < n_add[..., None])
            value = torch.where(added, DEC, value)
        if hidden_units is not None:
            # The other modalities' encoder tokens: seen by the target encoder only.
            dropped = hidden_units[..., None] & (value == ENC)
            value = torch.where(dropped, TGT, value)
        value = torch.where(token_valid, value, MIS).to(torch.uint8)

        def per_modality(x: Tensor) -> dict[str, Tensor]:
            """``[B, U, T * cells]`` -> per modality ``[B, grid, grid, T_m, band sets]``."""
            x = x.view(batch, num_units, timesteps, grid, grid)
            out: dict[str, Tensor] = {}
            u = 0
            for m in enc_layouts:
                t_m = timesteps if m.multitemporal else 1
                parts = [x[:, u + k, :t_m] for k in range(m.num_bandsets)]
                u += m.num_bandsets
                out[m.name] = torch.stack(parts, dim=-1).permute(0, 2, 3, 1, 4)
            return out

        masks = per_modality(value)
        map_start = 0
        for m in self.layouts:
            if not m.decode_only:
                continue
            v = valid[m.name]  # [B, T_m]
            if draw_map is None:
                token = torch.where(v, DEC, MIS).to(torch.uint8)
                masks[m.name] = token[:, None, None, :, None].expand(
                    batch, grid, grid, v.shape[1], m.num_bandsets
                )
                continue
            # map_decode_frac: ceil(g * n) of the n valid tokens, drawn uniformly.
            shape = (batch, grid, grid, v.shape[1], m.num_bandsets)
            n = map_tokens[m.name]
            map_valid = v[:, None, None, :, None].expand(shape).reshape(batch, n)
            draw = draw_map[:, map_start : map_start + n]
            map_start += n
            n_keep = torch.ceil(map_valid.sum(-1).float() * self.map_decode_frac)
            keep_rank = self._ranks(torch.where(map_valid, draw, 2.0))
            token = torch.where(keep_rank < n_keep.long()[:, None], DEC, TGT)
            masks[m.name] = (
                torch.where(map_valid, token, MIS).to(torch.uint8).view(shape)
            )
        if not return_kinds:
            return masks
        if added is None:
            kinds = torch.zeros_like(value)
        else:
            kinds = torch.where(
                added,
                torch.where(seen_encode[..., None], KIND_TEMPORAL, KIND_CROSS),
                KIND_ORIG,
            ).to(torch.uint8)
        return masks, per_modality(kinds)

    def forward(
        self,
        raw: dict[str, Tensor],
        col0: Tensor,
        slots: Tensor,
        valid_mt: Tensor,
        present: Tensor,
        timestamps: Tensor,
        patch_size: int,
        grid: int,
        num_views: int = 1,
        all_sensors: bool = False,
        return_kinds: bool = False,
    ) -> MaskedOlmoEarthSample | tuple[MaskedOlmoEarthSample, dict[str, Tensor]]:
        """Assemble and mask one batch; see :meth:`assemble` and :meth:`token_masks`.

        ``num_views > 1``: each sample is assembled once and masked ``num_views`` times
        independently (as the v1.2 two-view collator masks one transformed batch twice);
        the views are stacked along the batch, view-major: sample ``i`` of view ``v`` is
        row ``v * B + i`` of the ``num_views * B`` returned rows. ``all_sensors``: the
        full-sensor encode masking (:meth:`token_masks`). ``return_kinds``: also return
        the token kinds of the encodable modalities (:meth:`token_masks`; stacked as the
        views).
        """
        pixels = grid * patch_size
        data, valid = self.assemble(raw, col0, slots, valid_mt, present, pixels)
        timesteps = timestamps.shape[1]
        kinds: dict[str, Tensor] = {}
        if return_kinds:
            masked = [
                self.token_masks(valid, grid, timesteps, all_sensors, return_kinds=True)
                for _ in range(num_views)
            ]
            views = [view[0] for view in masked]
            kinds = {
                name: torch.cat([view[1][name] for view in masked])
                for name in masked[0][1]
            }
            token_masks = {
                name: torch.cat([view[name] for view in views]) for name in views[0]
            }
            if num_views > 1:
                data = {name: torch.cat([x] * num_views) for name, x in data.items()}
                timestamps = torch.cat([timestamps] * num_views)
        elif num_views > 1:
            views = [
                self.token_masks(valid, grid, timesteps, all_sensors)
                for _ in range(num_views)
            ]
            token_masks = {
                name: torch.cat([view[name] for view in views]) for name in views[0]
            }
            data = {name: torch.cat([x] * num_views) for name, x in data.items()}
            timestamps = torch.cat([timestamps] * num_views)
        else:
            token_masks = self.token_masks(valid, grid, timesteps, all_sensors)
        fields: dict[str, Tensor] = {"timestamps": timestamps}
        for m in self.layouts:
            token = token_masks[m.name]
            b, g, _, t_m, nb = token.shape
            pixel_mask = (
                token[:, :, None, :, None]
                .expand(b, g, patch_size, g, patch_size, t_m, nb)
                .reshape(b, pixels, pixels, t_m, nb)
            )
            fields[m.name] = data[m.name]
            fields[MaskedOlmoEarthSample.get_masked_modality_name(m.name)] = pixel_mask
        sample = MaskedOlmoEarthSample(**fields)
        if return_kinds:
            return sample, kinds
        return sample


def expected_encode_count(n: int, ratio: float) -> int:
    """``ceil(n * ratio)`` as the masking strategy computes it (Python floats)."""
    return math.ceil(n * ratio)
