"""Self-supervised nonlinear-phenology targets for the lean train module (opt-in; off by default).

Hypothesis H1 of ``research/crop_gap_diagnosis.md`` (fast-recipe folder): our embeddings
encode the same linear pixel physics as the reference's, but miss the nonlinear
temporal-shape directions (index ratios, timing) that separate the winter-cereal
sub-types and fruit/vegetables from sunflower. The latent-MIM target is a (whitened)
linear projection of the pixel values, which never rewards a ratio or an argmax. Engineered
phenology descriptors appended to our student gave +1.2 mIoU on the PASTIS ps4 probe.

This module computes those descriptors, as model-free functions of each sample's own
input, for every pixel of the crop from its FULL stored 12-slot timeline (not only the
bucket's window, and not only the encoder-visible tokens): the train module's
zero-initialized head on the location tokens (``LatentMIM.pheno_head``) predicts them,
so the encoder has to infer a pixel's phenology from a partial view.

Features (:data:`PHENO_FEATURES`, 100 values; the definitions of
``crop_gap_data/cg_lib.physical_features``, the probe's 96, with each month index
encoded as its sine and cosine):

* monthly curves, one value per calendar month (January first, as the year-aligned
  evals' timesteps): NDVI ``(B08-B04)/(B08+B04)``, red-edge NDRE ``(B8A-B05)/(B8A+B05)``,
  NDMI ``(B08-B11)/(B08+B11)``, SWIR ratio ``(B11-B12)/(B11+B12)`` (each ``(a-b) /
  max(a+b, 1e-3)`` on the stored reflectances), Sentinel-1 VV, VH (dB, clipped to
  [-40, 15]) and VH-VV. A pixel's stored slots are averaged into the calendar month of
  their timestamp (the stored timeline is 12 ~30-day steps from any start month, so a
  month can hold two slots or none);
* phenology of the gap-filled calendar NDVI curve (linear interpolation over the
  months without a valid observation, the ends held, as ``np.interp``): mean,
  amplitude, peak month, green-up month (first month at or above half the amplitude),
  harvest month (the month after the largest month-to-month drop), that drop, season
  length (months at or above half the amplitude), Mar-Apr minus Jul-Aug, temporal std;
  and of the gap-filled VH curve: mean, amplitude, peak month. (Near-ties of a timing
  argmax, e.g. the equal drops along a linearly filled gap, go to the first month, and a
  month within 1e-5 of the half-amplitude level counts as at it.)

Validity (the loss is a masked MSE): an optical observation is valid where the slot
holds data (the loader's ``timeline_valid``) and, by default, the pixel is not flagged
cloud or snow (the rule of ``FR_LEAN_DROP_CLOUDY_TARGETS``,
:func:`~olmoearth_pretrain.train.lean.gpu_batch.cloud_snow_flags`, over the pixel's 12
slots); Sentinel-1 where the slot holds finite data. A monthly value is valid where its
month has a valid observation; the NDVI (VH) phenology where at least ``min_months``
calendar months do.

Targets are standardized per feature with training statistics
(``scripts/fast_recipe/pheno_stats.py``; clipped to +-``clip`` standard deviations), then
averaged over each location query's ``q x q`` pixels (over the pixels where the feature
is valid; the cell is valid if any is), so a target sits on the location-token grid.
Everything runs on the GPU at static shapes, with no host synchronization and no random
draw.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.train.lean.gpu_batch import cloud_snow_flags

MONTHS = 12
MONTH_NAMES = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
# Sentinel-2 bands the features read, in this order (stored reflectances, scale 1e-4).
S2_BANDS = ("B02", "B03", "B04", "B05", "B08", "B8A", "B11", "B12")
S2_REFLECTANCE_SCALE = 1e-4
# Normalized-difference indices: name -> (a, b) for (a - b) / (a + b).
INDEX_BANDS: dict[str, tuple[str, str]] = {
    "ndvi_m": ("B08", "B04"),
    "ndre_m": ("B8A", "B05"),
    "ndmi_m": ("B08", "B11"),
    "swir_m": ("B11", "B12"),
}
S1_NAMES = ("vv_m", "vh_m", "vhvv_m")
S1_DB_RANGE = (-40.0, 15.0)
SCALAR_NAMES = (
    "ndvi_mean",
    "ndvi_amp",
    "peak_month_sin",
    "peak_month_cos",
    "greenup_month_sin",
    "greenup_month_cos",
    "harvest_month_sin",
    "harvest_month_cos",
    "harvest_drop",
    "season_len",
    "winter_minus_summer",
    "ndvi_tstd",
    "vh_mean",
    "vh_amp",
    "vh_peak_month_sin",
    "vh_peak_month_cos",
)
# The NDVI-curve scalars (valid with enough optical months), then the VH ones.
NUM_NDVI_SCALARS = 12
PHENO_FEATURES: tuple[str, ...] = (
    *(f"{name}:{month}" for name in (*INDEX_BANDS, *S1_NAMES) for month in MONTH_NAMES),
    *SCALAR_NAMES,
)
PHENO_DIM = len(PHENO_FEATURES)
# Feature groups for the logged per-group losses: [start, end) of PHENO_FEATURES.
PHENO_GROUPS: dict[str, tuple[int, int]] = {
    "s2_monthly": (0, len(INDEX_BANDS) * MONTHS),
    "s1_monthly": (len(INDEX_BANDS) * MONTHS, (len(INDEX_BANDS) + 3) * MONTHS),
    "phenology": ((len(INDEX_BANDS) + 3) * MONTHS, PHENO_DIM),
}
# pheno_cloud: which flagged optical observations are invalid.
PHENO_CLOUD_RULES = ("cloud_snow", "cloud", "off")
DEFAULT_MIN_MONTHS = 6
DEFAULT_CLIP = 5.0
# Near-ties of the timing argmaxes go to the first month (index ratios; dB).
ARGMAX_TOL = 1e-5
ARGMAX_TOL_DB = 1e-4


def normalized_difference(a: Tensor, b: Tensor) -> Tensor:
    """``(a - b) / max(a + b, 1e-3)`` (``cg_lib._nd``)."""
    return (a - b) / (a + b).clamp(min=1e-3)


def calendar_bins(x: Tensor, valid: Tensor, month: Tensor) -> tuple[Tensor, Tensor]:
    """Mean of each calendar month's valid observations.

    Args:
        x: ``[B, N, T, C]`` values per sample, pixel and stored slot.
        valid: ``[B, N, T]`` valid observations.
        month: ``[B, T]`` calendar month (0-11) of each slot.

    Returns:
        ``[B, N, 12, C]`` means (0 where none) and ``[B, N, 12]`` counts. The sums are
        taken in float64 (an exact one-hot contraction whatever the float32 matmul
        precision).
    """
    calendar = torch.arange(MONTHS, device=month.device)
    if os.environ.get("FR_P2_FP32_BINS") == "1":
        # P2 probe: fp32 one-hot mul-sum (exact while no month has > 2 valid slots).
        hot = month[..., None] == calendar  # [B, T, 12]
        xv32 = torch.where(valid[..., None], x, 0)
        sums32 = (xv32[..., None, :] * hot[:, None, :, :, None].to(x.dtype)).sum(2)
        count32 = (valid[..., None] & hot[:, None]).to(x.dtype).sum(2)
        return sums32 / count32.clamp(min=1)[..., None], count32
    onehot = (month[..., None] == calendar).to(torch.float64)  # [B, T, 12]
    w = valid.to(torch.float64)
    xv = torch.where(valid[..., None], x, 0).to(torch.float64)
    sums = torch.einsum("bntc,btm->bnmc", xv, onehot)
    count = torch.einsum("bnt,btm->bnm", w, onehot)
    mean = sums / count.clamp(min=1)[..., None]
    return mean.to(x.dtype), count.to(x.dtype)


def interp_gaps(x: Tensor, valid: Tensor) -> Tensor:
    """Linear interpolation over the invalid entries of the last dim, ends held.

    ``np.interp(t_invalid, t_valid, x_valid)`` per row (``cg_lib._interp_months``);
    rows without a valid entry come back as zeros (callers mask them).
    """
    length = x.shape[-1]
    t = torch.arange(length, device=x.device)
    prev = torch.where(valid, t, -1).cummax(-1).values
    nxt = torch.where(valid, t, length).flip(-1).cummin(-1).values.flip(-1)
    has_prev = prev >= 0
    has_next = nxt < length
    x0 = torch.where(valid, x, 0)
    before = x0.gather(-1, prev.clamp(min=0))
    after = x0.gather(-1, nxt.clamp(max=length - 1))
    frac = (t - prev).to(x.dtype) / (nxt - prev).clamp(min=1).to(x.dtype)
    inner = before + (after - before) * frac
    filled = torch.where(
        has_prev & has_next, inner, torch.where(has_prev, before, after)
    )
    return torch.where(valid, x0, filled)


def first_argmax(x: Tensor, tol: float) -> Tensor:
    """Index of the first entry of the last dim within ``tol`` of its maximum.

    ``argmax`` with near-ties broken toward the first index: a linear gap fill makes
    consecutive month-to-month changes equal, which float rounding would otherwise break
    either way.
    """
    near = x >= x.amax(-1, keepdim=True) - tol
    return near.to(torch.uint8).argmax(-1)


def _month_angle(index: Tensor) -> tuple[Tensor, Tensor]:
    angle = index.to(torch.float32) * (2 * math.pi / MONTHS)
    return torch.sin(angle), torch.cos(angle)


def pixel_phenology(
    s2: Tensor,
    s2_valid: Tensor,
    s1: Tensor,
    s1_valid: Tensor,
    s2_month: Tensor,
    s1_month: Tensor,
    min_months: int = DEFAULT_MIN_MONTHS,
) -> tuple[Tensor, Tensor]:
    """The :data:`PHENO_FEATURES` of each pixel's stored timeline, and their validity.

    Args:
        s2: ``[B, N, T, 8]`` Sentinel-2 :data:`S2_BANDS` (stored reflectances).
        s2_valid: ``[B, N, T]`` valid optical observations (data, not cloud).
        s1: ``[B, N, T, 2]`` Sentinel-1 VV, VH (dB).
        s1_valid: ``[B, N, T]`` slots with Sentinel-1 data (non-finite values are
            treated as missing).
        s2_month: ``[B, T]`` calendar month (0-11) of each Sentinel-2 slot.
        s1_month: ``[B, T]`` the same for Sentinel-1.
        min_months: Calendar months with a valid observation the phenology scalars of a
            curve need.

    Returns:
        ``[B, N, PHENO_DIM]`` float32 features (0 where invalid) and their bool validity.
    """
    s2 = s2.float()
    s1 = s1.float()
    band = {name: s2[..., i] for i, name in enumerate(S2_BANDS)}
    indices = torch.stack(
        [normalized_difference(band[a], band[b]) for a, b in INDEX_BANDS.values()], -1
    )  # [B, N, T, 4]
    s1_valid = s1_valid & torch.isfinite(s1).all(-1)
    s1 = torch.where(torch.isfinite(s1), s1, 0.0).clamp(*S1_DB_RANGE)
    vv, vh = s1[..., 0], s1[..., 1]
    radar = torch.stack([vv, vh, vh - vv], -1)  # [B, N, T, 3]
    idx_m, s2_count = calendar_bins(indices, s2_valid, s2_month)  # [B, N, 12, 4]
    rad_m, s1_count = calendar_bins(radar, s1_valid, s1_month)  # [B, N, 12, 3]
    s2_ok, s1_ok = s2_count > 0, s1_count > 0  # [B, N, 12]
    # [B, N, 12, 7] -> [B, N, 7 * 12]: each curve's January..December.
    monthly = torch.cat([idx_m, rad_m], -1).transpose(-1, -2).flatten(-2)
    monthly_valid = torch.cat(
        [
            s2_ok[..., None, :].expand(*s2_ok.shape[:-1], len(INDEX_BANDS), MONTHS),
            s1_ok[..., None, :].expand(*s1_ok.shape[:-1], len(S1_NAMES), MONTHS),
        ],
        -2,
    ).flatten(-2)

    # Phenology of the gap-filled calendar NDVI curve.
    nd = interp_gaps(idx_m[..., 0], s2_ok)  # [B, N, 12]
    hi, lo = nd.amax(-1), nd.amin(-1)
    amp = hi - lo
    # At or above half the amplitude (within the tolerance: a month filled linearly
    # between the extremes sits exactly on it).
    above = nd >= (lo + 0.5 * amp)[..., None] - ARGMAX_TOL
    drop = nd[..., :-1] - nd[..., 1:]
    peak_sin, peak_cos = _month_angle(first_argmax(nd, ARGMAX_TOL))
    green_sin, green_cos = _month_angle(above.to(torch.uint8).argmax(-1))
    harvest_sin, harvest_cos = _month_angle(first_argmax(drop, ARGMAX_TOL) + 1)
    ndvi_scalars = [
        nd.mean(-1),
        amp,
        peak_sin,
        peak_cos,
        green_sin,
        green_cos,
        harvest_sin,
        harvest_cos,
        drop.amax(-1),
        above.to(nd.dtype).sum(-1),
        nd[..., 2:4].mean(-1) - nd[..., 6:8].mean(-1),
        nd.std(-1, correction=0),
    ]
    vhc = interp_gaps(rad_m[..., 1], s1_ok)
    vh_sin, vh_cos = _month_angle(first_argmax(vhc, ARGMAX_TOL_DB))
    vh_scalars = [vhc.mean(-1), vhc.amax(-1) - vhc.amin(-1), vh_sin, vh_cos]
    scalars = torch.stack([*ndvi_scalars, *vh_scalars], -1)
    s2_enough = s2_ok.sum(-1) >= min_months
    s1_enough = s1_ok.sum(-1) >= min_months
    scalar_valid = torch.cat(
        [
            s2_enough[..., None].expand(*s2_enough.shape, len(ndvi_scalars)),
            s1_enough[..., None].expand(*s1_enough.shape, len(vh_scalars)),
        ],
        -1,
    )
    features = torch.cat([monthly, scalars], -1)
    valid = torch.cat([monthly_valid, scalar_valid], -1)
    return torch.where(valid, features, 0.0), valid


def load_pheno_stats(path: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature ``(mean, std)`` from ``pheno_stats.py``'s ``.npz`` (None: 0 and 1)."""
    if path is None:
        return np.zeros(PHENO_DIM, np.float32), np.ones(PHENO_DIM, np.float32)
    stats = np.load(Path(path))
    names = tuple(str(n) for n in stats["features"])
    if names != PHENO_FEATURES:
        raise ValueError(
            f"{path}: its features do not match PHENO_FEATURES (rebuild it with "
            "scripts/fast_recipe/pheno_stats.py)"
        )
    std = np.maximum(stats["std"].astype(np.float32), 1e-6)
    return stats["mean"].astype(np.float32), std


class PhenologyTargets(nn.Module):
    """Standardized :data:`PHENO_FEATURES` targets on the location-query grid.

    Holds the per-feature statistics as buffers (not saved). See the module docstring.

    Args:
        stats: Path of the training statistics (``pheno_stats.py``); None: unscaled.
        cloud: :data:`PHENO_CLOUD_RULES`: optical observations flagged cloud or snow
            (``cloud_snow``), cloud only (``cloud``) or none (``off``) are invalid.
        min_months: See :func:`pixel_phenology`.
        clip: Standardized targets are clipped to ``[-clip, clip]``.
    """

    def __init__(
        self,
        stats: str | None = None,
        cloud: str = "cloud_snow",
        min_months: int = DEFAULT_MIN_MONTHS,
        clip: float = DEFAULT_CLIP,
    ) -> None:
        """Load the statistics; check the settings."""
        super().__init__()
        if cloud not in PHENO_CLOUD_RULES:
            raise ValueError(f"pheno cloud rule must be one of {PHENO_CLOUD_RULES}")
        if not 1 <= min_months <= MONTHS:
            raise ValueError(f"min_months must be in [1, 12], got {min_months}")
        if clip <= 0:
            raise ValueError(f"clip must be > 0, got {clip}")
        self.cloud = cloud
        self.min_months = int(min_months)
        self.clip = float(clip)
        mean, std = load_pheno_stats(stats)
        self.register_buffer("mean", torch.from_numpy(mean), persistent=False)
        self.register_buffer("inv_std", torch.from_numpy(1.0 / std), persistent=False)
        # A buffer, not a per-call tensor: no host-to-device copy inside a CUDA graph.
        order = Modality.SENTINEL2_L2A.band_order
        self.register_buffer(
            "s2_bands",
            torch.tensor([order.index(b) for b in S2_BANDS], dtype=torch.long),
            persistent=False,
        )

    def pixel_features(
        self,
        s2: Tensor,
        s1: Tensor,
        s2_slot_valid: Tensor,
        s1_slot_valid: Tensor,
        s2_month: Tensor,
        s1_month: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Unscaled features of every pixel: ``[B, N, PHENO_DIM]`` and validity.

        Args:
            s2: ``[B, N, T, 8]`` stored Sentinel-2 :data:`S2_BANDS` of each pixel.
            s1: ``[B, N, T, 2]`` stored Sentinel-1 (dB).
            s2_slot_valid: ``[B, T]`` the slots with Sentinel-2 data.
            s1_slot_valid: ``[B, T]`` the same for Sentinel-1.
            s2_month: ``[B, T]`` calendar month of each Sentinel-2 slot.
            s1_month: ``[B, T]`` the same for Sentinel-1.
        """
        n = s2.shape[1]
        s2_valid = s2_slot_valid[:, None, :].expand(-1, n, -1)
        if self.cloud != "off":
            refl = s2.float() * S2_REFLECTANCE_SCALE
            index = {name: i for i, name in enumerate(S2_BANDS)}
            flags = cloud_snow_flags(
                refl[..., index["B02"]],
                refl[..., index["B03"]],
                refl[..., index["B08"]],
                refl[..., index["B11"]],
                s2_valid,
                snow=self.cloud == "cloud_snow",
            )
            s2_valid = s2_valid & ~flags
        s1_valid = s1_slot_valid[:, None, :].expand(-1, n, -1)
        return pixel_phenology(
            s2, s2_valid, s1, s1_valid, s2_month, s1_month, self.min_months
        )

    def forward(
        self,
        s2: Tensor,
        s1: Tensor,
        s2_slot_valid: Tensor,
        s1_slot_valid: Tensor,
        s2_month: Tensor,
        s1_month: Tensor,
        query_patch_size: int,
    ) -> tuple[Tensor, Tensor]:
        """Standardized cell targets ``[B, n_h * n_w, PHENO_DIM]`` and their validity.

        ``s2`` and ``s1`` are ``[B, P, P, T, C]`` crops (see :meth:`pixel_features`
        for the rest); the cells are the ``(P / q)^2`` location queries of ``q =
        query_patch_size`` pixels a side, row-major (the location tokens' order).
        """
        b, height, width = s2.shape[:3]
        q = query_patch_size
        if height % q or width % q:
            raise ValueError(f"query patch size {q} does not divide {height}x{width}")
        features, valid = self.pixel_features(
            s2.flatten(1, 2),
            s1.flatten(1, 2),
            s2_slot_valid,
            s1_slot_valid,
            s2_month,
            s1_month,
        )
        z = ((features - self.mean) * self.inv_std).clamp(-self.clip, self.clip)
        z = torch.where(valid, z, 0.0)
        h, w = height // q, width // q
        z = z.view(b, h, q, w, q, PHENO_DIM)
        count = valid.to(z.dtype).view(b, h, q, w, q, PHENO_DIM).sum((2, 4))
        cells = z.sum((2, 4)) / count.clamp(min=1)
        return cells.reshape(b, h * w, PHENO_DIM), (count > 0).reshape(
            b, h * w, PHENO_DIM
        )


def masked_mse(pred: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Mean of ``(pred - target)^2`` over the valid entries (0 if none)."""
    err = torch.where(valid, (pred - target) ** 2, 0.0)
    return err.sum() / valid.sum().clamp(min=1).to(err.dtype)
