"""Seasonal (partial-year) embeddings distilled from OlmoEarth-v1.3-Base (card t-t643dy).

A student sees a year *prefix* (periods ``0..X`` of a 12 x 30-day "year") and emits one
128-d embedding ``s_X`` per location. One small head per contiguous period range
``R = [a, b]`` (78 ranges for 12 periods) maps ``s_X`` to what the frozen v1.3 teacher
produces when run on ONLY the periods in ``R`` (its 128-d student-register output):
``W_R(s_X) ~ z_T(R)`` for every ``R`` with ``b <= X``. ``W_[0, X](s_X)`` is the "official"
in-season embedding, and the same ``W_R`` works on any prefix that covers ``R``.

Compatible runs also train the heads on the teacher's full-year embedding
(``z_T([0, 11])``, i.e. the released annual store) and tie ``s_11`` to it, so past years
use the existing store unchanged.

Periods are counted from each sample's first timestep (the pretraining H5 windows start
on random dates, so training is phase-agnostic); at inference the year starts on the
annual store's grid (Jan 6). Ranges are applied by marking the timesteps outside them
MISSING: the encoder drops non-ONLINE_ENCODER tokens before attention, so this equals
slicing the input (``tests/unit/nn/test_seasonal.py`` checks it on the teacher).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.encodings import timestamps_to_days

NUM_PERIODS = 12
PERIOD_DAYS = 30
SEASONAL_MODALITIES = (
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
)


def enumerate_ranges(num_periods: int = NUM_PERIODS) -> list[tuple[int, int]]:
    """All contiguous inclusive period ranges ``(a, b)``, 0-indexed, ordered by ``b`` then ``a``.

    The index of a range in this list is its head id; prefix-only runs use the same ids
    (they just never sample ``a > 0``), so heads mean the same thing in every run.
    """
    return [(a, b) for b in range(num_periods) for a in range(b + 1)]


RANGES = enumerate_ranges()
RANGE_ID = {r: i for i, r in enumerate(RANGES)}


def period_index(timestamps: Tensor, period_days: int = PERIOD_DAYS) -> Tensor:
    """``[B, T]`` period of each timestep, counted from the sample's first timestep.

    Timestamps are 30-day period starts in the pretraining H5s and in the annual store's
    inputs; padded rows (copies of the last real timestep) get the last real period.
    """
    days = timestamps_to_days(timestamps)
    rel = (days - days[:, :1]) / period_days
    return rel.round().long().clamp(min=0, max=NUM_PERIODS - 1)


def _time_mask_names(batch: MaskedOlmoEarthSample, modalities: tuple[str, ...]):
    for name in modalities:
        mask = getattr(batch, f"{name}_mask", None)
        if mask is None or getattr(batch, name, None) is None:
            continue
        if not Modality.get(name).is_spacetime_varying:
            continue
        yield name, mask


def valid_timesteps(
    batch: MaskedOlmoEarthSample, modalities: tuple[str, ...] = SEASONAL_MODALITIES
) -> Tensor:
    """``[B, T]`` True where any of ``modalities`` has a non-missing token at that timestep."""
    b, t = batch.timestamps.shape[:2]
    valid = torch.zeros(b, t, dtype=torch.bool, device=batch.timestamps.device)
    for _, mask in _time_mask_names(batch, modalities):
        present = (mask != MaskValue.MISSING.value).any(-1)  # [B, H, W, T]
        valid |= present.flatten(1, 2).any(1)[:, : valid.shape[1]]
    return valid


def restrict_to_timesteps(
    batch: MaskedOlmoEarthSample,
    keep: Tensor,
    modalities: tuple[str, ...] = SEASONAL_MODALITIES,
) -> MaskedOlmoEarthSample:
    """Copy of ``batch`` where timesteps with ``keep[b, t] == False`` are MISSING.

    Only the masks of the time-varying ``modalities`` change; tokens outside ``keep`` are
    then dropped by the encoder before attention, which is equivalent to slicing them out.
    """
    updates: dict[str, Tensor] = {}
    for name, mask in _time_mask_names(batch, modalities):
        k = keep[:, None, None, :, None].to(mask.device)
        updates[f"{name}_mask"] = torch.where(
            k, mask, torch.full_like(mask, MaskValue.MISSING.value)
        )
    return batch._replace(**updates)


def range_keep_mask(periods: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """``[B, T]`` True where ``a[i] <= periods[i, t] <= b[i]``."""
    return (periods >= a[:, None]) & (periods <= b[:, None])


@dataclass
class RangeDraw:
    """Per-sample prefix end ``x`` and ``k`` target ranges (all 0-indexed, inclusive)."""

    x: Tensor  # [B] last period of the student's prefix
    range_ids: Tensor  # [B, k] head ids into RANGES; column 0 is always (0, x)
    range_valid: Tensor  # [B, k] False where the sample had no draw for that slot
    full_year_valid: Tensor  # [B] the sample has data after its prefix (for compat)


def draw_ranges(
    periods: Tensor,
    valid: Tensor,
    k: int,
    prefix_only: bool,
    rng: np.random.Generator,
    x_override: Tensor | None = None,
) -> RangeDraw:
    """Draw each sample's prefix end and ``k`` ranges inside the prefix.

    ``x`` is uniform over the periods from the first to the last valid one. Column 0 is
    always ``[0, x]`` (the official in-season target). The other columns are uniform over
    the ranges with ``b <= x`` (``a = 0`` only if ``prefix_only``) that contain at least
    one valid period, without replacement while enough exist.
    """
    periods_np = periods.cpu().numpy()
    valid_np = valid.cpu().numpy()
    bsz = periods_np.shape[0]
    xs = np.zeros(bsz, dtype=np.int64)
    ids = np.zeros((bsz, k), dtype=np.int64)
    ok = np.zeros((bsz, k), dtype=bool)
    later = np.zeros(bsz, dtype=bool)
    for i in range(bsz):
        vp = np.unique(periods_np[i][valid_np[i]])
        if len(vp) == 0:
            continue
        if x_override is not None:
            x = int(x_override[i])
        else:
            x = int(rng.integers(vp.min(), vp.max() + 1))
        xs[i] = x
        later[i] = bool((vp > x).any())
        ids[i, 0] = RANGE_ID[(0, x)]
        ok[i, 0] = True
        has = np.zeros(NUM_PERIODS + 1, dtype=np.int64)
        has[vp + 1] = 1
        cum = np.cumsum(has)  # cum[p + 1] = number of valid periods <= p
        cands = [
            RANGE_ID[(a, bb)]
            for bb in range(x + 1)
            for a in ([0] if prefix_only else range(bb + 1))
            if (a, bb) != (0, x) and cum[bb + 1] - cum[a] > 0
        ]
        if not cands or k == 1:
            continue
        n = k - 1
        pick = rng.choice(cands, size=n, replace=len(cands) < n)
        ids[i, 1:] = pick
        ok[i, 1:] = True
    dev = periods.device
    return RangeDraw(
        x=torch.as_tensor(xs, device=dev),
        range_ids=torch.as_tensor(ids, device=dev),
        range_valid=torch.as_tensor(ok, device=dev),
        full_year_valid=torch.as_tensor(later, device=dev),
    )


def range_bounds(range_ids: Tensor) -> tuple[Tensor, Tensor]:
    """``(a, b)`` tensors for head ids."""
    table = torch.as_tensor(RANGES, device=range_ids.device)
    ab = table[range_ids]
    return ab[..., 0], ab[..., 1]


def quantize_int8_st(x: Tensor) -> Tensor:
    """Round-trip through the annual store's int8 coding, straight-through gradient.

    The store writes ``round(sign(x) * |x| ** 0.5 * 127.5)`` clipped to [-127, 127]
    (``rslp.large_scale_embeddings.model.QuantizedEmbeddingHead``; -128 is nodata), so a
    user's heads see ``sign(q) * (|q| / 127.5) ** 2``.
    """
    q = torch.clamp(torch.round(torch.sign(x) * x.abs().sqrt() * 127.5), -127, 127)
    deq = torch.sign(q) * (q.abs() / 127.5) ** 2
    return x + (deq - x).detach()


class RangeHeads(nn.Module):
    """One map ``R^d -> R^d`` per period range, applied to a whole sample's grid.

    ``linear``: per-range affine maps initialised to the identity (so at init every
    range reads ``s_X`` itself, which is the teacher's own prefix embedding when the
    student starts from v1.3). ``mlp``: one shared residual MLP conditioned on a range
    embedding, last layer zero-initialised (identity at init). Output stays ``d``-dim.
    """

    def __init__(
        self,
        dim: int = 128,
        num_ranges: int = len(RANGES),
        kind: str = "linear",
        hidden: int = 512,
        range_emb_dim: int = 64,
    ):
        """Build the heads."""
        super().__init__()
        self.kind = kind
        self.dim = dim
        if kind == "linear":
            self.weight = nn.Parameter(
                torch.eye(dim).unsqueeze(0).repeat(num_ranges, 1, 1)
            )
            self.bias = nn.Parameter(torch.zeros(num_ranges, dim))
        elif kind == "mlp":
            self.range_emb = nn.Embedding(num_ranges, range_emb_dim)
            self.net = nn.Sequential(
                nn.Linear(dim + range_emb_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, dim),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        else:
            raise ValueError(f"unknown head kind {kind!r}")

    def forward(self, x: Tensor, range_ids: Tensor) -> Tensor:
        """``x`` ``[B, N, d]``, ``range_ids`` ``[B]`` -> ``[B, N, d]``."""
        if self.kind == "linear":
            w = self.weight[range_ids]  # [B, d, d]; y = x @ W^T + b
            return torch.bmm(x, w.transpose(1, 2)) + self.bias[range_ids][:, None]
        emb = self.range_emb(range_ids)[:, None].expand(-1, x.shape[1], -1)
        return x + self.net(torch.cat([x, emb.to(x.dtype)], dim=-1))


def seasonal_loss(
    pred: Tensor, target: Tensor, valid: Tensor, mse_weight: float
) -> tuple[Tensor, dict[str, Tensor]]:
    """Per-location ``1 - cos`` (+ ``mse_weight`` x MSE), averaged over valid samples.

    ``pred``/``target`` ``[B, N, d]``; ``valid`` ``[B]``. Returns 0 (with a graph) if no
    sample is valid, so every rank still touches the heads.
    """
    pred = pred.float()
    target = target.float()
    cos = F.cosine_similarity(pred, target, dim=-1).mean(-1)  # [B]
    mse = (pred - target).pow(2).mean((-1, -2))  # [B]
    w = valid.float()
    denom = w.sum().clamp(min=1.0)
    cos_mean = (cos * w).sum() / denom
    mse_mean = (mse * w).sum() / denom
    loss = (1 - cos_mean) + mse_weight * mse_mean
    if not bool(valid.any()):
        loss = (pred * 0).sum()
    return loss, {"cos": cos_mean.detach(), "mse": mse_mean.detach()}


@dataclass
class SeasonalConfig(Config):
    """Seasonal distillation options (see the module docstring).

    Args:
        teacher_checkpoint: Directory with the frozen teacher's ``weights.pth`` (the
            legacy-named conversion of OlmoEarth-v1.3-Base, whose ``encoder.*`` keys
            match this codebase).
        init_student_from_teacher: Load the same weights into the student (the whole
            LatentMIM state dict) before training; False = from scratch.
        prefix_only: Only draw prefix ranges ``[0, Y]`` (R2/R4).
        num_ranges_per_sample: Ranges scored per sample (column 0 is ``[0, X]``).
        head: ``"linear"`` (78 affine maps) or ``"mlp"`` (one conditioned MLP).
        compat: Also fit the heads on the teacher's full-year embedding and tie the
            student's full-year output to it (past years keep the annual store).
        compat_tie_weight: Weight of the ``s_11 ~ z_T(full)`` tie in compat runs.
        causal: Temporal-causal student encoder; one pass serves every prefix (R6).
        num_causal_prefixes: Extra prefixes scored per sample in causal runs.
        mse_weight: Weight of the MSE term next to ``1 - cos``.
        quantize: Round-trip student embeddings (and the compat full-year input)
            through the store's int8 coding with a straight-through gradient.
        loss_weight: Weight of the whole seasonal loss.
        mim: Keep the v1.3 MIM/supervision losses on the masked batch (R7/R8); else
            pure distillation (the decoder is never run).
        patch_size: Patch size of the seasonal forward passes (production: 2).
        latent_stride: Register-grid stride for teacher and student (1 = per pixel,
            production's location query).
        crop_px: Spatial size of the seasonal passes (centre crop of the batch);
            16 px at ps2 is the production Searchlight box.
        embedding_dim: Width of ``s_X`` (the stored embedding).
    """

    teacher_checkpoint: str = (
        "/weka/dfive-default/gabrielt/v1_3_rc_ld1_pixtgt_pix512_step667200_conv"
    )
    init_student_from_teacher: bool = True
    prefix_only: bool = False
    num_ranges_per_sample: int = 3
    head: str = "linear"
    compat: bool = False
    compat_tie_weight: float = 1.0
    causal: bool = False
    num_causal_prefixes: int = 3
    mse_weight: float = 1.0
    quantize: bool = True
    loss_weight: float = 1.0
    mim: bool = False
    patch_size: int = 2
    latent_stride: int = 1
    crop_px: int = 16
    embedding_dim: int = 128

    def validate(self) -> None:
        """Check the options."""
        if self.head not in ("linear", "mlp"):
            raise ValueError(f"head must be 'linear' or 'mlp', got {self.head!r}")
        if self.num_ranges_per_sample < 1:
            raise ValueError("num_ranges_per_sample must be >= 1")
        if self.crop_px % self.patch_size != 0:
            raise ValueError("crop_px must be a multiple of patch_size")


def center_crop(
    batch: MaskedOlmoEarthSample, size: int, multiple: int = 1
) -> MaskedOlmoEarthSample | None:
    """Spatial centre crop of every spatial modality (and its mask) to ``size`` px.

    The side is rounded down to a multiple of ``multiple`` (the seasonal patch size):
    the MIM arms draw tiles of any patch size x grid (e.g. 3 px at ps3), and an odd
    side gives fewer patch tokens than the strided token mask. Returns None when the
    tile is smaller than one patch.
    """
    hw = [
        min(val.shape[1], val.shape[2]) // Modality.get(name).image_tile_size_factor
        for name in batch.modalities
        if Modality.get(name).is_spatial
        for val in [getattr(batch, name)]
    ]
    side = min([size, *hw])
    side -= side % multiple
    if side <= 0:
        return None
    updates: dict[str, Any] = {}
    for name in batch.modalities:
        spec = Modality.get(name)
        if not spec.is_spatial:
            continue
        for key in (name, f"{name}_mask"):
            val = getattr(batch, key, None)
            if val is None:
                continue
            s = side * spec.image_tile_size_factor
            top = (val.shape[1] - s) // 2
            left = (val.shape[2] - s) // 2
            updates[key] = val[:, top : top + s, left : left + s]
    return batch._replace(**updates)


def causal_cutoffs(
    timestamps: Tensor, periods: Tensor, x: Tensor, scale: float
) -> Tensor:
    """RoPE-time cutoff ``[B]`` for prefix ``[0, x]``: the last timestep with period <= x."""
    days = timestamps_to_days(timestamps).float() * scale  # [B, T]
    big = torch.finfo(days.dtype).max
    inside = periods <= x[:, None]
    cut = torch.where(inside, days, torch.full_like(days, -big)).amax(1)
    return cut + 1e-3
