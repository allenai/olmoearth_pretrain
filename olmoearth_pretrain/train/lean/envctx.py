"""Climate-context (ENVCTX) supervision for the lean train module (opt-in; off by default).

Lever #6 of ``research/big_levers.md`` (fast-recipe folder): location alone scores close
to our models on Ethiopia, US trees and Descals, and Galileo lost kNN accuracy without
its climate inputs; our ERA5 *input* (v1.1) gave about nothing, so this tries climate as
a *target*. ``scripts/fast_recipe/build_envctx.py`` turns each training window's stored
ERA5-Land daily series (``era5_365dhistory``: 14 variables x 720 days) into a 48-value
climate vector (:data:`FEATURE_NAMES`: annual temperature, humidity, precipitation,
evaporation, aridity, radiation, albedo, soil-moisture and wind scalars, plus the 12
calendar-month means of 2 m temperature and precipitation), z-scored and clipped to
+-5, and optionally the window centre's Koppen-Geiger class (Beck et al. 2023, 1 km,
classes 1..30, 0 none). They are row layers of the compact sets
(``CompactSourceConfig.row_layers``: ``envctx`` ``(rows, 48)`` float16 and ``koppen``
``(rows, 1)`` uint8, each with its rows' validity: False where ERA5-Land has no data,
i.e. water, or where no Koppen class exists).

A window-level head (``LatentMIM.envctx_head``, zero-initialized last layer) reads the
mean of each sample's location tokens and predicts the vector (and, with the Koppen
term, 30 class logits after it). Losses (:func:`envctx_losses`): the smooth-L1 (Huber,
``beta``) over the 48 values, averaged over dims and the valid rows; the Koppen
cross-entropy over the rows with a valid class. Only climate variables are targets
(ruling R3: no lat/lon target).

Everything is static-shaped (masks, no boolean indexing), with no host synchronization
and no random draw.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

# The row layers' names (``<dir>/envctx.npy``, ``<dir>/koppen.npy``).
ENVCTX = "envctx"
KOPPEN = "koppen"
MONTHS = (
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
# The builder's feature table (``build_envctx.FEATURES``; ``meta.json`` "features").
SCALAR_NAMES = (
    "t2m_mean",
    "t2m_range",
    "t2m_daily_sd",
    "frost_day_frac",
    "gdd5",
    "d2m_mean",
    "dewpoint_depression",
    "tp_annual_log",
    "tp_seasonality_cv",
    "wet_day_frac",
    "pev_annual_log",
    "e_annual_log",
    "aridity_log",
    "ro_annual_log",
    "ssrd_mean",
    "ssrd_range",
    "str_mean",
    "albedo_mean",
    "albedo_max_month",
    "swvl1_mean",
    "swvl1_range",
    "swvl2_mean",
    "swvl2_range",
    "wind_mean",
)
FEATURE_NAMES: tuple[str, ...] = (
    *SCALAR_NAMES,
    *(f"t2m_{m}" for m in MONTHS),
    *(f"tp_{m}" for m in MONTHS),
)
ENVCTX_DIM = len(FEATURE_NAMES)
# Feature groups for the logged per-group losses and R^2: [start, end).
ENVCTX_GROUPS: dict[str, tuple[int, int]] = {
    "scalars": (0, len(SCALAR_NAMES)),
    "t2m_monthly": (len(SCALAR_NAMES), len(SCALAR_NAMES) + 12),
    "tp_monthly": (len(SCALAR_NAMES) + 12, ENVCTX_DIM),
}
# Koppen-Geiger classes 1..30 (Beck et al. 2023 legend); 0 is no class.
KOPPEN_CLASSES = (
    "Af", "Am", "Aw", "BWh", "BWk", "BSh", "BSk", "Csa", "Csb", "Csc", "Cwa", "Cwb",
    "Cwc", "Cfa", "Cfb", "Cfc", "Dsa", "Dsb", "Dsc", "Dsd", "Dwa", "Dwb", "Dwc", "Dwd",
    "Dfa", "Dfb", "Dfc", "Dfd", "ET", "EF",
)  # fmt: skip
NUM_KOPPEN = len(KOPPEN_CLASSES)
DEFAULT_BETA = 1.0


def head_dim(koppen: bool) -> int:
    """Output width of the head: the vector, then the Koppen logits if on."""
    return ENVCTX_DIM + (NUM_KOPPEN if koppen else 0)


def check_features(meta: dict) -> None:
    """A row layer's ``meta.json`` feature table must be :data:`FEATURE_NAMES`."""
    stored = [f.get("name") for f in meta.get("features", [])]
    if stored != list(FEATURE_NAMES):
        raise ValueError(
            f"envctx row layer features {stored} differ from envctx.FEATURE_NAMES "
            "(rebuild it, or update envctx.py)"
        )


def check_koppen(meta: dict) -> None:
    """A row layer's ``meta.json`` Koppen class table must be :data:`KOPPEN_CLASSES`."""
    stored = list(meta.get("koppen", {}).get("classes", []))
    if stored != list(KOPPEN_CLASSES):
        raise ValueError(
            f"koppen row layer classes {stored} differ from envctx.KOPPEN_CLASSES"
        )


def pool_tokens(tokens: Tensor) -> Tensor:
    """``[B, C]`` mean of ``[B, N, C]`` location tokens (the head's window input)."""
    return tokens.mean(dim=1)


def masked_smooth_l1(
    pred: Tensor, target: Tensor, valid: Tensor, beta: float = DEFAULT_BETA
) -> Tensor:
    """Mean smooth-L1 over dims and valid rows (0 with no valid row).

    Args:
        pred: ``[B, D]`` predictions (float32).
        target: ``[B, D]`` targets.
        valid: ``[B]`` bool.
        beta: The Huber transition (``F.smooth_l1_loss``'s ``beta``).
    """
    per_row = F.smooth_l1_loss(pred, target, reduction="none", beta=beta).mean(-1)
    w = valid.to(per_row.dtype)
    return (per_row * w).sum() / w.sum().clamp(min=1.0)


def masked_sse_sst(
    pred: Tensor, target: Tensor, valid: Tensor
) -> tuple[Tensor, Tensor]:
    """``SSE`` and ``SST`` over the valid rows, SST about their batch mean (0, 0 if none).

    Sums, so a window of steps aggregates as ``1 - sum(SSE) / sum(SST)`` (steps without
    a valid row add nothing).
    """
    w = valid.to(pred.dtype)[:, None]
    n = w.sum().clamp(min=1.0)
    mean = (target * w).sum(0, keepdim=True) / n
    sse = (((pred - target) ** 2) * w).sum()
    sst = (((target - mean) ** 2) * w).sum()
    return sse, sst


def masked_r2(pred: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """``1 - SSE / SST`` over the valid rows, SST about their batch mean (0 if none)."""
    sse, sst = masked_sse_sst(pred, target, valid)
    return torch.where(sst > 0, 1.0 - sse / sst.clamp(min=1e-12), torch.zeros_like(sst))


def koppen_ce_sums(
    logits: Tensor, cls: Tensor, valid: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """:func:`koppen_ce`, plus its correct and labelled row counts (sums over steps)."""
    cls = cls.long()
    ok = valid & (cls >= 1) & (cls <= NUM_KOPPEN)
    target = (cls - 1).clamp(0, NUM_KOPPEN - 1)
    ce = F.cross_entropy(logits, target, reduction="none")
    w = ok.to(ce.dtype)
    n = w.sum().clamp(min=1.0)
    correct = ((logits.argmax(-1) == target).to(ce.dtype) * w).sum()
    return (ce * w).sum() / n, correct / n, correct, w.sum()


def koppen_ce(logits: Tensor, cls: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Mean cross-entropy and top-1 accuracy over rows with a valid class 1..30.

    Args:
        logits: ``[B, NUM_KOPPEN]`` (float32).
        cls: ``[B]`` class (1..30; anything else is ignored).
        valid: ``[B]`` bool row validity.
    """
    loss, acc, _, _ = koppen_ce_sums(logits, cls, valid)
    return loss, acc


def envctx_losses(
    out: Tensor,
    target: Tensor,
    valid: Tensor,
    koppen: Tensor | None = None,
    koppen_valid: Tensor | None = None,
    beta: float = DEFAULT_BETA,
) -> tuple[Tensor, Tensor | None, dict[str, Tensor]]:
    """The vector term, the Koppen term (None without classes) and metrics.

    Args:
        out: ``[B, head_dim]`` head outputs (float32): the vector, then the logits.
        target: ``[B, ENVCTX_DIM]`` z-scored targets.
        valid: ``[B]`` bool, rows with a target.
        koppen: ``[B, 1]`` or ``[B]`` class per row (None: no Koppen term).
        koppen_valid: ``[B]`` bool.
        beta: Smooth-L1 transition.
    """
    target = target.float()
    pred = out[:, :ENVCTX_DIM]
    term = masked_smooth_l1(pred, target, valid, beta)
    detached = pred.detach()
    metrics: dict[str, Tensor] = {"envctx/loss": term.detach()}
    sse, sst = masked_sse_sst(detached, target, valid)
    metrics["envctx/r2"] = torch.where(
        sst > 0, 1.0 - sse / sst.clamp(min=1e-12), torch.zeros_like(sst)
    )
    for group, (start, end) in ENVCTX_GROUPS.items():
        metrics[f"envctx/r2_{group}"] = masked_r2(
            detached[:, start:end], target[:, start:end], valid
        )
    metrics["envctx/valid_frac"] = valid.float().mean()
    koppen_term = None
    koppen_sums: tuple[Tensor, Tensor] | None = None
    if koppen is not None:
        assert koppen_valid is not None
        koppen_term, acc, correct, count = koppen_ce_sums(
            out[:, ENVCTX_DIM : ENVCTX_DIM + NUM_KOPPEN],
            koppen.reshape(-1),
            koppen_valid,
        )
        koppen_sums = (correct, count)
        metrics["envctx/koppen_loss"] = koppen_term.detach()
        metrics["envctx/koppen_acc"] = acc
        metrics["envctx/koppen_valid_frac"] = (
            (
                koppen_valid
                & (koppen.reshape(-1).long() >= 1)
                & (koppen.reshape(-1).long() <= NUM_KOPPEN)
            )
            .float()
            .mean()
        )
    # Sums for aggregating over steps (code review B5): steps without a valid row log
    # r2 = 0 and koppen_acc = 0 above, which bias averages of those; 1 - sum(sse) /
    # sum(sst) and sum(koppen_correct) / sum(koppen_count) over a window do not.
    metrics["envctx/labelled"] = valid.any().float()
    metrics["envctx/sse"] = sse
    metrics["envctx/sst"] = sst
    if koppen_sums is not None:
        metrics["envctx/koppen_correct"], metrics["envctx/koppen_count"] = koppen_sums
    return term, koppen_term, metrics


def feature_groups(names: Sequence[str] = FEATURE_NAMES) -> dict[str, list[str]]:
    """The feature names of each :data:`ENVCTX_GROUPS` group (for reports)."""
    return {g: list(names[a:b]) for g, (a, b) in ENVCTX_GROUPS.items()}
