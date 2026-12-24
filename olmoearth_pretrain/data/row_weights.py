"""Opt-in per-row sampling weights for the lean loader (cropland reweighting).

Model-free: the weights come from the training set's own map layers, precomputed per
stored row by ``scripts/fast_recipe/compact_row_stats.py`` into
``<compact_dir>/stats/row_stats.npz``. A row is a *cropland row* when its window's
cropland pixel fraction ``crop_frac`` (WorldCover class 40 or WorldCereal temporary
crops, over the stored 32 x 32 window) is at least ``threshold`` (default 0.1).

Schemes (``LeanDataLoaderConfig.row_weights``; recipes: ``FR_LEAN_ROW_WEIGHTS``):

* ``None`` / ``"none"``: off. The epoch order is the uniform seeded permutation and no
  statistics are read (the loader's original behavior).
* ``"uniform"``: the same order (identical batches), but the statistics are read, so
  each step logs its rows' cropland fraction: the baseline for the schemes below.
* ``"crop<k>"`` (k >= 2, e.g. ``crop2``, ``crop3``): each epoch is one seeded
  permutation of every row once plus every cropland row k - 1 more times, so cropland
  rows are drawn exactly k times as often as the others (and every row is seen every
  epoch). The epoch has ``n + (k - 1) * n_crop`` rows.
* ``"cropmix"`` or ``"cropmix<pct>"`` (default 50): ``pct``% of every step's rows come
  from the cropland rows (consecutive seeded permutations of them), the rest from the
  uniform permutation of all rows (so cropland rows also appear there). The two kinds
  are interleaved within the step, so a bucket that takes only the first rows of the
  step (``LeanBucket.batch_size``) gets the same mix. The epoch has ``n // batch``
  steps, as with the uniform order.

Every order is a function of (seed, epoch) and the statistics only, so a resumed run
(seed, epoch, batches processed) continues with the same rows.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# Key of the per-row cropland pixel fraction in row_stats.npz.
CROP_FRAC_KEY = "crop_frac"
DEFAULT_CROP_THRESHOLD = 0.1


def default_row_stats_path(compact_dir: str) -> str:
    """Where ``compact_row_stats.py`` writes a set's per-row statistics."""
    return os.path.join(compact_dir, "stats", "row_stats.npz")


@dataclass(frozen=True)
class RowWeightScheme:
    """A parsed ``row_weights`` name: ``repeat`` k for ``crop<k>``, ``mix_pct`` for cropmix."""

    name: str
    repeat: int = 1
    mix_pct: int = 0

    @property
    def reorders(self) -> bool:
        """Whether the epoch order differs from the uniform permutation."""
        return self.repeat > 1 or self.mix_pct > 0


def parse_row_weights(name: str | None) -> RowWeightScheme | None:
    """The scheme of a ``row_weights`` name; None when off."""
    if name is None:
        return None
    key = name.strip().lower()
    if key in ("", "none", "off"):
        return None
    if key == "uniform":
        return RowWeightScheme("uniform")
    match = re.fullmatch(r"crop(\d+)", key)
    if match:
        repeat = int(match.group(1))
        if repeat < 2:
            raise ValueError(f"row_weights {name!r}: crop<k> needs k >= 2")
        return RowWeightScheme(key, repeat=repeat)
    match = re.fullmatch(r"cropmix(\d+)?", key)
    if match:
        pct = int(match.group(1) or 50)
        if not 0 < pct < 100:
            raise ValueError(f"row_weights {name!r}: cropmix<pct> needs 0 < pct < 100")
        return RowWeightScheme(key, mix_pct=pct)
    raise ValueError(
        f"unknown row_weights {name!r}: expected none, uniform, crop<k> (k >= 2, e.g. "
        "crop2, crop3) or cropmix[<pct>]"
    )


def load_crop_frac(path: str, num_rows: int, build_id: str | None = None) -> np.ndarray:
    """``crop_frac`` per stored row of a set, checked against the set's size and build."""
    with np.load(path) as stats:
        crop_frac = np.asarray(stats[CROP_FRAC_KEY], dtype=np.float32)
        stats_build = str(stats["build_id"]) if "build_id" in stats.files else None
    if len(crop_frac) != num_rows:
        raise ValueError(
            f"{path}: {len(crop_frac)} rows of statistics, the set has {num_rows}"
        )
    if build_id is not None and stats_build is not None and stats_build != build_id:
        raise ValueError(
            f"{path}: statistics of build {stats_build!r}, the set is {build_id!r}"
        )
    return crop_frac


def mix_slots(batch: int, pct: int) -> np.ndarray:
    """Which of a step's ``batch`` slots hold cropland rows: ``pct``% of every prefix.

    Slot ``i`` is a cropland slot when ``floor((i + 1) * pct / 100)`` exceeds
    ``floor(i * pct / 100)`` (integer arithmetic), so the first ``b`` slots hold
    ``floor(b * pct / 100)`` of them for every ``b``.
    """
    i = np.arange(batch)
    return ((i + 1) * pct) // 100 > (i * pct) // 100


class RowSampler:
    """The per-epoch row order of a scheme over a source's prepared rows.

    Args:
        scheme: The parsed scheme.
        crop_frac: Cropland pixel fraction per prepared row (the loader's row indices).
        threshold: A row with ``crop_frac >= threshold`` is a cropland row.
        batch_size: Rows per step (the loader's global batch).
    """

    def __init__(
        self,
        scheme: RowWeightScheme,
        crop_frac: np.ndarray,
        threshold: float,
        batch_size: int,
    ) -> None:
        """Find the cropland rows and the epoch length."""
        self.scheme = scheme
        self.crop_frac = np.asarray(crop_frac, dtype=np.float32)
        self.threshold = float(threshold)
        self.batch_size = batch_size
        self.is_crop = self.crop_frac >= self.threshold
        self.crop_rows = np.flatnonzero(self.is_crop)
        n = len(self.crop_frac)
        self.num_rows = n
        if scheme.mix_pct:
            if len(self.crop_rows) == 0:
                raise ValueError(
                    f"row_weights {scheme.name}: no row has crop_frac >= {threshold}"
                )
            self.crop_slots = mix_slots(batch_size, scheme.mix_pct)
            self.epoch_rows = (n // batch_size) * batch_size
        else:
            self.epoch_rows = n + (scheme.repeat - 1) * len(self.crop_rows)

    def epoch_order(self, seed: int, epoch: int) -> np.ndarray:
        """The epoch's rows in order (``epoch_rows`` prepared-row indices)."""
        n = self.num_rows
        # The uniform order is the loader's original permutation (same generator).
        uniform = np.random.default_rng([seed, epoch]).permutation(n)
        if self.scheme.repeat > 1:
            items = np.concatenate(
                [np.arange(n), np.repeat(self.crop_rows, self.scheme.repeat - 1)]
            )
            rng = np.random.default_rng([seed, epoch, 3])
            return items[rng.permutation(len(items))]
        if self.scheme.mix_pct:
            steps = n // self.batch_size
            num_crop = int(self.crop_slots.sum())
            num_uniform = self.batch_size - num_crop
            need = steps * num_crop
            rng = np.random.default_rng([seed, epoch, 4])
            cycles = -(-need // len(self.crop_rows)) if need else 0
            crop_seq = (
                np.concatenate([rng.permutation(self.crop_rows) for _ in range(cycles)])
                if cycles
                else np.zeros(0, dtype=np.int64)
            )
            order = np.empty((steps, self.batch_size), dtype=np.int64)
            order[:, self.crop_slots] = crop_seq[:need].reshape(steps, num_crop)
            order[:, ~self.crop_slots] = uniform[: steps * num_uniform].reshape(
                steps, num_uniform
            )
            return order.reshape(-1)
        return uniform

    def expected(self) -> tuple[float, float]:
        """Expected (cropland-row share, mean crop_frac) of the drawn rows."""
        n_crop = len(self.crop_rows)
        p = n_crop / max(self.num_rows, 1)
        mean_all = float(self.crop_frac.mean()) if self.num_rows else 0.0
        mean_crop = float(self.crop_frac[self.crop_rows].mean()) if n_crop else 0.0
        if self.scheme.repeat > 1:
            extra = (self.scheme.repeat - 1) * n_crop
            total = self.num_rows + extra
            share = (n_crop + extra) / total
            mean = (mean_all * self.num_rows + mean_crop * extra) / total
            return share, mean
        if self.scheme.mix_pct:
            s = self.scheme.mix_pct / 100
            return s + (1 - s) * p, s * mean_crop + (1 - s) * mean_all
        return p, mean_all

    def batch_stats(self, rows: np.ndarray) -> tuple[float, float]:
        """(mean crop_frac, cropland-row share) of a step's prepared rows."""
        if len(rows) == 0:
            return 0.0, 0.0
        return float(self.crop_frac[rows].mean()), float(self.is_crop[rows].mean())

    def describe(self) -> str:
        """One line for the log."""
        share, mean = self.expected()
        uniform_share = len(self.crop_rows) / max(self.num_rows, 1)
        return (
            f"row weights {self.scheme.name!r}: {len(self.crop_rows)} of "
            f"{self.num_rows} rows with crop_frac >= {self.threshold:g} "
            f"({uniform_share:.1%}); expected in batches: {share:.1%} cropland rows, "
            f"mean crop_frac {mean:.3f} (uniform: {uniform_share:.1%}, "
            f"{float(self.crop_frac.mean()):.3f}); epoch {self.epoch_rows} rows"
        )
