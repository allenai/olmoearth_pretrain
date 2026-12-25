"""Opt-in per-row sampling weights for the lean loader (cropland / rare-crop reweighting).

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
* ``"rarecrop"`` or ``"rarecrop<k>"`` (k >= 2, default 4): rows holding fine crop
  classes that are rare in the training set and carry the eval crop gaps
  (:data:`RARE_CROP_GROUPS`: orchards, grapes, fruits/vegetables, berries, sorghum,
  sunflower, barley, triticale, other small grains, pulses, other crops; CDL codes, so
  US rows only) are drawn up to k times per epoch. A row's draws are
  ``1 + round((k - 1) * min(1, rare_score / saturation))`` (:func:`rare_repeats`), with
  ``rare_score = sum_g frac_g * sqrt(F / F_g)``: ``frac_g`` the window's pixel fraction
  of group g, ``F_g`` the group's pixel count over the set and ``F`` all groups'
  together, so a rarer group counts more (inverse square-root frequency).
  ``saturation`` (default 0.1) is the score that earns the full k. The scores are
  precomputed per stored row by ``scripts/fast_recipe/compact_rarecrop_stats.py`` into
  ``<compact_dir>/stats/rarecrop_stats.npz``. As with ``crop<k>``, each epoch is one
  seeded permutation of every row once plus each row ``draws - 1`` more times (a
  ``crop<k>`` order is the same function with k draws on the cropland rows). Steps log
  ``lean/rare_frac`` (mean rare-crop pixel fraction) and ``lean/rare_rows`` (share of
  upweighted rows) instead of the cropland numbers.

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

# Fine crop classes behind the PASTIS / Canada crop gaps, as the closest CDL codes (USDA
# NASS legend; CDL is the only fine crop-type map in the training sets, US rows only).
# Each code belongs to one group; a double crop goes to its rarer, gap-relevant part.
RARE_CROP_GROUPS: dict[str, tuple[int, ...]] = {
    # PASTIS Orchard, Canada Fruits (trees): cherries, peaches, apples, other tree
    # crops, citrus, pecans, almonds, walnuts, pears, pistachios, prunes, olives,
    # oranges, avocados, pomegranates, nectarines, plums, apricots.
    "orchard": (66, 67, 68, 71, 72, 74, 75, 76, 77, 204, 210, 211, 212, 215, 217)
    + (218, 220, 223),
    # PASTIS Grapevine.
    "grapevine": (69,),
    # PASTIS Fruits/vegetables/flowers, Canada Vegetables.
    "fruits_veg": (43, 46, 47, 48, 49, 50, 54, 57, 206, 207, 208, 209, 213, 214, 216)
    + (219, 222, 227, 229, 243, 244, 245, 246, 247, 248, 249),
    # Canada Fruits (berry/annual): caneberries, strawberries, blueberries, cranberries.
    "berries": (55, 221, 242, 250),
    # PASTIS Sorghum, with the sorghum double crops.
    "sorghum": (4, 234, 235, 236),
    # PASTIS Sunflower.
    "sunflower": (6,),
    # PASTIS Winter / spring barley (CDL has no winter/spring split).
    "barley": (21, 233, 237, 254),
    # PASTIS Winter triticale.
    "triticale": (205, 228),
    # PASTIS Mixed cereal: other small grains, rye, oats, millet, speltz.
    "small_grains": (25, 27, 28, 29, 30, 226, 240),
    # Canada Pulses: dry beans, chick peas, lentils, peas.
    "pulses": (42, 51, 52, 53),
    # Canada Other agr.: other crops, mint, hops, clover, switchgrass, Christmas trees,
    # vetch.
    "other_crops": (14, 44, 56, 58, 60, 70, 224),
}
# The per-row rare-crop statistics (compact_rarecrop_stats.py), in <compact_dir>/stats/.
RARE_STATS_NAME = "rarecrop_stats.npz"
RARE_FRAC_KEY = "rare_frac"
RARE_SCORE_KEY = "rare_score"
DEFAULT_RARE_REPEAT = 4
DEFAULT_RARE_SATURATION = 0.1


def default_row_stats_path(compact_dir: str) -> str:
    """Where ``compact_row_stats.py`` writes a set's per-row statistics."""
    return os.path.join(compact_dir, "stats", "row_stats.npz")


def default_rare_stats_path(compact_dir: str) -> str:
    """Where ``compact_rarecrop_stats.py`` writes a set's per-row rare-crop scores."""
    return os.path.join(compact_dir, "stats", RARE_STATS_NAME)


def rare_code_groups() -> np.ndarray:
    """``[256]`` int8: each CDL code's index in :data:`RARE_CROP_GROUPS`, -1 if none."""
    lut = np.full(256, -1, dtype=np.int8)
    for g, codes in enumerate(RARE_CROP_GROUPS.values()):
        for code in codes:
            if lut[code] != -1:
                raise ValueError(f"CDL code {code} is in two rare-crop groups")
            lut[code] = g
    return lut


def rare_repeats(score: np.ndarray, repeat: int, saturation: float) -> np.ndarray:
    """Draws per epoch of each row: ``1 + round((repeat - 1) * min(1, score / saturation))``.

    Rounded half up.
    """
    if saturation <= 0:
        raise ValueError(f"rare-crop saturation must be > 0, got {saturation}")
    level = np.minimum(np.asarray(score, dtype=np.float64) / saturation, 1.0)
    return 1 + np.floor((repeat - 1) * level + 0.5).astype(np.int64)


@dataclass(frozen=True)
class RowWeightScheme:
    """A parsed ``row_weights`` name.

    ``repeat`` k for ``crop<k>``, ``mix_pct`` for ``cropmix<pct>``, ``rare_repeat`` k
    for ``rarecrop<k>``.
    """

    name: str
    repeat: int = 1
    mix_pct: int = 0
    rare_repeat: int = 0

    @property
    def reorders(self) -> bool:
        """Whether the epoch order differs from the uniform permutation."""
        return self.repeat > 1 or self.mix_pct > 0 or self.rare_repeat > 1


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
    match = re.fullmatch(r"rarecrop(\d+)?", key)
    if match:
        repeat = int(match.group(1) or DEFAULT_RARE_REPEAT)
        if repeat < 2:
            raise ValueError(f"row_weights {name!r}: rarecrop<k> needs k >= 2")
        return RowWeightScheme(key, rare_repeat=repeat)
    raise ValueError(
        f"unknown row_weights {name!r}: expected none, uniform, crop<k> (k >= 2, e.g. "
        "crop2, crop3), cropmix[<pct>] or rarecrop[<k>]"
    )


def _check_rows_and_build(
    path: str, rows: int, num_rows: int, stats_build: str | None, build_id: str | None
) -> None:
    """Refuse statistics of another size or build than the set's."""
    if rows != num_rows:
        raise ValueError(f"{path}: {rows} rows of statistics, the set has {num_rows}")
    if build_id is not None and stats_build is not None and stats_build != build_id:
        raise ValueError(
            f"{path}: statistics of build {stats_build!r}, the set is {build_id!r}"
        )


def load_crop_frac(path: str, num_rows: int, build_id: str | None = None) -> np.ndarray:
    """``crop_frac`` per stored row of a set, checked against the set's size and build."""
    with np.load(path) as stats:
        crop_frac = np.asarray(stats[CROP_FRAC_KEY], dtype=np.float32)
        stats_build = str(stats["build_id"]) if "build_id" in stats.files else None
    _check_rows_and_build(path, len(crop_frac), num_rows, stats_build, build_id)
    return crop_frac


def load_rare_stats(
    path: str, num_rows: int, build_id: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """``(rare_frac, rare_score)`` per stored row of a set, checked like ``crop_frac``."""
    with np.load(path) as stats:
        rare_frac = np.asarray(stats[RARE_FRAC_KEY], dtype=np.float32)
        rare_score = np.asarray(stats[RARE_SCORE_KEY], dtype=np.float32)
        stats_build = str(stats["build_id"]) if "build_id" in stats.files else None
    _check_rows_and_build(path, len(rare_score), num_rows, stats_build, build_id)
    return rare_frac, rare_score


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
        crop_frac: The per-row statistic each step logs the mean of, per prepared row
            (the loader's row indices): the cropland pixel fraction, or for
            ``rarecrop`` the rare-crop pixel fraction.
        threshold: A row with ``crop_frac >= threshold`` is a cropland row (``crop<k>``,
            ``cropmix``, ``uniform``; for ``rarecrop`` the score saturation, kept for
            the record).
        batch_size: Rows per step (the loader's global batch).
        repeats: Draws per epoch of each prepared row (``rarecrop``; from
            :func:`rare_repeats`). None: from the scheme (k on cropland rows for
            ``crop<k>``).
    """

    def __init__(
        self,
        scheme: RowWeightScheme,
        crop_frac: np.ndarray,
        threshold: float,
        batch_size: int,
        repeats: np.ndarray | None = None,
    ) -> None:
        """Find the cropland (or upweighted) rows and the epoch length."""
        self.scheme = scheme
        self.crop_frac = np.asarray(crop_frac, dtype=np.float32)
        self.threshold = float(threshold)
        self.batch_size = batch_size
        n = len(self.crop_frac)
        self.num_rows = n
        if scheme.rare_repeat:
            if repeats is None:
                raise ValueError(f"row_weights {scheme.name}: needs per-row repeats")
            self.repeats: np.ndarray | None = np.asarray(repeats, dtype=np.int64)
            if self.repeats.shape != (n,) or (self.repeats < 1).any():
                raise ValueError("repeats must be >= 1 for every row")
            # The rows drawn more than once (the step logs their share).
            self.is_crop = self.repeats > 1
        else:
            self.is_crop = self.crop_frac >= self.threshold
            self.repeats = (
                np.where(self.is_crop, scheme.repeat, 1).astype(np.int64)
                if scheme.repeat > 1
                else None
            )
        self.crop_rows = np.flatnonzero(self.is_crop)
        # Logged as lean/<stat_name>_frac and lean/<stat_name>_rows.
        self.stat_name = "rare" if scheme.rare_repeat else "crop"
        if scheme.mix_pct:
            if len(self.crop_rows) == 0:
                raise ValueError(
                    f"row_weights {scheme.name}: no row has crop_frac >= {threshold}"
                )
            self.crop_slots = mix_slots(batch_size, scheme.mix_pct)
            self.epoch_rows = (n // batch_size) * batch_size
        elif self.repeats is not None:
            self.epoch_rows = int(self.repeats.sum())
        else:
            self.epoch_rows = n

    def epoch_order(self, seed: int, epoch: int) -> np.ndarray:
        """The epoch's rows in order (``epoch_rows`` prepared-row indices)."""
        n = self.num_rows
        # The uniform order is the loader's original permutation (same generator).
        uniform = np.random.default_rng([seed, epoch]).permutation(n)
        if self.repeats is not None:
            # Every row once, then each row repeats - 1 more times in row order (for
            # crop<k>: each cropland row k - 1 times, the order this scheme always had).
            extra = np.repeat(np.arange(n), self.repeats - 1)
            items = np.concatenate([np.arange(n), extra])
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
        """Expected (flagged-row share, mean statistic) of the drawn rows.

        Flagged rows: cropland rows, or for ``rarecrop`` the upweighted rows.
        """
        n_crop = len(self.crop_rows)
        p = n_crop / max(self.num_rows, 1)
        mean_all = float(self.crop_frac.mean()) if self.num_rows else 0.0
        mean_crop = float(self.crop_frac[self.crop_rows].mean()) if n_crop else 0.0
        if self.repeats is not None:
            total = float(self.repeats.sum())
            share = float(self.repeats[self.crop_rows].sum()) / total
            mean = float((self.repeats * self.crop_frac.astype(np.float64)).sum())
            return share, mean / total
        if self.scheme.mix_pct:
            s = self.scheme.mix_pct / 100
            return s + (1 - s) * p, s * mean_crop + (1 - s) * mean_all
        return p, mean_all

    def batch_stats(self, rows: np.ndarray) -> tuple[float, float]:
        """(mean statistic, flagged-row share) of a step's prepared rows."""
        if len(rows) == 0:
            return 0.0, 0.0
        return float(self.crop_frac[rows].mean()), float(self.is_crop[rows].mean())

    def describe(self) -> str:
        """One line for the log."""
        share, mean = self.expected()
        uniform_share = len(self.crop_rows) / max(self.num_rows, 1)
        if self.scheme.rare_repeat:
            assert self.repeats is not None
            levels = np.bincount(self.repeats, minlength=self.scheme.rare_repeat + 1)
            return (
                f"row weights {self.scheme.name!r} (score saturation "
                f"{self.threshold:g}): {len(self.crop_rows)} of {self.num_rows} rows "
                f"upweighted ({uniform_share:.2%}; rows by draws per epoch "
                f"{ {k: int(v) for k, v in enumerate(levels) if k and v} }); expected "
                f"in batches: {share:.2%} upweighted rows, mean rare_frac {mean:.4f} "
                f"(uniform: {uniform_share:.2%}, {float(self.crop_frac.mean()):.4f}); "
                f"epoch {self.epoch_rows} rows"
            )
        return (
            f"row weights {self.scheme.name!r}: {len(self.crop_rows)} of "
            f"{self.num_rows} rows with crop_frac >= {self.threshold:g} "
            f"({uniform_share:.1%}); expected in batches: {share:.1%} cropland rows, "
            f"mean crop_frac {mean:.3f} (uniform: {uniform_share:.1%}, "
            f"{float(self.crop_frac.mean()):.3f}); epoch {self.epoch_rows} rows"
        )
