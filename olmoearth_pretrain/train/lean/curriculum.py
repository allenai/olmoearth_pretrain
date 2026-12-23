"""Progress-dependent bucket mixtures ("curricula") for the lean loader.

By default the lean loader draws each step's bucket with fixed probabilities (the bucket
weights). A :class:`BucketCurriculum` instead makes the probabilities a function of the
training progress ``p`` in [0, 1]: piecewise linear between knots, each knot a
:class:`Mixture`. The loader evaluates it on the host, per step, when it draws the step's
bucket (one ``rng.choice`` with the step's seeded generator, exactly as without a
curriculum). The bucket list is fixed, so every bucket's static shapes and CUDA graph are
the same as without a curriculum; only which pre-captured graph a step replays changes.

A :class:`Mixture` sets a share of the steps per bucket group (e.g. ``fine`` = patch size
1-2) and splits each group's share among its buckets in proportion to their weights
(times an optional ``tilt``). Shares are therefore exact on any bucket list (``v13_like``,
``v13_small``, a custom list): a group with no bucket in the list is dropped and the other
shares renormalized.

Named curricula (:data:`CURRICULA`, recipes: ``FR_LEAN_CURRICULUM=<name>``):

* ``coarse_to_fine``: linear in progress from :data:`COARSE_START` (85% of steps at patch
  size >= 4, 10% at 3, 5% at 1-2) to :data:`FINE_END` (60% at 1-2, 15% at 3, 25% at >= 4).
* ``fine_late``: the bucket list's own weights until progress 0.7, then a linear ramp to
  :data:`FINE_LATE_END` by 0.8 (50% of steps at patch size 1-2, and within both groups
  12-timestep buckets weighted 3x), held to the end.
* ``eval_late``: the bucket list's own weights until 0.7, then a ramp to
  :data:`EVAL_LATE_END` by 0.8, held to the end: 25% of steps on the eval geometry
  (16x16 px, 12 timesteps, per-pixel location queries, patch size 1, 2 or 4: in
  ``v13_like`` only ``ps4_g4_t12_q1``; ``v13_like_eval`` adds patch sizes 1 and 2), 35%
  on the other eval-like shapes (patch size 1, 2 or 4 with 12 timesteps; per-pixel
  queries weighted 2x), 40% on the rest.

What each costs (the mixture's mean step time against progress, from per-bucket H100
timings) is in ``research/buckets.md``; ``scripts/fast_recipe/lean_buckets_report.py``
recomputes it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from olmoearth_pretrain.data.constants import MAX_SEQUENCE_LENGTH
from olmoearth_pretrain.train.lean.buckets import LeanBucket

GroupFn = Callable[[LeanBucket], str]
TiltFn = Callable[[LeanBucket], float]

# Patch sizes and window the evals run at (16x16 px windows, 12 monthly steps, one
# location query per pixel).
EVAL_PATCH_SIZES = (1, 2, 4)
EVAL_PIXELS = 16


@dataclass(frozen=True)
class Mixture:
    """Step probabilities over a bucket list: a share of the steps per bucket group.

    Args:
        group: The group name of a bucket. None: one group (the whole list).
        shares: Share of the steps for each group name ``group`` can return (every name
            it returns must be listed; 0 is allowed). Groups with no bucket in the list
            are dropped and the remaining shares renormalized. None: the whole list in
            proportion to the bucket weights.
        tilt: Within a group, a bucket's share is proportional to
            ``bucket.weight * tilt(bucket)`` (>= 0). None: the weights alone.
    """

    group: GroupFn | None = None
    shares: Mapping[str, float] | None = None
    tilt: TiltFn | None = None

    def probs(self, buckets: list[LeanBucket]) -> np.ndarray:
        """Probabilities of the buckets (sum 1)."""
        weights = np.array([b.weight for b in buckets], dtype=np.float64)
        if self.tilt is not None:
            tilt = np.array([self.tilt(b) for b in buckets], dtype=np.float64)
            if (tilt < 0).any():
                raise ValueError("bucket tilts must be >= 0")
            weights = weights * tilt
        if self.group is None or self.shares is None:
            if weights.sum() <= 0:
                raise ValueError("the mixture gives every bucket weight 0")
            return weights / weights.sum()
        names = [self.group(b) for b in buckets]
        unknown = sorted(set(names) - set(self.shares))
        if unknown:
            raise ValueError(f"no share given for bucket group(s) {unknown}")
        if any(s < 0 for s in self.shares.values()):
            raise ValueError("group shares must be >= 0")
        present = sorted(set(names))
        total = sum(self.shares[g] for g in present)
        if total <= 0:
            raise ValueError(f"groups {present} all have share 0")
        out = np.zeros(len(buckets), dtype=np.float64)
        for g in present:
            share = self.shares[g] / total
            if share == 0:
                continue
            index = np.array([i for i, n in enumerate(names) if n == g])
            group_weights = weights[index]
            if group_weights.sum() <= 0:
                raise ValueError(f"group {g!r} has a share but weight 0")
            out[index] = share * group_weights / group_weights.sum()
        return out


@dataclass(frozen=True)
class BucketCurriculum:
    """Bucket probabilities as a piecewise-linear function of the training progress.

    Args:
        name: Registry name.
        knots: ``(progress, Mixture)`` pairs, progress strictly increasing. Between two
            knots the probabilities are the linear interpolation of the two mixtures'
            probabilities (so every group share moves linearly with progress); before
            the first knot and after the last they are held.
    """

    name: str
    knots: tuple[tuple[float, Mixture], ...]

    def __post_init__(self) -> None:
        """Check the knots."""
        if not self.knots:
            raise ValueError("a curriculum needs at least one knot")
        progress = [p for p, _ in self.knots]
        if any(b <= a for a, b in zip(progress, progress[1:])):
            raise ValueError(f"knot progress must increase strictly, got {progress}")

    def bind(self, buckets: list[LeanBucket]) -> BucketSchedule:
        """The curriculum's probabilities over a fixed bucket list."""
        return BucketSchedule(self, buckets)


class BucketSchedule:
    """A curriculum bound to a bucket list: probabilities at any progress (host side)."""

    def __init__(self, curriculum: BucketCurriculum, buckets: list[LeanBucket]) -> None:
        """Tabulate each knot's mixture over ``buckets``."""
        self.name = curriculum.name
        self.knot_progress = np.array(
            [p for p, _ in curriculum.knots], dtype=np.float64
        )
        self.table = np.stack([m.probs(buckets) for _, m in curriculum.knots])

    def probs(self, progress: float) -> np.ndarray:
        """Bucket probabilities at ``progress`` (held outside the knots' range)."""
        x = self.knot_progress
        if len(x) == 1 or progress <= x[0]:
            out = self.table[0]
        elif progress >= x[-1]:
            out = self.table[-1]
        else:
            k = int(np.searchsorted(x, progress, side="right")) - 1
            alpha = (progress - x[k]) / (x[k + 1] - x[k])
            out = (1.0 - alpha) * self.table[k] + alpha * self.table[k + 1]
        return out / out.sum()


# ---------------------------------------------------------------- bucket groups


def patch_size_group(bucket: LeanBucket) -> str:
    """``fine`` (patch size 1-2), ``mid`` (3) or ``coarse`` (>= 4)."""
    if bucket.patch_size <= 2:
        return "fine"
    return "mid" if bucket.patch_size == 3 else "coarse"


def fine_or_rest(bucket: LeanBucket) -> str:
    """``fine`` (patch size 1-2) or ``rest``."""
    return "fine" if bucket.patch_size <= 2 else "rest"


def is_eval_like(bucket: LeanBucket) -> bool:
    """An eval patch size (1, 2, 4) with a full year (12 timesteps)."""
    return (
        bucket.patch_size in EVAL_PATCH_SIZES
        and bucket.timesteps == MAX_SEQUENCE_LENGTH
    )


def is_eval_geometry(bucket: LeanBucket) -> bool:
    """Eval-like with the eval window (16x16 px) and per-pixel location queries."""
    return (
        is_eval_like(bucket)
        and bucket.pixels == EVAL_PIXELS
        and bucket.query_patch_size == 1
    )


def eval_group(bucket: LeanBucket) -> str:
    """``geometry`` (eval geometry), ``eval`` (other eval-like) or ``rest``."""
    if is_eval_geometry(bucket):
        return "geometry"
    return "eval" if is_eval_like(bucket) else "rest"


def full_year_tilt(factor: float) -> TiltFn:
    """Weight 12-timestep buckets ``factor`` times."""
    return lambda b: factor if b.timesteps == MAX_SEQUENCE_LENGTH else 1.0


def pixel_query_tilt(factor: float) -> TiltFn:
    """Weight buckets with per-pixel location queries ``factor`` times."""
    return lambda b: factor if b.query_patch_size == 1 else 1.0


# ---------------------------------------------------------------- named curricula

BASE = Mixture()
COARSE_START = Mixture(
    group=patch_size_group, shares={"fine": 0.05, "mid": 0.10, "coarse": 0.85}
)
FINE_END = Mixture(
    group=patch_size_group, shares={"fine": 0.60, "mid": 0.15, "coarse": 0.25}
)
FINE_LATE_END = Mixture(
    group=fine_or_rest, shares={"fine": 0.5, "rest": 0.5}, tilt=full_year_tilt(3.0)
)
EVAL_LATE_END = Mixture(
    group=eval_group,
    shares={"geometry": 0.25, "eval": 0.35, "rest": 0.4},
    tilt=pixel_query_tilt(2.0),
)
# Where the late curricula leave the base mixture, and where they reach their end.
LATE_START = 0.7
LATE_FULL = 0.8

CURRICULA: dict[str, BucketCurriculum] = {
    "coarse_to_fine": BucketCurriculum(
        "coarse_to_fine", ((0.0, COARSE_START), (1.0, FINE_END))
    ),
    "fine_late": BucketCurriculum(
        "fine_late", ((LATE_START, BASE), (LATE_FULL, FINE_LATE_END))
    ),
    "eval_late": BucketCurriculum(
        "eval_late", ((LATE_START, BASE), (LATE_FULL, EVAL_LATE_END))
    ),
}


def get_curriculum(name: str | None) -> BucketCurriculum | None:
    """The named curriculum; None for None, ``""`` or ``"none"`` (fixed weights)."""
    if name is None or name in ("", "none"):
        return None
    if name not in CURRICULA:
        raise ValueError(f"unknown curriculum {name!r}; known: {sorted(CURRICULA)}")
    return CURRICULA[name]
