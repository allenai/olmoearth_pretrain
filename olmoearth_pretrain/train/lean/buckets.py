"""Fixed batch-shape buckets for the lean training path, and their static token bounds.

The v1.3 data loader draws a new ``(patch_size, grid, timesteps, location-query patch
size)`` for every rank batch from a continuous sampler, so no two steps need to share
tensor shapes. The lean path instead draws each step's shape from a short list of
:class:`LeanBucket` s, so each bucket can be compiled once and captured as a CUDA graph.

Every tensor of a bucket's step has a static shape, including the encoder and decoder
sequence lengths, which the model otherwise cuts to the batch maximum read from the
masks. :func:`token_bounds` gives upper bounds on those lengths that follow from the
``random_time_with_decode`` masking rules alone, so cutting the sorted sequences to the
bound never drops a token: padding positions are masked out of attention and losses
exactly as the batch-maximum padding is today.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from olmoearth_pretrain.config import Config


@dataclass
class LeanBucket(Config):
    """One static batch shape.

    Args:
        patch_size: Token patch size in pixels.
        grid: Tokens along each side; the crop is ``grid * patch_size`` pixels square.
        timesteps: Timesteps of the multitemporal modalities.
        location_query_patch_size: Pixels per AttentionPooler location query along each
            side; must divide ``patch_size``. None = ``patch_size`` (one query per
            token).
        weight: Relative probability of drawing this bucket for a step.
        batch_size: Samples in this bucket's steps. None (default) = the loader's
            ``global_batch_size``; a smaller value (at most ``global_batch_size``) lets
            a much larger shape (e.g. the 16x16 px eval geometry at patch size 1) fit
            in memory next to the others. The step's loss is a mean over its samples,
            as for any batch size, so these steps carry fewer samples, not less weight.
        batch_fraction: Instead of ``batch_size``: this fraction of the loader's
            ``global_batch_size`` (rounded, at least 1), so a preset keeps its per-step
            cost balance at any global batch.
        source: Name of the compact crop set the bucket's samples come from: None
            (default) = the loader's main set; otherwise one of the loader's
            ``extra_sources`` (e.g. ``"wide"``, a set of larger crops for grids that do
            not fit the main set's crops).
        all_sensors: Full-sensor encode masking (changes training; default False:
            ``random_time_with_decode`` as everywhere else): every sample with data at
            two or more timesteps encodes every present encodable band set (S2, S1 and
            Landsat together, which the default 2-of-3 band-set draw never does) and is
            masked by whole timesteps, all band sets at the same months: each band set
            encodes its tokens at the encoded months and decodes them at the others
            (:meth:`~olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler.token_masks`).
            :func:`token_bounds` gives such a bucket room for every band set's encoded
            (and decoded) months, ~1.5x the encoder and up to 3x the band-set decoder
            tokens of the default masking for the v1.3 sensors, so it usually takes a
            ``batch_fraction`` below 1.
    """

    patch_size: int
    grid: int
    timesteps: int
    location_query_patch_size: int | None = None
    weight: float = 1.0
    batch_size: int | None = None
    batch_fraction: float | None = None
    source: str | None = None
    all_sensors: bool = False

    @property
    def pixels(self) -> int:
        """Crop side in pixels."""
        return self.grid * self.patch_size

    @property
    def query_patch_size(self) -> int:
        """The location-query patch size, resolved."""
        if self.location_query_patch_size is None:
            return self.patch_size
        return self.location_query_patch_size

    @property
    def num_location_queries(self) -> int:
        """Location queries per sample."""
        side = self.pixels // self.query_patch_size
        return side * side

    @property
    def key(self) -> tuple[int, int, int, int]:
        """``(patch_size, grid, timesteps, location_query_patch_size)``."""
        return (self.patch_size, self.grid, self.timesteps, self.query_patch_size)

    def validate(self, crop_px: int | None = None, max_patch_size: int = 8) -> None:
        """Check the bucket fits the crop and the model."""
        if self.patch_size < 1 or self.patch_size > max_patch_size:
            raise ValueError(
                f"patch_size {self.patch_size} not in [1, {max_patch_size}]"
            )
        if self.grid < 1 or self.timesteps < 1:
            raise ValueError(f"bad bucket {self}")
        if self.patch_size % self.query_patch_size != 0:
            raise ValueError(
                f"location_query_patch_size {self.query_patch_size} does not divide "
                f"patch_size {self.patch_size}"
            )
        if crop_px is not None and self.pixels > crop_px:
            raise ValueError(
                f"bucket {self.key} needs {self.pixels} px, the crops are {crop_px} px"
            )
        if self.weight <= 0:
            raise ValueError(f"bucket weight must be positive, got {self.weight}")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError(f"bucket batch_size must be >= 1, got {self.batch_size}")
        if self.batch_fraction is not None:
            if self.batch_size is not None:
                raise ValueError("set batch_size or batch_fraction, not both")
            if not 0 < self.batch_fraction <= 1:
                raise ValueError(
                    f"bucket batch_fraction must be in (0, 1], got {self.batch_fraction}"
                )
        if self.all_sensors and self.timesteps < 2:
            raise ValueError(
                f"all_sensors masks by whole timesteps; bucket {self} has one timestep"
            )

    def resolved_batch_size(self, global_batch_size: int) -> int:
        """Samples in this bucket's steps under a loader's ``global_batch_size``."""
        if self.batch_fraction is not None:
            return max(1, round(global_batch_size * self.batch_fraction))
        if self.batch_size is None:
            return global_batch_size
        if self.batch_size > global_batch_size:
            raise ValueError(
                f"bucket {self} has batch_size {self.batch_size} > the global batch "
                f"size {global_batch_size}"
            )
        return self.batch_size

    def __str__(self) -> str:
        """Short name, e.g. ``ps2_g8_t12_q1``.

        ``_b16`` is appended with a batch size, ``_f0.5`` with a batch fraction,
        ``_all`` with ``all_sensors`` and ``@wide`` with a source other than the main
        one.
        """
        name = f"ps{self.patch_size}_g{self.grid}_t{self.timesteps}_q{self.query_patch_size}"
        if self.batch_size is not None:
            name += f"_b{self.batch_size}"
        if self.batch_fraction is not None:
            name += f"_f{self.batch_fraction:g}"
        if self.all_sensors:
            name += "_all"
        if self.source is not None:
            name += f"@{self.source}"
        return name


def _buckets(rows: list[tuple[int, int, int, int, float]]) -> list[LeanBucket]:
    return [
        LeanBucket(
            patch_size=ps, grid=g, timesteps=t, location_query_patch_size=q, weight=w
        )
        for ps, g, t, q, w in rows
    ]


# Approximates the v1.3 shape sampler (token budget 3072 counted over 6 band sets, token
# floor 228, temporal bias 2.75, time-priority 0.5, grids 1-16 + coarse tail, 512
# location queries) on 32 px tiles: each patch size keeps its 1/8 share, split between a
# full-year small grid (t >= 9, ~50-80% of draws) and a larger grid with fewer
# timesteps, with the location-query sizes the sampler draws most. Weights are the
# sampler's frequencies (200k simulated draws), rounded.
V13_LIKE: list[LeanBucket] = _buckets(
    [
        (1, 4, 12, 1, 0.52),
        (1, 10, 4, 1, 0.48),
        (2, 4, 12, 1, 0.27),
        (2, 4, 12, 2, 0.27),
        (2, 10, 4, 2, 0.46),
        (3, 4, 12, 3, 0.32),
        (3, 4, 12, 1, 0.32),
        (3, 8, 6, 3, 0.36),
        (4, 4, 12, 4, 0.24),
        (4, 4, 12, 2, 0.24),
        (4, 4, 12, 1, 0.23),
        (4, 7, 7, 4, 0.29),
        (5, 4, 12, 5, 0.55),
        (5, 4, 12, 1, 0.24),
        (5, 5, 7, 5, 0.21),
        (6, 3, 12, 6, 0.27),
        (6, 3, 12, 3, 0.27),
        (6, 3, 12, 2, 0.26),
        (6, 4, 7, 3, 0.20),
        (7, 3, 12, 7, 0.54),
        (7, 3, 12, 1, 0.27),
        (7, 4, 7, 7, 0.19),
        (8, 3, 12, 8, 0.27),
        (8, 3, 12, 4, 0.27),
        (8, 3, 12, 2, 0.27),
        (8, 4, 7, 4, 0.19),
    ]
)

# One bucket per patch size with its most common shape (fewer graphs to capture).
V13_SMALL: list[LeanBucket] = _buckets(
    [
        (1, 4, 12, 1, 1.0),
        (1, 10, 4, 1, 1.0),
        (2, 4, 12, 2, 1.0),
        (2, 10, 4, 2, 1.0),
        (3, 4, 12, 3, 1.0),
        (4, 4, 12, 4, 1.0),
        (4, 4, 12, 1, 1.0),
        (5, 4, 12, 5, 1.0),
        (6, 3, 12, 6, 1.0),
        (7, 3, 12, 7, 1.0),
        (8, 3, 12, 8, 1.0),
        (8, 4, 7, 4, 1.0),
    ]
)

# The eval geometry: 16x16 px windows, 12 monthly steps, patch sizes 1/2/4, location
# queries at pixel resolution (and at the token grid for ps 4).
EVAL16: list[LeanBucket] = _buckets(
    [
        (1, 16, 12, 1, 1.0),
        (2, 8, 12, 1, 1.0),
        (2, 8, 12, 2, 1.0),
        (4, 4, 12, 1, 1.0),
        (4, 4, 12, 4, 1.0),
    ]
)

# ``v13_like`` plus the two eval geometries it lacks, at reduced batch sizes: 16x16 px at
# patch size 1 (9,216 S1+S2+Landsat tokens per sample, encoder bound 3,072; ~22 ms per
# sample for ViT-B, ~20x a ``v13_like`` sample) and at patch size 2 with per-pixel
# location queries (16x16 px at ps 4 with per-pixel queries, ``ps4_g4_t12_q1``, is
# already in ``v13_like``). Each gets ~1% of the steps (``v13_like``'s weights sum to
# ~8): together ~0.6% of the samples and, ViT-B at 64/step, ~4-5% of the GPU time
# (``research/buckets.md``). The ``eval_late`` curriculum raises them to ~5% of the
# steps each late in training.
V13_LIKE_EVAL: list[LeanBucket] = [
    *(dataclasses.replace(b) for b in V13_LIKE),
    LeanBucket(1, 16, 12, 1, weight=0.08, batch_size=8),
    LeanBucket(2, 8, 12, 1, weight=0.08, batch_size=32),
]


def _eval_ps124(
    ps4_pixel_query: float, ps1_16px: float, ps2_16px: float
) -> list[LeanBucket]:
    """Patch sizes 1, 2 and 4 as ``v13_like`` draws them, plus the eval geometries.

    The weights are those of the eval-geometry buckets (``ps4_g4_t12_q1`` is
    ``v13_like``'s own bucket).
    """
    return [
        # ps1: v13_like's full-year 4x4 grid; its 10x10 x 4 t bucket (2x the mean step
        # cost) shares the few-timestep weight with a 6x6 x 6 t one.
        LeanBucket(1, 4, 12, 1, weight=0.52),
        LeanBucket(1, 6, 6, 1, weight=0.33),
        LeanBucket(1, 10, 4, 1, weight=0.15),
        # ps2: likewise (6x6 x 6 t with the large bucket's query size).
        LeanBucket(2, 4, 12, 1, weight=0.27),
        LeanBucket(2, 4, 12, 2, weight=0.27),
        LeanBucket(2, 6, 6, 2, weight=0.31),
        LeanBucket(2, 10, 4, 2, weight=0.15),
        # ps4: v13_like's three full-year query sizes; 7x7 x 7 t shares with 5x5 x 7 t.
        LeanBucket(4, 4, 12, 4, weight=0.24),
        LeanBucket(4, 4, 12, 2, weight=0.24),
        LeanBucket(4, 4, 12, 1, weight=ps4_pixel_query),
        LeanBucket(4, 5, 7, 4, weight=0.19),
        LeanBucket(4, 7, 7, 4, weight=0.10),
        # The 16x16 px eval geometries at ps1 and ps2, at reduced batch sizes.
        LeanBucket(1, 16, 12, 1, weight=ps1_16px, batch_size=8),
        LeanBucket(2, 8, 12, 1, weight=ps2_16px, batch_size=32),
    ]


# Only the eval patch sizes (1, 2, 4; one third of the other steps each), with
# ``v13_like``'s grids, timesteps and location-query sizes for them, except that each
# patch size's few-timestep, large-grid bucket (2x the mean step cost at ps 1-2) gives
# part of its weight to a medium grid with ~6 timesteps (6x6 x 6 t at ps 1-2, 5x5 x 7 t
# at ps4), so the mean step stays near ``v13_like``'s (~1.09x for ViT-B + Muon + the
# exact flags, ~0.90x its samples/s; ``research/buckets.md``). The eval geometries
# (16x16 px, 12 t, per-pixel queries: ps4 at the full batch, ps1 at 8/step, ps2 at
# 32/step) are ~10% of the steps.
EVAL_PS124: list[LeanBucket] = _eval_ps124(0.23, 0.04, 0.04)
# The same with ~25% of the steps on the eval geometries (~1.22x the mean step, ~0.74x
# the samples/s of ``v13_like``).
EVAL_PS124_HEAVY: list[LeanBucket] = _eval_ps124(0.45, 0.22, 0.27)

# Name of the compact crop set of larger crops (64x64 px, ``fr_c64``) that buckets over
# the main set's 32 px read (``LeanDataLoaderConfig.extra_sources``).
WIDE_SOURCE = "wide"

# ``v13_like`` plus ~12% of the steps at a larger spatial extent, read from the 64 px
# set: ps4 16x16 tokens (64 px; PASTIS / m-eurosat tile at the eval patch size) and 12x12
# (48 px), ps8 8x8 (64 px, the same extent at a quarter of the tokens). ``v13_like``
# never exceeds 32 px (8x8 tokens at ps4), so 64 px evals see out-of-distribution token
# counts and RoPE positions. Timesteps follow the v1.3 sampler's token budget on 128 px
# tiles (grid^2 x T <~ 512: g16 t2, g12 t4, g8 t8) and location queries its 512-query cap
# (q4; plus a q2 share at g16 with 1,024 queries). Each bucket takes a fraction of the
# global batch so its step costs about the ``v13_like`` mean (planned with a linear cost
# model fitted on the ViT-S 256/step bench, ``ms ~ 10 + 0.305 enc + 0.104 dec + 0.098
# queries``). Measured (lean ViT-S, Muon, exact flags, 256/step, 1 H100; W&B 822yc718):
# 12.7% of the steps wide, 113.6 ms/step (1.04x ``v13_like``'s 109.5) and 2,063
# samples/s (0.88x: the wide steps carry 64-128 samples), wide steps ~1.0-1.3x the mean
# step (g16 q4 ~1.0x, the others ~1.2-1.3x), +2.2 GiB reserved GPU memory.
V13_LIKE_WIDE: list[LeanBucket] = [
    *(dataclasses.replace(b) for b in V13_LIKE),
    LeanBucket(4, 16, 2, 4, weight=0.30, batch_fraction=0.25, source=WIDE_SOURCE),
    LeanBucket(4, 16, 2, 2, weight=0.20, batch_fraction=0.25, source=WIDE_SOURCE),
    LeanBucket(4, 12, 4, 4, weight=0.30, batch_fraction=0.375, source=WIDE_SOURCE),
    LeanBucket(8, 8, 8, 4, weight=0.15, batch_fraction=0.375, source=WIDE_SOURCE),
    LeanBucket(8, 8, 8, 8, weight=0.15, batch_fraction=0.5, source=WIDE_SOURCE),
]

# ``v13_like_wide`` with twice the weight on its 64 px set buckets (~22% of the steps
# wide instead of ~12%): catalog PASTIS (64x64 px tiles) gained 10-15 points from the
# 12% share (fr_ls15 vs fr_ls3/fr_ls5).
V13_LIKE_WIDE2: list[LeanBucket] = [
    *(dataclasses.replace(b) for b in V13_LIKE),
    *(
        dataclasses.replace(b, weight=2 * b.weight)
        for b in V13_LIKE_WIDE
        if b.source == WIDE_SOURCE
    ),
]
# ``v13_like_wide`` with four times the weight on its 64 px set buckets (~36% of the
# steps wide): does a larger 64 px share keep moving catalog PASTIS? Untimed.
V13_LIKE_WIDE4: list[LeanBucket] = [
    *(dataclasses.replace(b) for b in V13_LIKE),
    *(
        dataclasses.replace(b, weight=4 * b.weight)
        for b in V13_LIKE_WIDE
        if b.source == WIDE_SOURCE
    ),
]
# ``v13_like_wide`` plus 64 px buckets with more timesteps, toward the catalog PASTIS
# geometry (64x64 px, 12 months, ps4: 16x16 x 12 tokens per band set): g16 x 6 t at
# 1/8 of the batch and g16 x 12 t at 1/16, one location query per token. Untimed.
V13_LIKE_WIDE_T: list[LeanBucket] = [
    *(dataclasses.replace(b) for b in V13_LIKE_WIDE),
    LeanBucket(4, 16, 6, 4, weight=0.30, batch_fraction=0.125, source=WIDE_SOURCE),
    LeanBucket(4, 16, 12, 4, weight=0.30, batch_fraction=0.0625, source=WIDE_SOURCE),
]


def _with_all_sensors(
    base: list[LeanBucket], share: float, batch_fraction: float
) -> list[LeanBucket]:
    """``base`` plus ``all_sensors`` copies of ``v13_like``'s full-year eval-ps buckets.

    The copies are ``v13_like``'s 12-month buckets at the eval patch sizes 1, 2 and 4
    (4x4 tokens, every location-query size they have: ``ps4_g4_t12_q1`` is the 16x16 px
    eval geometry itself), in proportion to their weights, scaled so the copies are
    ``share`` of the steps, at ``batch_fraction`` of the global batch.
    """
    copies = [b for b in V13_LIKE if b.patch_size in (1, 2, 4) and b.timesteps == 12]
    total = sum(b.weight for b in base)
    scale = share / (1 - share) * total / sum(b.weight for b in copies)
    return [
        *(dataclasses.replace(b) for b in base),
        *(
            dataclasses.replace(
                b,
                weight=round(scale * b.weight, 6),
                batch_fraction=batch_fraction,
                all_sensors=True,
            )
            for b in copies
        ),
    ]


# ``v13_like_wide2`` plus full-sensor encode steps (``LeanBucket.all_sensors``): the
# default masking encodes ceil(3 x 0.5) = 2 of S2 / S1 / Landsat, so the encoder never
# sees the three together, yet 30 of the 32 eval configs (the 4 year-aligned PASTIS ones
# among them) feed all three. Copies of the six full-year ps1 / ps2 / ps4 buckets (4x4
# tokens, 12 months, all their query sizes) encode every sensor at half the months and
# decode every sensor at the other half, on ~20% of the steps at 0.6 of the batch
# (1.5x the encoder and 3x the S2/S1/Landsat decoder tokens per sample, so about the
# step cost of the full-batch originals; ~6% fewer samples per step on average).
V13_LIKE_WIDE2_ALL3: list[LeanBucket] = _with_all_sensors(V13_LIKE_WIDE2, 0.20, 0.6)
# The same copies on ~9% of the steps: a lighter dose.
V13_LIKE_WIDE2_ALL3L: list[LeanBucket] = _with_all_sensors(V13_LIKE_WIDE2, 0.09, 0.6)

BUCKET_PRESETS: dict[str, list[LeanBucket]] = {
    "v13_like": V13_LIKE,
    "v13_small": V13_SMALL,
    "eval16": EVAL16,
    "v13_like_eval": V13_LIKE_EVAL,
    "eval_ps124": EVAL_PS124,
    "eval_ps124_heavy": EVAL_PS124_HEAVY,
    "v13_like_wide": V13_LIKE_WIDE,
    "v13_like_wide2": V13_LIKE_WIDE2,
    "v13_like_wide4": V13_LIKE_WIDE4,
    "v13_like_wide_t": V13_LIKE_WIDE_T,
    "v13_like_wide2_all3": V13_LIKE_WIDE2_ALL3,
    "v13_like_wide2_all3l": V13_LIKE_WIDE2_ALL3L,
}


@dataclass(frozen=True)
class EncodableUnit:
    """One encode/decode band set of a modality (e.g. sentinel2_l2a band set 0)."""

    modality: str
    bandset: int
    multitemporal: bool


@dataclass(frozen=True)
class TokenBounds:
    """Static per-sample token bounds of a bucket under ``random_time_with_decode``.

    Attributes:
        encoder: Most ``ONLINE_ENCODER`` tokens a sample can have.
        decoder: Most ``DECODER`` tokens a sample can have.
        decoded_per_modality: Most ``DECODER`` tokens per modality (over its band sets).
        tokens_per_modality: All tokens of each modality (over its band sets).
        encoded_per_bandset: Most ``ONLINE_ENCODER`` tokens of any one band set of
            each encodable modality.
    """

    encoder: int
    decoder: int
    decoded_per_modality: dict[str, int]
    tokens_per_modality: dict[str, int]
    encoded_per_bandset: dict[str, int] = field(default_factory=dict)


def _f32_floor(n: int, ratio: float) -> int:
    """``int(n_tensor * ratio)`` as the masking code computes it (float32 product)."""
    return int(np.float32(n) * np.float32(ratio))


def _f32_ceil(n: int, ratio: float) -> int:
    """``ceil(n_tensor * ratio)`` as the masking code computes it (float32 product)."""
    return int(np.ceil(np.float32(n) * np.float32(ratio)))


def _round_up(n: int, multiple: int, cap: int) -> int:
    return min(cap, -(-n // multiple) * multiple) if n > 0 else 0


def _most_hidden_timesteps(t: int, encode_ratio: float) -> int:
    """Most timesteps a time-masked band set decodes: ``n_t - ceil(n_t * r)``, ``n_t <= t``.

    Over ``2 <= n_t <= t`` present timesteps (time masking needs two); 0 for ``t < 2``.
    """
    return max((nt - math.ceil(nt * encode_ratio) for nt in range(2, t + 1)), default=0)


def _most_decoded(
    encode_added: list[int], decode_total: list[int], encode_ratio: float
) -> int:
    """Most DECODER tokens of a sample over every band-set role assignment.

    ``n`` present band sets: ``ceil(n * encode_ratio)`` take the encode role (each
    then decodes ``encode_added[u]`` tokens at most), the others the decode role (each
    ``decode_total[u]``); absent band sets decode nothing. Exhaustive over the
    ``3^k`` assignments of ``k`` band sets (``k`` is a handful).
    """
    k = len(encode_added)
    if k > 10:
        raise ValueError(f"too many encodable band sets to enumerate ({k})")
    best = 0
    for roles in itertools.product((0, 1, 2), repeat=k):  # absent / encode / decode
        n_present = sum(r > 0 for r in roles)
        n_encode = sum(r == 1 for r in roles)
        if n_encode != (math.ceil(n_present * encode_ratio) if n_present else 0):
            continue
        total = sum(
            encode_added[u] if r == 1 else decode_total[u] if r == 2 else 0
            for u, r in enumerate(roles)
        )
        best = max(best, total)
    return best


def token_bounds(
    bucket: LeanBucket,
    encodable: list[EncodableUnit],
    decode_only: dict[str, tuple[int, int]],
    encode_ratio: float,
    decode_ratio: float,
    pad_multiple: int = 8,
    decode_unused: float = 0.0,
    decode_unused_kind: str = "both",
    map_decode_frac: float = 1.0,
) -> TokenBounds:
    """Upper bounds on a bucket's encoder and decoder tokens per sample.

    Mirrors :class:`~olmoearth_pretrain.train.masking.RandomTimeWithDecodeMaskingStrategy`:
    ``ceil(n * encode_ratio)`` of the ``n`` present band sets encode, the rest decode;
    a random-filled band set with ``N`` valid tokens gets ``int(N * ratio)`` of its role
    (one encoder token, whatever the role, when ``N == 1``); a time-masked one gets
    every valid token at ``ceil(n_t * encode_ratio)`` (encode) or the remaining (decode)
    of its ``n_t`` present timesteps; decode-only modalities decode every valid token.

    An ``all_sensors`` bucket (``t >= 2``) masks every sample with data at two or more
    timesteps with every band set at once: each multitemporal band set encodes at the
    ``ceil(n_t * encode_ratio)`` encoded timesteps and decodes at the others, each
    single-timestep one is random-filled in the encode role. Only its samples with data
    at one timestep follow the rules above, and those have at most ``grid^2`` valid
    tokens per band set, so the rules are applied at one timestep there. Its bounds
    (sequences, per band set and per modality) are the larger of the full-sensor ones
    and those.

    With ``decode_unused = f > 0`` (:meth:`~olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler.token_masks`),
    a band set also decodes ``floor(f * n)`` of its ``n`` eligible unused tokens:
    an encode-role one (``temporal`` / ``both``) at most its valid tokens at the
    ``n_t - ceil(n_t * encode_ratio)`` hidden timesteps (time mode) or the ``N -
    int(N * encode_ratio)`` its random fill leaves (``N >= 2`` valid tokens), a
    decode-role one (``cross`` / ``both``) at the ``ceil(n_t * encode_ratio)`` encoded
    timesteps or the ``N - int(N * decode_ratio)`` its fill leaves, on top of its own
    decoded tokens. Every count is non-decreasing in ``n_t`` and ``N``, so each band
    set's largest share per role is at full data; the decoder bound is the largest sum
    over the band-set role assignments, each band set's per-modality bound its larger
    role share (in an ``all_sensors`` bucket, at one timestep as above). Full-sensor
    samples leave no valid multitemporal token unused, but their single-timestep band
    sets (random-filled in the encode role) may decode their unused ones. With ``map_decode_frac = g < 1`` each decode-only modality
    decodes at most ``ceil(g * n)`` of its ``n`` tokens. With the defaults (``f = 0``,
    ``g = 1``) the bounds are exactly those without the options.

    Args:
        bucket: The bucket.
        encodable: The encode/decode band sets.
        decode_only: ``{modality: (timesteps, band sets)}`` of the decode-only
            modalities.
        encode_ratio: The masking strategy's encode ratio.
        decode_ratio: The masking strategy's decode ratio.
        pad_multiple: Round the sequence bounds up to a multiple of this (capped at
            the total token count).
        decode_unused: The masking's ``decode_unused`` fraction (0: off).
        decode_unused_kind: Its ``decode_unused_kind`` (``temporal``, ``cross`` or
            ``both``).
        map_decode_frac: The masking's ``map_decode_frac`` (1: off).
    """
    cells = bucket.grid * bucket.grid
    t = bucket.timesteps
    # A time-masked band set (two or more timesteps) encodes at most ``visible_t`` and
    # decodes at most ``hidden_t`` timesteps' tokens.
    time_masked = t >= 2
    visible_t = math.ceil(t * encode_ratio)
    hidden_t = _most_hidden_timesteps(t, encode_ratio)
    # Full-sensor bucket: only samples with data at one timestep follow the regular
    # rules (``t_regular``: the timesteps their band sets can hold data at).
    full_sensor = bucket.all_sensors and time_masked
    t_regular = 1 if full_sensor else t

    def unit_tokens(unit: EncodableUnit, steps: int = t) -> int:
        return cells * (steps if unit.multitemporal else 1)

    # Regular rules, per band set: most encoded tokens (encode role) and decoded
    # tokens (decode role).
    enc_u: list[int] = []
    dec_u: list[int] = []
    for unit in encodable:
        n = unit_tokens(unit, t_regular)
        enc = max(_f32_floor(n, encode_ratio), 1)
        dec = _f32_floor(n, decode_ratio) if n != 1 else 0
        if unit.multitemporal and t_regular >= 2:
            enc = max(enc, cells * visible_t)
            dec = max(dec, cells * hidden_t)
        enc_u.append(enc)
        dec_u.append(dec)
    # Full-sensor samples, per band set: a multitemporal one encodes at the visible
    # timesteps and decodes at the others; a single-timestep one is random-filled in
    # the encode role.
    full_enc_u: list[int] = []
    full_dec_u: list[int] = []
    if full_sensor:
        for unit in encodable:
            n = unit_tokens(unit)
            enc = max(_f32_floor(n, encode_ratio), 1)
            if unit.multitemporal:
                enc = max(enc, cells * visible_t)
            full_enc_u.append(enc)
            full_dec_u.append(cells * hidden_t if unit.multitemporal else 0)
    k = len(encodable)
    max_encode_roles = math.ceil(k * encode_ratio) if k else 0
    max_decode_roles = max(
        (n - math.ceil(n * encode_ratio) for n in range(k + 1)), default=0
    )
    encoder = sum(sorted(enc_u, reverse=True)[:max_encode_roles])
    if cells == 1:
        # A decode band set with a single valid token encodes it (masking quirk).
        encoder += max_decode_roles
    decoder = sum(sorted(dec_u, reverse=True)[:max_decode_roles])
    if full_sensor:
        # Every band set encodes, every multitemporal one decodes at the other
        # timesteps.
        encoder = max(encoder, sum(full_enc_u))
        decoder = max(decoder, sum(full_dec_u))

    if decode_unused > 0:
        if decode_unused_kind not in ("temporal", "cross", "both"):
            raise ValueError(f"unknown decode_unused_kind {decode_unused_kind!r}")
        temporal = decode_unused_kind in ("temporal", "both")
        cross = decode_unused_kind in ("cross", "both")

        def added(n: int, on: bool) -> int:
            return _f32_floor(n, decode_unused) if on and n > 0 else 0

        # Per band set: most tokens decoded in the encode role (the added temporal
        # ones) and in the decode role (its own plus the added cross ones).
        enc_added: list[int] = []
        dec_total: list[int] = []
        for unit in encodable:
            n = unit_tokens(unit, t_regular)
            rand_dec = _f32_floor(n, decode_ratio) if n != 1 else 0
            rand_hidden = n - _f32_floor(n, encode_ratio) if n != 1 else 0
            enc_add = added(rand_hidden, temporal)
            dec_all = rand_dec + added(n - rand_dec if n != 1 else 0, cross)
            if unit.multitemporal and t_regular >= 2:
                enc_add = max(enc_add, added(cells * hidden_t, temporal))
                dec_all = max(
                    dec_all, cells * hidden_t + added(cells * visible_t, cross)
                )
            enc_added.append(enc_add)
            dec_total.append(dec_all)
        decoder = _most_decoded(enc_added, dec_total, encode_ratio)
        dec_u = [max(e, d) for e, d in zip(enc_added, dec_total)]
        if full_sensor:
            # Full-sensor samples: every multitemporal band set decodes its hidden
            # timesteps (nothing is left unused); a single-timestep one is
            # random-filled in the encode role (its added tokens: enc_added).
            full_dec_u = [
                d if unit.multitemporal else e
                for unit, d, e in zip(encodable, full_dec_u, enc_added)
            ]
            decoder = max(decoder, sum(full_dec_u))

    if full_sensor:
        enc_u = [max(a, b) for a, b in zip(enc_u, full_enc_u)]
        dec_u = [max(a, b) for a, b in zip(dec_u, full_dec_u)]
    tokens_per_modality: dict[str, int] = {}
    decoded_per_modality: dict[str, int] = {}
    encoded_per_bandset: dict[str, int] = {}
    for unit, enc in zip(encodable, enc_u):
        encoded_per_bandset[unit.modality] = max(
            encoded_per_bandset.get(unit.modality, 0), min(enc, unit_tokens(unit))
        )
    for unit, dec in zip(encodable, dec_u):
        tokens_per_modality[unit.modality] = tokens_per_modality.get(
            unit.modality, 0
        ) + unit_tokens(unit)
        decoded_per_modality[unit.modality] = decoded_per_modality.get(
            unit.modality, 0
        ) + min(dec, unit_tokens(unit))
    for name, (timesteps, bandsets) in decode_only.items():
        n = cells * timesteps * bandsets
        tokens_per_modality[name] = n
        decoded = _f32_ceil(n, map_decode_frac) if map_decode_frac < 1 else n
        decoded_per_modality[name] = decoded
        decoder += decoded

    total = sum(tokens_per_modality.values())
    return TokenBounds(
        encoder=_round_up(encoder, pad_multiple, total),
        decoder=_round_up(decoder, pad_multiple, total),
        decoded_per_modality={
            name: _round_up(n, pad_multiple, tokens_per_modality[name])
            for name, n in decoded_per_modality.items()
        },
        tokens_per_modality=tokens_per_modality,
        encoded_per_bandset=encoded_per_bandset,
    )


def cap_location_queries(
    buckets: list[LeanBucket], max_queries: int | None
) -> list[LeanBucket]:
    """Coarsen per-pixel location queries so no bucket has more than ``max_queries``.

    A bucket over the cap gets the smallest location-query patch size that divides its
    patch size, is at least its current one and keeps it under the cap (the patch size
    itself, one query per token, if none does). Buckets that become identical are merged,
    their weights summed (buckets with different batch sizes, sources or masking are
    kept apart). None returns the buckets unchanged.
    """
    if max_queries is None:
        return list(buckets)
    merged: dict[
        tuple[tuple[int, int, int, int], int | None, float | None, str | None, bool],
        LeanBucket,
    ] = {}
    for bucket in buckets:
        q = bucket.query_patch_size
        if bucket.num_location_queries > max_queries:
            choices = [
                d
                for d in range(q, bucket.patch_size + 1)
                if bucket.patch_size % d == 0
                and (bucket.pixels // d) ** 2 <= max_queries
            ]
            q = choices[0] if choices else bucket.patch_size
        new = dataclasses.replace(bucket, location_query_patch_size=q)
        key = (
            new.key,
            new.batch_size,
            new.batch_fraction,
            new.source,
            new.all_sensors,
        )
        if key in merged:
            merged[key].weight += new.weight
        else:
            merged[key] = new
    return list(merged.values())
