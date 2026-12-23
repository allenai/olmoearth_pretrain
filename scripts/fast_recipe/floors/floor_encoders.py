"""Untrained "floor" encoders for the fast-recipe 32-config final evals.

A floor answers: how much of a config's score do raw inputs give with no learning at all?
Each floor is a model that plugs into the final-eval harness exactly like a trained
recipe (``checkpoint_sweep_evals.py`` with ``OE_LOOP_EVAL_FROM_TRAIN_CONFIG=1``):

* ``model.encoder`` is a :class:`~olmoearth_pretrain.nn.flexi_vit.FlexiVitBase` subclass,
  so ``get_eval_wrapper`` picks ``OlmoEarthEvalWrapper``;
* it is called as ``encoder(sample, patch_size=p, fast_pass=..., location_query_patch_size=...)``
  and returns ``location_tokens`` ``[B, h, w, 768]`` (the "teacher", read by m-eurosat and
  the PASTIS catalog task) and ``student_location_tokens`` ``[B, h, w, 128]`` (read by
  the 30 year-aligned configs, whose proj64 twins read its first 64 dims);
* ``use_attention_pooler`` is True and ``attention_pooler`` is not None, or the 14
  location-query tasks would be skipped; ``supported_modality_names`` holds S2, S1 and
  Landsat; there is no ``patch_size`` attribute (it would override every task's).

The features are per pixel, so the grid is per pixel whatever the patch size: a task's
grid cell is ``location_query_patch_size`` (or ``patch_size`` without location queries)
pixels on a side, and a cell's features are the mean of its pixels'. Every config of the
32 uses 1-pixel cells, so for these floors the ps1, ps2 and ps4 configs of a dataset see
identical embeddings.

Kinds:

``raw``
    The normalized band values of every month: 12 calendar-month slots x 25 bands
    (S2 12, S1 2, Landsat 11) = 300 features per pixel. Values are centred on the
    pretraining mean (0.5 after the evals' 2-std normalization); a band missing in a month
    (``MaskValue.MISSING``, e.g. Landsat gaps) is 0, i.e. the mean. With 12 timesteps
    (the year-aligned datasets: one composite per calendar month) timestep t is slot t.
    Their timestamps are capture dates, which can fall in a neighbouring month (an
    "Aug 31" September composite), so they are not used for slotting. Other inputs are
    placed by their timestamps' calendar month (several in one month are averaged).
``stats``
    Per band, over the months it is observed: mean, std, min, max and the first two
    annual harmonics (cos/sin of 1 and 2 cycles per year at each timestep's time of
    year, placed like ``raw``'s slots, of the de-meaned series) = 8 x 25 = 200 features
    per pixel, centred like ``raw``.

The features are mapped to the two outputs by fixed Gaussian random projections (one
for the 128-d student, one for the 768-d teacher), seeded, scaled by ``gain / sqrt(n)``
so a coordinate's std is about ``gain`` times the features' RMS (~0.3 here). That keeps
the student well inside the int8 round trip's unclipped range (|x| < 0.99). A Gaussian
projection's first 64 columns are themselves a 64-d Gaussian projection, so the proj64
configs read a valid (smaller) random projection: no ordering is learned. kNN scores
by cosine similarity, which a random projection of centred features approximately
preserves (Johnson-Lindenstrauss), so the kNN configs measure cosine kNN on the raw
(or summarised) pixel time series.

The projections are persistent buffers: the floor's "checkpoint" (``weights.pth``,
written by ``write_floor_ckpt.py``) holds them, and the eval job loads it like any
checkpoint.
"""

import math
from dataclasses import dataclass

import torch
from olmo_core.config import Config
from torch import nn

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import FlexiVitBase

# Order of the bands in the feature vector: S2 (12), S1 (2), Landsat (11).
FLOOR_MODALITIES: tuple[str, ...] = (
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
)
N_BANDS = sum(len(Modality.get(m).band_order) for m in FLOOR_MODALITIES)  # 25
N_MONTHS = 12
# The evals' 2-std normalization maps the pretraining mean to 0.5.
CENTER = 0.5
# Normalized values this far from the mean (8 pretraining stds per unit) are junk
# (nodata fill values); clamp them so one pixel cannot dominate a cosine.
CLAMP = 3.0
STATS = ("mean", "std", "min", "max", "cos1", "sin1", "cos2", "sin2")
KINDS = {"raw": N_MONTHS * N_BANDS, "stats": len(STATS) * N_BANDS}


def _band_valid(mask: torch.Tensor, modality: str, num_bands: int) -> torch.Tensor:
    """Per-band validity ``[B, H, W, T, C]`` from a per-band or per-band-set mask."""
    observed = mask != MaskValue.MISSING.value
    if observed.shape[-1] == num_bands:
        return observed
    spec = Modality.get(modality)
    if observed.shape[-1] != spec.num_band_sets:
        raise ValueError(
            f"{modality} mask has {observed.shape[-1]} channels; expected {num_bands} "
            f"bands or {spec.num_band_sets} band sets"
        )
    band_set_of = [
        next(i for i, bs in enumerate(spec.band_sets) if band in bs.bands)
        for band in spec.band_order
    ]
    index = torch.tensor(band_set_of, device=mask.device)
    return observed.index_select(-1, index)


def centred_bands(
    x: MaskedOlmoEarthSample,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """All 25 floor bands of a sample, centred, with their validity.

    Returns ``values`` and ``valid`` ``[B, H, W, T, 25]`` (``values`` is 0 where not
    valid) and ``(B, H, W)``. A modality the sample does not carry is all-invalid.
    """
    present = [
        m for m in FLOOR_MODALITIES if getattr(x, m, None) is not None
    ]  # at least one
    if not present:
        raise ValueError(f"sample has none of {FLOOR_MODALITIES}")
    ref = getattr(x, present[0])
    b, h, w, t = ref.shape[:4]
    values, valids = [], []
    for m in FLOOR_MODALITIES:
        nb = len(Modality.get(m).band_order)
        data = getattr(x, m, None)
        if data is None:
            values.append(ref.new_zeros((b, h, w, t, nb), dtype=torch.float32))
            valids.append(
                torch.zeros((b, h, w, t, nb), dtype=torch.bool, device=ref.device)
            )
            continue
        if data.shape[:4] != (b, h, w, t):
            raise ValueError(
                f"{m} is {tuple(data.shape)}; floors need every modality on one "
                f"[B, H, W, T] grid like {present[0]}'s {(b, h, w, t)}"
            )
        mask = getattr(x, MaskedOlmoEarthSample.get_masked_modality_name(m))
        valid = _band_valid(mask, m, nb) & torch.isfinite(data)
        v = (data.float() - CENTER).clamp(-CLAMP, CLAMP)
        values.append(torch.where(valid, v, torch.zeros_like(v)))
        valids.append(valid)
    return torch.cat(values, dim=-1), torch.cat(valids, dim=-1), b, h, w


def month_phase(timestamps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Calendar slot (0-11, long) and fraction of the year of each timestep ``[B, T]``.

    ``timestamps`` is ``[B, T, 3]`` = (day, zero-indexed month, year). With 12 timesteps
    (year-aligned monthly composites) timestep t is month t, at mid-month; otherwise
    the timestamp's month and day place it.
    """
    b, t = timestamps.shape[:2]
    if t == N_MONTHS:
        month = torch.arange(N_MONTHS, device=timestamps.device).expand(b, t)
        return month, (month.float() + 0.5) / N_MONTHS
    day = timestamps[..., 0].float()
    month = timestamps[..., 1].long().clamp(0, N_MONTHS - 1)
    phase = (month.float() + (day.clamp(1, 31) - 1) / 31.0) / N_MONTHS
    return month, phase


def raw_features(x: MaskedOlmoEarthSample) -> torch.Tensor:
    """``[B, H, W, 300]``: each calendar month's value of each band (0 if unobserved)."""
    v, valid, b, h, w = centred_bands(x)
    t = v.shape[3]
    month, _ = month_phase(x.timestamps[:, :t])
    slots = torch.nn.functional.one_hot(month, N_MONTHS).float()  # [B, T, 12]
    total = torch.einsum("bhwtc,btk->bhwkc", v, slots)
    count = torch.einsum("bhwtc,btk->bhwkc", valid.float(), slots)
    monthly = total / count.clamp(min=1.0)
    return monthly.reshape(b, h, w, N_MONTHS * N_BANDS)


def stats_features(x: MaskedOlmoEarthSample) -> torch.Tensor:
    """``[B, H, W, 200]``: per band mean, std, min, max and 2 annual harmonics."""
    v, valid, b, h, w = centred_bands(x)
    t = v.shape[3]
    _, phase = month_phase(x.timestamps[:, :t])
    vf = valid.float()
    n = vf.sum(dim=3)  # [B, H, W, C]
    n1 = n.clamp(min=1.0)
    mean = v.sum(dim=3) / n1
    dev = torch.where(valid, v - mean.unsqueeze(3), torch.zeros_like(v))
    std = (dev.pow(2).sum(dim=3) / n1).sqrt()
    big = torch.finfo(v.dtype).max
    vmin = torch.where(valid, v, torch.full_like(v, big)).amin(dim=3)
    vmax = torch.where(valid, v, torch.full_like(v, -big)).amax(dim=3)
    seen = n > 0
    vmin = torch.where(seen, vmin, torch.zeros_like(vmin))
    vmax = torch.where(seen, vmax, torch.zeros_like(vmax))
    feats = [mean, std, vmin, vmax]
    for k in (1, 2):
        angle = 2 * math.pi * k * phase  # [B, T]
        for basis in (torch.cos(angle), torch.sin(angle)):
            coef = torch.einsum("bhwtc,bt->bhwc", dev, basis) * (2.0 / n1)
            feats.append(coef)
    return torch.stack(feats, dim=-1).reshape(b, h, w, len(STATS) * N_BANDS)


FEATURES = {"raw": raw_features, "stats": stats_features}


class FloorEncoder(FlexiVitBase):
    """Fixed per-pixel features + fixed random projections; no transformer, no training."""

    def __init__(
        self,
        kind: str,
        student_dim: int = 128,
        teacher_dim: int = 768,
        seed: int = 0,
        gain: float = 1.0,
    ) -> None:
        """Build the projections from ``seed``; see the module docstring."""
        # FlexiVitBase only for the eval wrapper's isinstance check: skip its __init__
        # (blocks, encodings), which a floor does not have.
        nn.Module.__init__(self)
        if kind not in KINDS:
            raise ValueError(f"unknown floor kind {kind!r}; one of {sorted(KINDS)}")
        self.kind = kind
        self.supported_modality_names = list(FLOOR_MODALITIES)
        self.supported_modalities = [Modality.get(m) for m in FLOOR_MODALITIES]
        self.use_attention_pooler = True
        # Not None: the evaluator runs location-query tasks only if the encoder has a
        # pooler. Floors serve any query grid directly (see forward).
        self.attention_pooler = nn.Identity()
        self.min_patch_size = 1
        self.max_patch_size = 8
        n_in = KINDS[kind]
        g = torch.Generator().manual_seed(seed)
        scale = gain / math.sqrt(n_in)
        self.register_buffer(
            "student_proj", torch.randn(n_in, student_dim, generator=g) * scale
        )
        self.register_buffer(
            "teacher_proj", torch.randn(n_in, teacher_dim, generator=g) * scale
        )

    @property
    def device(self) -> torch.device:
        """The projections' device (the eval wrapper asks; a floor has no parameters)."""
        return self.student_proj.device

    def forward(  # type: ignore[override]
        self,
        x: MaskedOlmoEarthSample,
        patch_size: int,
        fast_pass: bool = False,
        location_query_patch_size: int | None = None,
        **_: object,
    ) -> dict[str, torch.Tensor]:
        """Per-pixel features pooled to the task's grid, projected to 768 and 128 dims."""
        cell = location_query_patch_size or patch_size
        with torch.autocast(device_type=self.device.type, enabled=False):
            feats = FEATURES[self.kind](x)  # [B, H, W, F] float32
            b, h, w, f = feats.shape
            if h % cell or w % cell:
                raise ValueError(f"{h}x{w} input does not tile into {cell}-pixel cells")
            if cell > 1:
                feats = feats.reshape(b, h // cell, cell, w // cell, cell, f).mean(
                    dim=(2, 4)
                )
            return {
                "location_tokens": feats @ self.teacher_proj,
                "student_location_tokens": feats @ self.student_proj,
            }


class FloorModel(nn.Module):
    """The top-level model the eval job builds: just ``.encoder``."""

    supports_multiple_modalities_at_once = True

    def __init__(self, encoder: FloorEncoder) -> None:
        """Wrap the encoder."""
        super().__init__()
        self.encoder = encoder


@dataclass
class FloorModelConfig(Config):
    """Config of a :class:`FloorModel` (what a floor module's build_model_config returns)."""

    kind: str = "raw"
    student_dim: int = 128
    teacher_dim: int = 768
    seed: int = 0
    gain: float = 1.0

    def build(self) -> FloorModel:
        """Build the floor (deterministic: the projections come from ``seed``)."""
        return FloorModel(
            FloorEncoder(
                self.kind,
                student_dim=self.student_dim,
                teacher_dim=self.teacher_dim,
                seed=self.seed,
                gain=self.gain,
            )
        )
