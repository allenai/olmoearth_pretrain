"""Distill TESSERA v2 per-pixel embeddings into the student (arm HC-D2T).

A frozen TESSERA v2 student_large (``evals/models/tessera``; 128-d per pixel from the
pixel's own S2 + S1 time series) is run online, in the train step, on the same UNMASKED
pixel window the fine-patch teacher sees (``fine_patch_distill.crop_pixel_window``).
A training-only head on the student's per-cell tokens regresses it
(``nn/pixel_distill_head.py``).

TESSERA expects raw S2 L2A DN in its own band order, S1 in its integer units and a
day of year per capture; the train step has normalized bands and the 30-day period
starts. So here the bands are un-normalized (the dataset's normalization inverted),
S1 dB is converted as ``clip((2 dB + 50) * 200, 0, 32767)`` (0 = missing) and the day
of year is taken at the period start + 15 days. There is no cloud mask in the
pretraining data: every present capture is fed as valid (measured against TESSERA on
a full year of captures with a cloud mask: cosine ~.96 with all 12 monthly captures;
see the ft-efficient session's pretrain/README.md, 'Arms HC-D2 / HC-D2T / HC12-D2T').
"""

import datetime
import logging

import numpy as np
import torch
from torch import Tensor

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality, ModalitySpec
from olmoearth_pretrain.data.normalize import Normalizer, Strategy
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.train.fine_patch_distill import fine_patch_distill_loss

logger = logging.getLogger(__name__)

# OlmoEarth S2 L2A band order -> TESSERA's [B04 B02 B03 B08 B8A B05 B06 B07 B11 B12].
S2_TO_TESSERA = [2, 0, 1, 3, 7, 4, 5, 6, 8, 9]
# TESSERA's day of year for a 30-day period: its start + this many days.
PERIOD_CENTER_DAYS = 15
TESSERA_DIM = 128


def normalization_range(modality: ModalitySpec) -> tuple[np.ndarray, np.ndarray]:
    """Per-band ``(min, max - min)`` of the dataset's normalization of ``modality``.

    Mirrors ``OlmoEarthDataset.normalize_image``: computed statistics first
    (``mean -/+ std_multiplier * std``), predefined min / max otherwise.
    """
    try:
        normalizer = Normalizer(Strategy.COMPUTED)
        values = normalizer.norm_config[modality.name]
        mean = np.array([values[b]["mean"] for b in modality.band_order])
        std = np.array([values[b]["std"] for b in modality.band_order])
        low = mean - normalizer.std_multiplier * std
        high = mean + normalizer.std_multiplier * std
    except Exception:
        values = Normalizer(Strategy.PREDEFINED).norm_config[modality.name]
        low = np.array([values[b]["min"] for b in modality.band_order])
        high = np.array([values[b]["max"] for b in modality.band_order])
    return low.astype(np.float64), (high - low).astype(np.float64)


def period_doys(timestamps: np.ndarray) -> np.ndarray:
    """``[n, T, 3]`` (day, month - 1, year) period starts -> ``[n, T]`` day of year."""
    out = np.ones(timestamps.shape[:2], dtype=np.int64)
    for i in range(timestamps.shape[0]):
        for t in range(timestamps.shape[1]):
            day, month0, year = (int(v) for v in timestamps[i, t])
            try:
                date = datetime.date(year, month0 + 1, day)
            except ValueError:
                continue
            date += datetime.timedelta(days=PERIOD_CENTER_DAYS)
            out[i, t] = date.timetuple().tm_yday
    return out


class TesseraTeacher:
    """Frozen TESSERA v2 on un-normalized window crops (not an ``nn.Module`` child)."""

    def __init__(self, checkpoint: str, device: torch.device | None) -> None:
        """Load the checkpoint (eval mode, no grads)."""
        from olmoearth_pretrain.evals.models.tessera.tessera_v2_model import (
            load_model,
        )

        self.device = device if device is not None else torch.device("cpu")
        self.model = load_model(checkpoint, self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.s2_low, self.s2_range = normalization_range(Modality.SENTINEL2_L2A)
        self.s1_low, self.s1_range = normalization_range(Modality.SENTINEL1)

    @staticmethod
    def _present(sample: MaskedOlmoEarthSample, name: str) -> Tensor | None:
        """``[n, W, W, T]`` bool: the capture is present at the pixel (or None)."""
        value = getattr(sample, name)
        if value is None:
            return None
        mask = getattr(sample, sample.get_masked_modality_name(name))
        present = (mask != MaskValue.MISSING.value).any(dim=-1)
        return present & (value != MISSING_VALUE).all(dim=-1) & value.isfinite().all(-1)

    def inputs(self, crop: MaskedOlmoEarthSample) -> dict[str, np.ndarray] | None:
        """TESSERA's per-pixel inputs for a window crop (None without Sentinel-2).

        Returns ``encode_pixels`` keyword arrays over the ``n * W * W`` pixels, plus
        ``shape`` ``(n, W, W)``.
        """
        s2_present = self._present(crop, Modality.SENTINEL2_L2A.name)
        if s2_present is None:
            return None
        n, height, width, steps = s2_present.shape
        pixels = n * height * width
        doys = period_doys(crop.timestamps.cpu().numpy())  # [n, T]
        doys = np.repeat(doys, height * width, axis=0)  # [n * W * W, T]

        s2 = crop.sentinel2_l2a.double().cpu().numpy() * self.s2_range + self.s2_low
        s2 = np.rint(s2[..., S2_TO_TESSERA]).reshape(pixels, steps, 10)
        s2_valid = s2_present.cpu().numpy().reshape(pixels, steps)
        s2_valid &= (s2 > 0).any(-1)
        out = {
            "s2_bands": np.where(s2_valid[..., None], s2, 0.0).astype(np.float32),
            "s2_doys": doys,
            "s2_masks": s2_valid,
            "shape": np.array([n, height, width]),
        }
        s1_present = self._present(crop, Modality.SENTINEL1.name)
        if s1_present is not None:
            db = crop.sentinel1.double().cpu().numpy() * self.s1_range + self.s1_low
            units = np.clip((2.0 * db + 50.0) * 200.0, 0, 32767)
            units = units.astype(np.int16).astype(np.float32)
            s1_valid = s1_present.cpu().numpy()[..., None]
            out["s1_asc_bands"] = np.where(s1_valid, units, 0.0).reshape(
                pixels, steps, 2
            )
            out["s1_asc_doys"] = doys
        return out

    @torch.no_grad()
    def __call__(
        self, crop: MaskedOlmoEarthSample, min_s2_captures: int = 1
    ) -> tuple[Tensor, Tensor] | None:
        """TESSERA embeddings ``[n, W, W, 128]`` and their validity ``[n, W, W]``.

        A pixel is valid with at least ``min_s2_captures`` present Sentinel-2
        captures. None if the crop has no Sentinel-2.
        """
        from olmoearth_pretrain.evals.models.tessera.tessera_v2_infer import (
            encode_pixels,
        )

        inputs = self.inputs(crop)
        if inputs is None:
            return None
        n, height, width = (int(v) for v in inputs.pop("shape"))
        valid = inputs["s2_masks"].sum(axis=1) >= max(min_s2_captures, 1)
        with torch.autocast(self.device.type, enabled=False):
            emb = encode_pixels(
                self.model, batch_pixels=16384, device=self.device, **inputs
            )
        # Pixels with no observation at all are never written by encode_pixels.
        emb[~valid] = 0.0
        targets = torch.from_numpy(emb).to(self.device)
        return (
            targets.view(n, height, width, -1),
            torch.from_numpy(valid).to(self.device).view(n, height, width),
        )


def tessera_distill_loss(
    student: Tensor, teacher: Tensor, valid: Tensor
) -> tuple[Tensor, Tensor]:
    """``fine_patch_distill_loss`` over the valid pixels (zero loss if none)."""
    if not bool(valid.any()):
        zero = student.sum() * 0.0
        return zero, zero.detach()
    return fine_patch_distill_loss(student[valid], teacher[valid])
