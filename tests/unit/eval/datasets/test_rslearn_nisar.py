"""Tests for the NISAR eval inputs of the rslearn dataset wrapper.

Run C takes NISAR through the nisar_asc / nisar_desc slots, the one-slot model
through ``nisar``, which the loader merges per window and timestep from the
dataset's asc / desc inputs with pretraining's rule (``merge_nisar_passes``).
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rslearn.train.model_context import RasterImage

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataset import nisar_pass_choice
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.evals.datasets.rslearn_dataset import (
    RslearnToOlmoEarthDataset,
    nisar_window_seed,
)
from olmoearth_pretrain.evals.task_types import TaskType

S1 = Modality.SENTINEL1.name
ASC = Modality.NISAR_ASC.name
DESC = Modality.NISAR_DESC.name
NISAR = Modality.NISAR.name
SIZE = 4
NUM_T = 5
WINDOW = "default/EPSG:32610_10_1_2"
JAN1 = datetime(2026, 6, 1, tzinfo=UTC)


def build(input_modalities: list[str], **kwargs) -> RslearnToOlmoEarthDataset:  # type: ignore[no-untyped-def]
    """A transform-only wrapper whose normalization is the identity (raw dB out)."""
    ds = RslearnToOlmoEarthDataset(
        model_dataset=None,  # type: ignore[arg-type]
        input_modalities=input_modalities,
        target_task_type=TaskType.SEGMENTATION,
        **kwargs,
    )
    ds.normalizer_computed = SimpleNamespace(normalize=lambda modality, x: x)  # type: ignore[assignment]
    return ds


def sar(scale: float, present: list[bool], day: int) -> RasterImage:
    """A linear-backscatter (2, T, H, W) image: timestep t is (t + 1) * scale.

    Absent timesteps alternate between the two forms pretraining drops: all
    zeros (blank) and NaN.
    """
    image = torch.zeros(2, NUM_T, SIZE, SIZE)
    for t, ok in enumerate(present):
        if ok:
            image[:, t] = (t + 1) * scale
        elif t % 2:
            image[:, t, 0, 0] = float("nan")
    ranges = [
        (JAN1 + timedelta(days=30 * t + day), JAN1 + timedelta(days=30 * t + day))
        for t in range(NUM_T)
    ]
    return RasterImage(image=image, timestamps=ranges)


def target() -> dict:
    """A fully labeled segmentation target."""
    classes = torch.zeros(1, SIZE, SIZE, dtype=torch.long)
    return {
        "classes": SimpleNamespace(image=classes.numpy()),
        "valid": SimpleNamespace(image=torch.ones_like(classes).numpy()),
    }


def db(linear: float) -> float:
    """Linear backscatter to dB."""
    return float(10 * np.log10(linear))


ASC_PRESENT = [True, False, True, True, False]
DESC_PRESENT = [True, True, False, True, False]


def slot_mask(sample: MaskedOlmoEarthSample, modality: str) -> torch.Tensor:
    """The (T,) mask of a modality's first pixel and band set."""
    mask = getattr(sample, MaskedOlmoEarthSample.get_masked_modality_name(modality))
    return mask[0, 0, :, 0]


class TestOneSlotMerge:
    """The ``nisar`` input follows pretraining's per-timestep pass rule."""

    def test_each_timestep_takes_the_chosen_pass(self) -> None:
        """Present-in-one -> that pass; both -> the seeded choice; none -> MISSING."""
        ds = build([NISAR])
        inputs = {
            ASC: sar(1.0, ASC_PRESENT, day=3),
            DESC: sar(10.0, DESC_PRESENT, day=9),
        }
        sample, _ = ds._transform_sample(inputs, target(), window_key=WINDOW)
        take_desc = nisar_pass_choice(nisar_window_seed(WINDOW))
        nisar = getattr(sample, NISAR)
        mask = slot_mask(sample, NISAR)
        assert nisar.shape == (SIZE, SIZE, NUM_T, 2)
        for t in range(NUM_T):
            if not ASC_PRESENT[t] and not DESC_PRESENT[t]:
                assert mask[t] == MaskValue.MISSING.value
                continue
            desc = DESC_PRESENT[t] and (not ASC_PRESENT[t] or take_desc[t])
            expected = db((t + 1) * (10.0 if desc else 1.0))
            assert mask[t] == MaskValue.ONLINE_ENCODER.value
            torch.testing.assert_close(
                nisar[:, :, t], torch.full((SIZE, SIZE, 2), expected)
            )
            # The timestamp is the taken pass's acquisition date.
            day = 30 * t + (9 if desc else 3)
            assert sample.timestamps[t, 0].item() == (JAN1 + timedelta(days=day)).day
        assert not torch.isnan(nisar).any()

    def test_both_passes_get_picked_across_windows(self) -> None:
        """Over many windows, both-present timesteps take both passes."""
        ds = build([NISAR])
        both = [True] * NUM_T
        picks = []
        for i in range(40):
            inputs = {ASC: sar(1.0, both, 3), DESC: sar(10.0, both, 9)}
            sample, _ = ds._transform_sample(inputs, target(), window_key=f"g/w{i}")
            picks.append(getattr(sample, NISAR)[0, 0, :, 0] > 9.5)  # desc is >= 10 dB
        frac = torch.stack(picks).float().mean().item()
        assert 0.3 < frac < 0.7

    def test_choice_is_fixed_per_window(self) -> None:
        """Same window key -> same pass in every call (tiles, epochs, workers)."""
        ds = build([NISAR])
        both = [True] * NUM_T
        out = [
            getattr(
                ds._transform_sample(
                    {ASC: sar(1.0, both, 3), DESC: sar(10.0, both, 9)},
                    target(),
                    window_key=WINDOW,
                )[0],
                NISAR,
            )
            for _ in range(3)
        ]
        assert torch.equal(out[0], out[1]) and torch.equal(out[0], out[2])
        assert nisar_window_seed(WINDOW) == nisar_window_seed(WINDOW)
        assert nisar_window_seed(WINDOW) != nisar_window_seed("default/other")

    def test_single_pass_is_passed_through(self) -> None:
        """An asc-only window gives exactly what run C's nisar_asc slot gets."""
        inputs = {ASC: sar(1.0, ASC_PRESENT, 3)}
        merged, _ = build([NISAR])._transform_sample(
            inputs, target(), window_key=WINDOW
        )
        run_c, _ = build([ASC])._transform_sample(inputs, target(), window_key=WINDOW)
        assert torch.equal(getattr(merged, NISAR), getattr(run_c, ASC))
        assert torch.equal(slot_mask(merged, NISAR), slot_mask(run_c, ASC))
        assert torch.equal(merged.timestamps, run_c.timestamps)

    def test_no_pass_is_all_missing(self) -> None:
        """A window without NISAR feeds S1 only; nisar is all MISSING."""
        ds = build([NISAR, S1])
        inputs = {S1: sar(0.1, [True] * NUM_T, 1)}
        sample, _ = ds._transform_sample(inputs, target(), window_key=WINDOW)
        assert (slot_mask(sample, NISAR) == MaskValue.MISSING.value).all()
        assert (slot_mask(sample, S1) == MaskValue.ONLINE_ENCODER.value).all()

    def test_needs_window_key(self) -> None:
        """Without a window key the choice cannot be seeded."""
        inputs = {ASC: sar(1.0, ASC_PRESENT, 3)}
        with pytest.raises(ValueError, match="window key"):
            build([NISAR])._transform_sample(inputs, target())

    def test_pass_bands_must_match(self) -> None:
        """Passes declared with other bands cannot feed the nisar slot."""
        with pytest.raises(ValueError, match="nisar input needs"):
            build([NISAR], declared_bands={ASC: ["HVHV", "HHHH"]})


class TestSarMissing:
    """Run C's slots: NaN and blank timesteps become MISSING, as in pretraining."""

    def test_nan_and_blank_timesteps_are_missing(self) -> None:
        """Pass slots: absent timesteps MISSING and zeroed; present ones in dB."""
        ds = build([ASC, DESC])
        inputs = {ASC: sar(1.0, ASC_PRESENT, 3), DESC: sar(10.0, DESC_PRESENT, 9)}
        sample, _ = ds._transform_sample(inputs, target(), window_key=WINDOW)
        for modality, present, scale in (
            (ASC, ASC_PRESENT, 1.0),
            (DESC, DESC_PRESENT, 10.0),
        ):
            arr = getattr(sample, modality)
            mask = slot_mask(sample, modality)
            assert not torch.isnan(arr).any()
            for t, ok in enumerate(present):
                if ok:
                    assert mask[t] == MaskValue.ONLINE_ENCODER.value
                    assert arr[0, 0, t, 0].item() == pytest.approx(db((t + 1) * scale))
                else:
                    assert mask[t] == MaskValue.MISSING.value

    def test_nisar_bands_through_the_s1_slot(self) -> None:
        """*_as_s1 configs declare HHHH/HVHV for sentinel1: aliased, no scatter."""
        ds = build([S1], declared_bands={S1: ["HHHH", "HVHV"]})
        assert ds.band_scatter == {}


def test_window_size_allows_per_pixel_regression() -> None:
    """Cropping/tiling a dense regression target is allowed (canopy height)."""
    RslearnToOlmoEarthDataset(
        model_dataset=None,  # type: ignore[arg-type]
        input_modalities=[NISAR],
        target_task_type=TaskType.PER_PIXEL_REGRESSION,
        window_size=16,
    )
    with pytest.raises(ValueError, match="label_at_center_pixel"):
        RslearnToOlmoEarthDataset(
            model_dataset=None,  # type: ignore[arg-type]
            input_modalities=[NISAR],
            target_task_type=TaskType.PER_PIXEL_REGRESSION,
            label_at_center_pixel=True,
        )
