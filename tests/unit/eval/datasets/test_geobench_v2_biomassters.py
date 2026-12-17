"""GeoBench-2 BioMassters: month selection and absent-timestep fill."""

import pandas as pd
import torch

from olmoearth_pretrain.datatypes import (
    MaskedOlmoEarthSample,
    MaskValue,
    OlmoEarthSample,
)
from olmoearth_pretrain.evals.datasets.geobench_v2_dataset import (
    _mask_absent_timesteps,
)
from olmoearth_pretrain.evals.datasets.geobench_v2_loaders import BioMasstersDataset


def _row(s2_months: list[str]) -> pd.DataFrame:
    s1 = ["September", "October", "November", "December", "January", "February"]
    s1 += ["March", "April", "May", "June", "July", "August"]
    return pd.DataFrame(
        {
            "modality": ["S1"] * len(s1) + ["S2"] * len(s2_months),
            "month": s1 + s2_months,
        }
    )


def test_months_follow_the_first_seven_s2_images() -> None:
    """S2 gaps in Sep-Mar are skipped, as GEO-Bench-2 takes the first 7 S2 images."""
    row = _row(["September", "October", "February", "March", "April", "May", "June"])
    assert BioMasstersDataset._months_with_s2(row) == [9, 10, 2, 3, 4, 5, 6]


def test_too_few_s2_images_pads_with_earliest_months() -> None:
    """With five S2 images, the two earliest other months are added, in order."""
    row = _row(["April", "May", "June", "July", "August"])
    assert BioMasstersDataset._months_with_s2(row) == [9, 10, 4, 5, 6, 7, 8]


def test_absent_timesteps_are_missing_and_zero() -> None:
    """Absent months get MaskValue.MISSING and a 0 value, not the normalized fill."""
    s2 = torch.full((2, 2, 3, 12), 0.14)
    masked = MaskedOlmoEarthSample.from_olmoearthsample(
        OlmoEarthSample(
            sentinel2_l2a=s2, timestamps=torch.zeros(3, 3, dtype=torch.long)
        )
    )
    out = _mask_absent_timesteps(
        masked, {"s2_present": torch.tensor([True, False, True])}
    )
    assert out.sentinel2_l2a is not None and out.sentinel2_l2a_mask is not None
    assert torch.all(out.sentinel2_l2a[:, :, 1] == 0)
    assert torch.all(out.sentinel2_l2a[:, :, [0, 2]] == 0.14)
    assert torch.all(out.sentinel2_l2a_mask[:, :, 1] == MaskValue.MISSING.value)
