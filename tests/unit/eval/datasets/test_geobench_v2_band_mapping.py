"""Non-S2 GeoBench v2 bands must land in the S2 slot of the same name."""

import pytest
import torch

from olmoearth_pretrain.evals.datasets.geobench_v2_dataset import (
    _S2_ORDER,
    _sample_to_olmoearth,
)
from olmoearth_pretrain.evals.datasets.geobench_v2_loaders import SLUG_TO_DATASET


def _tagged(num_bands: int) -> torch.Tensor:
    """(C, 2, 2) image whose channel i is filled with the value i + 1."""
    return torch.arange(1, num_bands + 1, dtype=torch.float32)[:, None, None].expand(
        num_bands, 2, 2
    )


def _slot_sources(sample: dict, slug: str, scale: float) -> dict[str, int]:
    """Map each filled S2 slot to the 0-based source channel it came from."""
    band_order = SLUG_TO_DATASET[slug].band_order
    s2 = _sample_to_olmoearth(sample, band_order, slug).sentinel2_l2a
    assert s2 is not None
    out = {}
    for i, band in enumerate(_S2_ORDER):
        value = s2[0, 0, 0, i].item()
        if value:
            out[band] = round(value / scale) - 1
    return out


def test_flair2_bands_map_by_name() -> None:
    """Red, green, blue, nir go to B04, B03, B02, B08; elevation is dropped."""
    sample = {"image": _tagged(5)}
    got = _slot_sources(sample, "flair2", scale=10000.0 / 255.0)
    assert got == {"B04": 0, "B03": 1, "B02": 2, "B08": 3}


@pytest.mark.parametrize("pan_value", [0.0, 7.0])
def test_spacenet2_bands_map_by_name(pan_value: float) -> None:
    """WorldView coastal/blue/green/red/nir1 go to B01-B04, B08; the rest is dropped."""
    sample = {
        "image_worldview": _tagged(8),
        "image_pan": torch.full((1, 2, 2), pan_value),
    }
    got = _slot_sources(sample, "spacenet2", scale=10000.0 / 2047.0)
    assert got == {"B01": 0, "B02": 1, "B03": 2, "B04": 4, "B08": 6}
