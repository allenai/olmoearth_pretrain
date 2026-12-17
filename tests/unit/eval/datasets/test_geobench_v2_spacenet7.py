"""GeoBench-2 SpaceNet7: the 4th channel is an alpha mask, not NIR."""

import torch

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.evals.datasets.geobench_v2_dataset import (
    Slug,
    _sample_to_olmoearth,
)


def test_spacenet7_alpha_channel_not_mapped_to_b08() -> None:
    """RGB land on B04/B03/B02; the alpha channel must not fill B08."""
    image = torch.stack(
        [torch.full((4, 4), v) for v in (10.0, 20.0, 30.0, 255.0)]
    )  # red, green, blue, alpha
    sample = _sample_to_olmoearth(
        {"image": image},
        {"s2": ["red", "green", "blue", "nir"]},
        Slug.SPACENET7,
    )
    s2 = sample.sentinel2_l2a
    assert s2 is not None
    order = list(Modality.SENTINEL2_L2A.band_order)
    assert torch.all(s2[..., order.index("B08")] == 0)
    assert torch.all(s2[..., order.index("B04")] > 0)
    assert torch.all(s2[..., order.index("B02")] > s2[..., order.index("B04")])
