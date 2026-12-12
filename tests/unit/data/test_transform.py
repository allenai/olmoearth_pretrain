"""Unit tests for the batch transforms."""

import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.data.transform import Mixup
from olmoearth_pretrain.datatypes import OlmoEarthSample


def test_mixup_keeps_missing_values() -> None:
    """A value missing in either mixed sample is still missing after mixup."""
    b, h, w, t = 3, 4, 4, 2
    sentinel1 = torch.ones(b, h, w, t, 2)
    sentinel1[0, :, :, 0] = MISSING_VALUE
    batch = OlmoEarthSample(
        sentinel1=sentinel1, timestamps=torch.zeros(b, t, 3, dtype=torch.long)
    )

    mixed = Mixup(alpha=1.3).apply(batch).sentinel1
    assert mixed is not None

    # Sample i is mixed with sample i + 1, so sample 0's missing timestep reaches
    # sample 0 and sample 2.
    assert (mixed[0, :, :, 0] == MISSING_VALUE).all()
    assert (mixed[2, :, :, 0] == MISSING_VALUE).all()
    present = torch.ones(b, h, w, t, dtype=torch.bool)
    present[0, :, :, 0] = False
    present[2, :, :, 0] = False
    torch.testing.assert_close(mixed[present], torch.ones_like(mixed[present]))
