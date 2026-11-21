"""Tests for the text_emb raster."""

import numpy as np

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.data.text_embedding import TextEmbeddingTable


def test_raster_one_label_per_pixel_consistent_channel() -> None:
    """Each pixel takes its first present channel in one per-sample order; unlabelled pixels are missing."""
    table = TextEmbeddingTable(np.eye(4, dtype=np.float32))
    labels = np.full((2, 2, 1, 4), MISSING_VALUE, np.float32)
    labels[0, 0, 0, :2] = [1, 2]
    labels[0, 1, 0, 1] = 3
    labels[1, 0, 0, 0] = 0
    out = table.raster(labels, np.random.default_rng(0))
    assert out is not None and out.shape == (2, 2, 1, 4)
    assert (out[1, 1] == MISSING_VALUE).all()
    np.testing.assert_array_equal(out[0, 1, 0], np.eye(4)[3])
    np.testing.assert_array_equal(out[1, 0, 0], np.eye(4)[0])
    assert out[0, 0, 0].tolist() in (np.eye(4)[1].tolist(), np.eye(4)[2].tolist())


def test_raster_none_without_labels() -> None:
    """No labelled pixel gives no raster."""
    table = TextEmbeddingTable(np.eye(4, dtype=np.float32))
    labels = np.full((2, 2, 1, 4), MISSING_VALUE, np.float32)
    assert table.raster(labels, np.random.default_rng(0)) is None
