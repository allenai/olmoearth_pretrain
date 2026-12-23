"""Tests for the rich OSM-tag label store."""

import json
from pathlib import Path

import h5py
import numpy as np
from upath import UPath

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.data.dataset import GetItemArgs, OlmoEarthDataset
from olmoearth_pretrain.data.osm_labels import (
    OsmLabelStore,
    merge_osm_labels,
    replaceable_ids,
)
from olmoearth_pretrain.data.text_labels import (
    CHANNELS,
    LAND_COVER,
    OSM_CHANNEL,
    OSM_NAMES,
    LabelVocabulary,
    layer_label_names,
)
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5py

NONE = 65535


def _store(path: Path, h5py_dir: Path, labels: np.ndarray, names: list[str]) -> None:
    path.mkdir()
    np.save(path / "labels.npy", labels)
    json.dump(names, open(path / "names.json", "w"))
    json.dump({"h5py_dir": str(h5py_dir), "none": NONE}, open(path / "meta.json", "w"))


def test_merge_replaces_areas_but_keeps_point_objects() -> None:
    """Store categories fill missing pixels and replace broad 30-class areas only."""
    vocab = LabelVocabulary([*layer_label_names(), "brewery", "vineyard"])
    raster = np.full((2, 3, 1, CHANNELS), MISSING_VALUE, dtype=np.float32)
    raster[0, 1, 0, OSM_CHANNEL] = vocab.id("leisure area")
    raster[1, 0, 0, OSM_CHANNEL] = vocab.id("wind turbine")
    raster[0, 2, 0, OSM_CHANNEL] = vocab.id("building")
    rich = np.array([[0, 0, 0], [0, NONE, NONE]], dtype=np.uint16)
    table = np.full(NONE + 1, MISSING_VALUE, np.float32)
    table[0] = vocab.id("brewery")
    merged = merge_osm_labels(raster, rich, table, replaceable_ids(vocab))
    assert merged is not None
    osm = merged[..., 0, OSM_CHANNEL]
    assert osm[0, 0] == vocab.id("brewery")
    assert osm[0, 1] == vocab.id("brewery")
    assert osm[1, 0] == vocab.id("wind turbine")
    assert osm[1, 1] == MISSING_VALUE
    assert (
        merge_osm_labels(
            None, np.full((2, 2), NONE, np.uint16), table, replaceable_ids(vocab)
        )
        is None
    )


def test_dataset_merges_store_into_osm_channel(tmp_path: Path) -> None:
    """The dataset reads the store by H5 sample index; names the vocab lacks are skipped."""
    vocab_dir = tmp_path / "vocab"
    vocab = LabelVocabulary([*layer_label_names(), "vineyard"])
    vocab.save(str(vocab_dir))
    h5py_dir = tmp_path / "h5"
    h5py_dir.mkdir()
    for index in range(2):
        with h5py.File(
            h5py_dir / ConvertToH5py.sample_file_pattern.format(index=index), "w"
        ) as f:
            f["sentinel2_l2a"] = np.ones((8, 8, 2, 12), dtype=np.uint16)
            f["worldcover"] = np.full((8, 8, 1, 1), 40, dtype=np.uint8)
            osm = np.zeros((8, 8, 1, len(OSM_NAMES)), dtype=np.uint8)
            osm[:, :4, 0, OSM_NAMES.index("leisure area")] = 1
            f["openstreetmap_raster"] = osm
            f["timestamps"] = np.array([[1, 0, 2020], [1, 1, 2020]])
    labels = np.full((2, 8, 8), NONE, np.uint16)
    labels[1, :2] = 0  # vineyard in rows 0-1 of sample 1
    labels[1, 6:] = 1  # a name the vocabulary lacks
    store_dir = tmp_path / "store"
    _store(store_dir, h5py_dir, labels, ["vineyard", "held out thing"])
    assert len(OsmLabelStore(str(store_dir))) == 2
    dataset = OlmoEarthDataset(
        h5py_dir=UPath(h5py_dir),
        training_modalities=[
            "sentinel2_l2a",
            "worldcover",
            "openstreetmap_raster",
            "text_label",
        ],
        dtype=np.float32,
        normalize=False,
        label_vocab_dir=str(vocab_dir),
        osm_label_dir=str(store_dir),
    )
    args = GetItemArgs(idx=0, patch_size=1, sampled_hw_p=8, token_budget=10_000)
    _, plain = dataset[args]
    _, rich = dataset[args._replace(idx=1)]
    assert plain.text_label is not None and rich.text_label is not None
    leisure, vineyard = vocab.id("leisure area"), vocab.id("vineyard")
    assert (plain.text_label[:, :4, 0, OSM_CHANNEL] == leisure).all()
    assert (rich.text_label[:2, :, 0, OSM_CHANNEL] == vineyard).all()
    assert (rich.text_label[2:, :4, 0, OSM_CHANNEL] == leisure).all()
    assert (rich.text_label[6:, 4:, 0, OSM_CHANNEL] == MISSING_VALUE).all()
    assert (rich.text_label[..., 0, LAND_COVER] == vocab.id("cropland")).all()
