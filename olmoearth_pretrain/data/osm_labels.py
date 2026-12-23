"""Rich OSM-tag labels for pretraining windows: ClipEarth's OSM categories per pixel.

The pretraining H5 files carry a 30-class ``openstreetmap_raster`` (mostly point objects,
buildings and roads). An OsmLabelStore adds, per H5 sample, the ClipEarth OSM category of
each pixel (461 categories from tag rules such as ``crop=rice`` or ``industrial=brewery``;
the smallest area wins a pixel). Categories that name a held-out text class are never in a
store. The dataset merges it into the text_label OSM channel: a store category replaces
missing pixels and the broad 30-class areas (leisure areas, aerodromes, parking, ...), while
buildings, roads and point objects (wind turbines, storage tanks, towers, ...) keep their
pixels.

Store (written by familyb/osm_rasterize.py in the piper-text-work session):
``labels.npy`` uint16 [num_samples, 128, 128] category ids (``meta["none"]`` = no area),
``names.json`` category names, ``meta.json`` (``h5py_dir``, ``none``, ...).
"""

from __future__ import annotations

import json
import os

import numpy as np

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.data.text_labels import (
    CHANNELS,
    OSM_CHANNEL,
    LabelVocabulary,
)

# 30-class openstreetmap_raster names a store category may overwrite: broad areas the rich
# categories describe better. Buildings, roads and point objects (wind turbines, storage
# tanks, towers, ...) are smaller than the areas around them and keep their pixels, as the
# smallest area wins inside the store too.
OSM_REPLACEABLE = (
    "leisure area",
    "aerodrome",
    "airstrip",
    "parking",
    "power plant",
    "river",
    "runway",
    "taxiway",
    "industrial works",
)


class OsmLabelStore:
    """Per-sample OSM category rasters, memory-mapped so dataloader workers share them."""

    def __init__(self, path: str):
        """Open a store directory."""
        self.path = path
        self.meta = json.load(open(os.path.join(path, "meta.json")))
        self.names: list[str] = json.load(open(os.path.join(path, "names.json")))
        self.none = int(self.meta["none"])
        self._labels: np.ndarray | None = None

    def _open(self) -> np.ndarray:
        # Opened on first use so each worker maps the file itself.
        if self._labels is None:
            self._labels = np.load(os.path.join(self.path, "labels.npy"), mmap_mode="r")
        return self._labels

    def __getstate__(self) -> dict:
        """Pickle without the memory map."""
        return {**self.__dict__, "_labels": None}

    def __len__(self) -> int:
        """The number of H5 samples the store covers."""
        return int(self._open().shape[0])

    def get(self, index: int) -> np.ndarray:
        """[128, 128] uint16 category ids of H5 sample ``index``."""
        return np.asarray(self._open()[index])

    def id_table(self, vocab: LabelVocabulary) -> np.ndarray:
        """Float32 lookup from store category id to label id.

        ``none`` and names the vocabulary lacks map to MISSING_VALUE.
        """
        table = np.full(max(self.none, len(self.names)) + 1, MISSING_VALUE, np.float32)
        for i, name in enumerate(self.names):
            label = vocab.id(name)
            if label is not None:
                table[i] = label
        return table


def replaceable_ids(vocab: LabelVocabulary) -> np.ndarray:
    """Label ids of the OSM_REPLACEABLE names in ``vocab``."""
    ids = [vocab.id(n) for n in OSM_REPLACEABLE]
    return np.array(sorted(i for i in ids if i is not None), dtype=np.float32)


def merge_osm_labels(
    raster: np.ndarray | None,
    rich: np.ndarray,
    table: np.ndarray,
    replaceable: np.ndarray,
) -> np.ndarray | None:
    """text_label raster with the store's categories merged into the OSM channel.

    Args:
        raster: [H, W, 1, CHANNELS] label ids from LabelVocabulary.layer_raster, or None.
        rich: [H, W] store category ids for the same window.
        table: OsmLabelStore.id_table for the vocabulary.
        replaceable: replaceable_ids for the vocabulary.

    Returns:
        The merged raster, or None if neither gives a label.
    """
    ids = table[rich]
    present = ids != MISSING_VALUE
    if not present.any():
        return raster
    if raster is None:
        raster = np.full((*rich.shape, 1, CHANNELS), MISSING_VALUE, dtype=np.float32)
    if raster.shape[:2] != rich.shape:
        raise ValueError(
            f"OSM label store raster {rich.shape} does not match {raster.shape[:2]}"
        )
    old = raster[..., 0, OSM_CHANNEL]
    take = present & ((old == MISSING_VALUE) | np.isin(old, replaceable))
    raster[..., 0, OSM_CHANNEL] = np.where(take, ids, old)
    return raster
