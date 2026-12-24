"""Paths of the family-B GEA-17 point-label build (piper-text-work session, familyb/gea_labels/NOTES.md).

GEA_H5PY_DIR: joer's unified GEA v6n points (the joe-combined-ft per-class-capped subset, 51 datasets) as an
OlmoEarth H5 dataset: one 63x63 px window per point-year (S2 L2A + S1 dB, 12 x 30-day mosaics of the label's
calendar year), text_label = family A's GEA-17 category names on the centre 3x3 block. Windows near benchmark test
locations (GeoBench-2, PASTIS, PASTIS-R, PLANTEUR, Dynamic World test, TerraMesh tiles) are not in it.
VOCAB_QWEN8_GEA / VOCAB_GEMMA_GEA: the OSM-tag vocabularies (3,397 names) plus the 719 new GEA legend names, old ids
and vectors unchanged (held and generic names never added). Filter files (filter_idx_file) choose the samples:
idx_text_usable (614,633 samples with a label that survives the clean split's holdout and is not a synonym of a
held name) and idx_text_usable_public (also without the internal-only datasets gea-efg, gea-maldives, mozambique, mozambique-crops, nandi, baleares-seagrass; 563,147).
"""

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig

_DIR = "/weka/dfive-default/agent/favyen/2026-12-23-favyen-piper-text-work/familyb/gea_labels"
GEA_H5PY_DIR = f"{_DIR}/h5/788573"
GEA_FILTER_TEXT = f"{GEA_H5PY_DIR}/idx_text_usable.npy"
GEA_FILTER_TEXT_PUBLIC = f"{GEA_H5PY_DIR}/idx_text_usable_public.npy"
VOCAB_QWEN8_GEA = f"{_DIR}/vocab_qwen8_gea"
VOCAB_GEMMA_GEA = f"{_DIR}/vocab_gemma_gea"
# Windows are 63 px; the loader's crops reach tile_size (128), so pad (mirrored) to it at load time.
GEA_PAD_TO = 128


def with_gea_labels(
    config: OlmoEarthConcatDatasetConfig,
    vocab_dir: str,
    filter_idx_file: str | None = GEA_FILTER_TEXT,
    pad_to: int = GEA_PAD_TO,
) -> OlmoEarthConcatDatasetConfig:
    """Every dataset on ``vocab_dir``, plus the GEA point windows as one more dataset.

    The GEA dataset copies the first dataset's training modalities and text holdout, and loads with
    point_label_crop: crops hold the labelled point at a token centre and the label covers that token.
    """
    first = config.dataset_configs[0]
    for dataset in config.dataset_configs:
        if dataset.label_vocab_dir is not None:
            dataset.label_vocab_dir = vocab_dir
    config.dataset_configs.append(
        OlmoEarthDatasetConfig(
            h5py_dir=GEA_H5PY_DIR,
            training_modalities=list(first.training_modalities),
            label_vocab_dir=vocab_dir,
            text_holdout_spec=first.text_holdout_spec,
            filter_idx_file=filter_idx_file,
            pad_to=pad_to,
            point_label_crop=True,
        )
    )
    return config
