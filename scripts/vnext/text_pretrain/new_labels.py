"""Paths of the family-B E6 label products (piper-text-work session, familyb/new_labels/INVENTORY.md and NOTES.md).

NEW_H5PY_DIR: four dense label products picked by a pre-declared rule (INVENTORY.md section 0), as an OlmoEarth H5
dataset of 128 x 128 px windows at 10 m (S2 L2A + S1 dB, 12 x 30-day mosaics of the product's label year, the GEA
build's sources and conversion path): LANDFIRE 2023 EVT (CONUS), NALCMS 2020 (Canada + Mexico), NMD2023 (Sweden) and
DEA Land Cover 2024 level 4 (Australia). text_label channel 0 is the product's legend name at every pixel (dense, like
the bank), so the loader needs neither pad_to nor point_label_crop.
VOCAB_GEMMA_GEA_NEW: familyb/gea_labels/vocab_gemma_gea (4,116 names) plus the 941 new E6 legend names
(google/embeddinggemma-300m, prompt "document"); old ids and vectors unchanged; held names and held synonyms never added.
NEW_FILTER_TEXT_HELDX: written samples whose location is "train" in the clean split, with at least one labelled
pixel, and whose 128 px footprint is more than 1 km from every core-6 / HLS / Flanders cover-crop held-out sample,
every FINAL test-set sample, every downstream benchmark test footprint, every TerraMesh tile and every clean-split
text-eval window (familyb/new_labels/scripts/filters.py; re-run it when the final set changes).
"""

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig

_DIR = "/weka/dfive-default/agent/favyen/2026-12-23-favyen-piper-text-work/familyb/new_labels"
NEW_H5PY_DIR = f"{_DIR}/h5/24133"
NEW_FILTER_TEXT_HELDX = f"{NEW_H5PY_DIR}/idx_text_usable_heldx.npy"
VOCAB_GEMMA_GEA_NEW = f"{_DIR}/vocab_gemma_gea_new"


def with_new_labels(
    config: OlmoEarthConcatDatasetConfig,
    vocab_dir: str = VOCAB_GEMMA_GEA_NEW,
    filter_idx_file: str = NEW_FILTER_TEXT_HELDX,
) -> OlmoEarthConcatDatasetConfig:
    """Every dataset on ``vocab_dir``, plus the E6 windows as one more dataset.

    Apply after heldout_exclusion.with_heldout_exclusion (which raises on unknown H5 dirs): the E6 filter file is
    already held-out (and final-set) excluded. The E6 dataset copies the first dataset's training modalities and
    text holdout.
    """
    first = config.dataset_configs[0]
    for dataset in config.dataset_configs:
        if dataset.label_vocab_dir is not None:
            dataset.label_vocab_dir = vocab_dir
    config.dataset_configs.append(
        OlmoEarthDatasetConfig(
            h5py_dir=NEW_H5PY_DIR,
            training_modalities=list(first.training_modalities),
            label_vocab_dir=vocab_dir,
            text_holdout_spec=first.text_holdout_spec,
            filter_idx_file=filter_idx_file,
        )
    )
    return config
