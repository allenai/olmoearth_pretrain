"""Paths of the family-B OSM-tag label build (piper-text-work session, familyb/osm_labels_NOTES.md).

OSM_LABEL_DIR: OsmLabelStore for the v1.2 osm_sampling windows (ClipEarth's OSM categories per pixel, categories naming
clean-split held-out classes left out). VOCAB_QWEN8 / VOCAB_GEMMA: the text-pretrain label vocabulary (3,067 names) plus
the 330 new OSM names, old ids and vectors unchanged, embedded with Qwen3-Embedding-8B ("query") / EmbeddingGemma-300m
("document").
VOCAB_QWEN8_DESC: VOCAB_QWEN8's names in the same order (same ids), each vector the unit mix
0.5 * name + 0.5 * mean of its Gemini visual descriptions (Qwen3-Embedding-8B, "query"); names without descriptions keep
the name vector (familyb/osm_labels/vocab_qwen8_desc/meta.json).
"""

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig

_DIR = "/weka/dfive-default/agent/favyen/2026-12-23-favyen-piper-text-work/familyb"
OSM_LABEL_DIR = f"{_DIR}/osm_labels/store"
VOCAB_QWEN8 = f"{_DIR}/osm_labels/vocab_qwen8"
VOCAB_GEMMA = f"{_DIR}/osm_labels/vocab_gemma"
VOCAB_QWEN8_DESC = f"{_DIR}/osm_labels/vocab_qwen8_desc"
QWEN8_NO_CAPTIONS = f"{_DIR}/qwen8/no_captions"
QWEN8_DIM = 4096
PRETRAIN_H5PY_DIR = (
    "/weka/dfive-default/helios/dataset/osm_sampling/h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_gse_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_worldpop_"
    "wri_canopy_height_map/1138828"
)


def with_osm_labels(
    config: OlmoEarthConcatDatasetConfig, vocab_dir: str, store_dir: str = OSM_LABEL_DIR
) -> OlmoEarthConcatDatasetConfig:
    """Every dataset on ``vocab_dir``; the pretraining windows also read the OSM label store."""
    (pretrain,) = [
        d for d in config.dataset_configs if d.h5py_dir.rstrip("/") == PRETRAIN_H5PY_DIR
    ]
    pretrain.osm_label_dir = store_dir
    for dataset in config.dataset_configs:
        if dataset.label_vocab_dir is not None:
            dataset.label_vocab_dir = vocab_dir
    return config
