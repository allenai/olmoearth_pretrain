r"""FT-first efficient model, run O: arm M plus per-pixel open-set supervision.

Everything of arm M (``rc_pixsup.py``: the released v1.3 recipe, random patch size 1-8,
4096 location queries, arm A's trainer with all 20k checkpoints kept) plus:

* Data: osm_sampling (M's H5, SSL only) concatenated with the open-set label bank H5
  (1,448,494 samples), whose label layers ``open_set`` / ``open_set_regression`` /
  ``open_set_change_boundary`` are loaded too (missing-filled for osm_sampling). The
  open-set half is filtered to ``OPEN_SET_FILTER_IDX_FILE``: the AEF-clean keep-list of
  the earlier ``open_set_osm_aef_clean`` arm minus every sample whose footprint
  intersects a val/test window of the 8 FT suite tasks
  (``select_ft_clean_indices.py``). Concatenation with natural (``sample``)
  balancing, as ``open_set_osm_aef_clean``.
* The label layers are never encoded: the model and train module are built with the
  imagery-only modality list, the labels are decode-only in both masking configs (so
  they are outside the token budget), and ``token_exit_cfg`` is imagery-only.
* Change samples (copied with ``data/change_boundary.py``): the temporal crop and the
  time masking keep at least one pre- and one post-change timestep encoded; samples
  whose pre or post side was still not encoded are not supervised.
* Head (``nn/open_set_pixel_head.py``): on the location tokens M's supervision heads
  read, at the drawn location-query patch size, per-pixel 256-d embeddings (the
  per-cell path of ``SupervisionHead``), one shared canonical class matrix scored on up
  to 256 class-balanced labeled pixels per sample, masked-softmax CE with the target's
  exclusions at -inf, plus the regression-layer MSE (embeddings computed only at the
  drawn pixels); per-sample averages, total weight
  0.1 (``SUP_LOSS_WEIGHT`` of ``open_set_base.py``; seg / reg weights 1.0).
* Schedule: 667,200 steps (M's 300 epochs of osm_sampling at batch 512), fixed in
  steps because the concatenated dataset is ~2.2x larger.

Copied from ``favyen/20260712-open-set`` (``open_set_base.py`` +
``open_set_aef_clean/open_set_osm_aef_clean.py``): the label modalities and their
decode-only / imagery-only wiring, the osm + open-set concatenation and its balancing,
the AEF-clean filter, the 0.1 loss weight and 1.0 seg / reg weights, the regression
target mapping, the change-sample rule. New: per-pixel embeddings instead of
majority-voted register cells, a single canonical softmax with exclusions instead of
per-dataset softmaxes, residual classes removed, the FT-suite filter.

The canonical classes / exclusions are the LABELS agent's curated files, frozen under
``FROZEN_LABELS_DIR`` with pinned sha256; ``CANONICAL_CLASSES_PATH = None`` selects the
placeholder mapping (smoke only).

Usage (from the repo root; the H5 cache dirs are set here, one per sub-dataset, because
the concatenated dataset config has no top-level ``cache_dir``)::

    python scripts/official/ft_efficient/rc_pixsup_openset.py launch \
        ft_eff_O_rc_pixsup_openset ai2/jupiter --launch.num_gpus=8 ...
"""

import dataclasses
import hashlib
import os
import sys
from pathlib import Path

# The placeholder smoke OOMed at step 131 with ~7.5 GiB reserved-but-unallocated
# (fragmentation from variable batch shapes); as distill_ps2.py (arm F). Set before CUDA
# initializes in each rank; the launcher also propagates it to the Beaker job.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1_3"))

from olmo_core.train.common import Duration  # noqa: E402
from rc_pixsup import (
    build_dataloader_config as _m_build_dataloader_config,  # noqa: E402
)
from rc_pixsup import build_model_config as _m_build_model_config  # noqa: E402
from rc_pixsup import (  # noqa: E402
    build_train_module_config as _m_build_train_module_config,
)
from rc_ps8 import build_common_components as _m_build_common_components  # noqa: E402
from rc_ps8 import build_dataset_config as _m_build_dataset_config  # noqa: E402
from rc_ps8 import build_trainer_config as _m_build_trainer_config  # noqa: E402
from rc_ps8 import build_visualize_config  # noqa: E402
from v1_2.base import ONLY_DECODE_MODALITIES  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import (  # noqa: E402
    CommonComponents,
    SubCmd,
    main,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.nn.open_set_pixel_head import (  # noqa: E402
    DEFAULT_CLASS_MAPPING,
    REPO_ROOT,
    OpenSetPixelHeadConfig,
)
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

LABEL_MODALITIES = [
    Modality.OPEN_SET.name,
    Modality.OPEN_SET_REGRESSION.name,
    Modality.OPEN_SET_CHANGE_BOUNDARY.name,
]
OPEN_SET_H5_DIR = (
    "/weka/dfive-default/helios/dataset/open_set_dataset/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_1/"
    "cdl_landsat_open_set_open_set_change_boundary_open_set_regression_"
    "openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_"
    "wri_canopy_height_map/1448494"
)
# AEF-clean allsplits keep-list minus the FT suite val/test footprints (11,979 samples
# dropped; per-task counts in the adjacent _report.csv). See select_ft_clean_indices.py.
OPEN_SET_FILTER_IDX_FILE = (
    "/weka/dfive-default/agent/favyen/2026-12-05-favyen-ft-efficient-model/"
    "open_set/filters/open_set_ft_clean_1448494.npy"
)
# One cache dir per sub-dataset: both H5 builds name their files sample_<idx>.h5, so a
# shared dir would mix the two datasets' samples.
H5_CACHE_DIR = "/tmp/olmoearth_h5_cache"
OSM_CACHE_DIR = f"{H5_CACHE_DIR}/osm_sampling_1138828"
OPEN_SET_CACHE_DIR = f"{H5_CACHE_DIR}/open_set_1448494"
# Both caches need ~11.1 TB (osm 5.5 + open-set keep-list 5.6) of the ~12 TB free on the
# jupiter/ceres /tmp NVMe; stop caching at 500 GB free and read the rest from WEKA.
CACHE_MIN_FREE_GB = 500.0
NUM_STEPS = 667_200

SUP_LOSS_WEIGHT = 0.1
PIXEL_EMBEDDING_DIM = 256
MAX_PIXELS_PER_SAMPLE = 256
# Curated canonical classes / exclusions from the LABELS agent (open_set/labels/, READY
# 2026-12-09T04:35Z: 2814 canonical classes, 103 residual classes removed, 52% of pairs
# excluded), frozen copies with pinned sha256 (exclusions.json is 71 MB, too big for git).
# Set both paths to None for the placeholder mapping (smoke tests only).
FROZEN_LABELS_DIR = (
    "/weka/dfive-default/agent/favyen/2026-12-05-favyen-ft-efficient-model/"
    "open_set/frozen_labels"
)
CANONICAL_CLASSES_PATH: str | None = f"{FROZEN_LABELS_DIR}/canonical_classes.json"
CANONICAL_CLASSES_SHA256 = (
    "6dea78bef08982e38be396acea3a014330aed1190cac82c7fe94b24b436177a2"
)
EXCLUSIONS_PATH: str | None = f"{FROZEN_LABELS_DIR}/exclusions.json"
EXCLUSIONS_SHA256 = "c40aceeccd7695528921ea8dd3921ba11b639fac4a6ffceb2dc73b79a664083e"


def _sha256(path: str | None) -> str | None:
    if path is None:
        return None
    return hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest()


def build_common_components(
    script: str, cmd: SubCmd, run_name: str, cluster: str, overrides: list[str]
) -> CommonComponents:
    """M's common components with the label layers added to the dataset load list."""
    config = _m_build_common_components(script, cmd, run_name, cluster, overrides)
    config.training_modalities = list(config.training_modalities) + LABEL_MODALITIES
    return config


def _imagery_common(common: CommonComponents) -> CommonComponents:
    """``common`` without the label layers (model / train module never tokenize them)."""
    return dataclasses.replace(
        common,
        training_modalities=[
            m for m in common.training_modalities if m not in LABEL_MODALITIES
        ],
    )


def _only_decode() -> list[str]:
    return list(ONLY_DECODE_MODALITIES) + LABEL_MODALITIES


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """M's model (imagery-only) plus the per-pixel open-set head."""
    config = _m_build_model_config(_imagery_common(common))
    config.open_set_head_config = OpenSetPixelHeadConfig(
        pixel_embedding_dim=PIXEL_EMBEDDING_DIM,
        max_pixels_per_sample=MAX_PIXELS_PER_SAMPLE,
        loss_weight=SUP_LOSS_WEIGHT,
        class_mapping_path=DEFAULT_CLASS_MAPPING,
        class_mapping_sha256=_sha256(DEFAULT_CLASS_MAPPING),
        canonical_classes_path=CANONICAL_CLASSES_PATH,
        canonical_classes_sha256=(
            CANONICAL_CLASSES_SHA256 if CANONICAL_CLASSES_PATH else None
        ),
        exclusions_path=EXCLUSIONS_PATH,
        exclusions_sha256=EXCLUSIONS_SHA256 if EXCLUSIONS_PATH else None,
    )
    return config


# On top of M's chunk rule (location queries), O also chunks the forward of rank
# batches with token grids over 12 x 12: at 1 GPU with every modality and label present,
# O's unchunked 16 x 16 grids peak at 64-66 GiB even at 256-1024 queries/sample, at
# both 64 and 128 px crops (M: 45-49 GiB), and 20-26 GiB when chunked. Both rules
# together chunk ~20% of rank batches.
MAX_FORWARD_SPATIAL_TOKENS = 64 * 12 * 12


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """M's train module (imagery-only), labels decode-only, imagery-only token exits."""
    imagery = _imagery_common(common)
    config = _m_build_train_module_config(imagery)
    config.max_forward_spatial_tokens = MAX_FORWARD_SPATIAL_TOKENS
    config.token_exit_cfg = {m: 0 for m in imagery.training_modalities}
    config.masking_config.strategy_config["only_decode_modalities"] = _only_decode()
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """M's dataloader; labels decode-only (so outside the encoder token budget)."""
    config = _m_build_dataloader_config(common)
    config.masking_config.strategy_config["only_decode_modalities"] = _only_decode()
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """osm_sampling (M's H5) + the FT-clean open-set H5, each cached in its own NVMe dir."""
    osm = _m_build_dataset_config(common)
    osm.cache_dir = OSM_CACHE_DIR
    osm.cache_min_free_gb = CACHE_MIN_FREE_GB
    open_set = OlmoEarthDatasetConfig(
        h5py_dir=OPEN_SET_H5_DIR,
        training_modalities=common.training_modalities,
        cache_dir=OPEN_SET_CACHE_DIR,
        cache_min_free_gb=CACHE_MIN_FREE_GB,
        filter_idx_file=OPEN_SET_FILTER_IDX_FILE,
    )
    return OlmoEarthConcatDatasetConfig(dataset_configs=[osm, open_set])


def build_trainer_config(common: CommonComponents):
    """M's trainer (arm A's, all 20k checkpoints kept), fixed at 667,200 steps."""
    trainer_config = _m_build_trainer_config(common)
    trainer_config.max_duration = Duration.steps(NUM_STEPS)
    return trainer_config


if __name__ == "__main__":
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )
