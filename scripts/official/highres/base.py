"""v1.2 base + the highres / highres_nir modalities on osm_sampling + highres chips.

Data (built in /weka/dfive-default/agent/favyen/2026-12-01-favyen-s2-timeseries-vlm-captioning,
README there):

* set A: 500K random osm_sampling 128x128 samples without naip_10 (filter_idx_file),
  highres listed as absent (not filled, not charged to the token budget);
* set B: ~500K highres chips from ~20 sources at 0.625 m/pixel, as 64x64 and 32x32
  (10 m) samples, each with up to 3 highres images within the sample's 12 months plus
  the v1.3 modalities (S2, S1, Landsat monthly; WorldCover, SRTM, OSM, CDL,
  WorldCereal, WRI canopy height).

The three sets are concatenated (sampled in proportion to their sizes) and every
global batch comes from one of them (batch_per_sub_dataset), so each batch uses its
set's tile size. Everything else is the v1.2 recipe.

Highres tokens are embedded from a fixed 32x32 input whatever the patch size
(Modality.HIGHRES.token_pixels): native 0.625 m at patch size 2, averaged down at
larger patch sizes, interpolated up at patch size 1.

Note for DDP variants (base_faster.py style): highres embeddings get no gradient on
set A batches, which needs find_unused_parameters; the FSDP default here is fine.
"""

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v1_2"))

from base import build_common_components as _base_build_common_components  # noqa: E402
from base import build_dataloader_config as _base_build_dataloader_config  # noqa: E402
from base import (  # noqa: E402
    build_model_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
)

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import (  # noqa: E402
    CommonComponents,
    SubCmd,
    main,
)

logger = logging.getLogger(__name__)

HIGHRES_MODALITIES = [Modality.HIGHRES.name, Modality.HIGHRES_NIR.name]

OSM_SAMPLING_H5_DIR = (
    "/weka/dfive-default/helios/dataset/osm_sampling/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_glo30_gse_landsat_meta_canopy_height_naip_10_open_buildings_"
    "openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_viirs_worldcereal_worldcover_"
    "worldpop_wri_canopy_height_map/1138828"
)
OSM_SAMPLING_FILTER = (
    "/weka/dfive-default/favyen/highres_pretrain/set_a/osm_sampling_no_naip_500k.npy"
)
# h5py_data_w_missing_timesteps_zstd_3_<size>_x_1/<modalities>/<N> under this root.
HIGHRES_H5_ROOT = os.environ.get(
    "HIGHRES_H5_ROOT", "/weka/dfive-default/favyen/highres_pretrain/h5_full"
)
HIGHRES_SIZES = [64, 32]


def _highres_h5_dir(size: int) -> str:
    """The <modalities>/<N> directory of the highres H5s at one chip size."""
    parent = Path(HIGHRES_H5_ROOT) / f"h5py_data_w_missing_timesteps_zstd_3_{size}_x_1"
    dirs = [d for d in parent.glob("*/*") if d.name.isdigit()]
    if len(dirs) != 1:
        raise ValueError(f"expected one <modalities>/<N> dir under {parent}: {dirs}")
    return str(dirs[0])


def build_common_components(
    script: str, cmd: SubCmd, run_name: str, cluster: str, overrides: list[str]
) -> CommonComponents:
    """v1.2 components with highres and highres_nir added to the training modalities."""
    config = _base_build_common_components(script, cmd, run_name, cluster, overrides)
    config.training_modalities = config.training_modalities + HIGHRES_MODALITIES
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """Set A (osm_sampling, no highres) + the 64 and 32 highres chip sets."""
    configs = [
        OlmoEarthDatasetConfig(
            h5py_dir=OSM_SAMPLING_H5_DIR,
            training_modalities=common.training_modalities,
            filter_idx_file=OSM_SAMPLING_FILTER,
            tile_size=128,
            absent_modalities=HIGHRES_MODALITIES,
        )
    ]
    for size in HIGHRES_SIZES:
        configs.append(
            OlmoEarthDatasetConfig(
                h5py_dir=_highres_h5_dir(size),
                training_modalities=common.training_modalities,
                tile_size=size,
            )
        )
    return OlmoEarthConcatDatasetConfig(dataset_configs=configs)


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """v1.2 loader drawing each global batch from one sub-dataset."""
    config = _base_build_dataloader_config(common)
    config.batch_per_sub_dataset = True
    return config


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
