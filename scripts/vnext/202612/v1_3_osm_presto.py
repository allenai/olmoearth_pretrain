"""OlmoEarth v1.3 trained on more data: osm_sampling + presto.

The model, sampler, train module and in-loop evals are the released v1.3 recipe
(``scripts/official/v1_3/base.py``). Only the data changes. The v1.3 osm_sampling H5
(1,138,828 samples) is concatenated with the presto H5 (469,728 samples, the same
format and exactly the nine v1.3 training modalities), 1,608,556 samples in all.

The run length is pinned to the release run's 667,200 steps (300 epochs of
osm_sampling at global batch 512), so the cosine LR schedule matches the release
step for step. The v1.2 trainer's ``Duration.epochs(300)`` would stretch it to
~942k steps on the larger dataset. That is ~212 epochs of the combined data.

Two throughput options the release run did not have, neither of which changes the
model:

* ``local_cache_dir``: each sample H5 is copied to the node's local disk on first
  read, and later epochs read the local copy (best effort; it falls back to WEKA when
  the disk is low). The two H5s total ~6.9 TiB, against ~9.3 TiB free in /tmp on
  jupiter nodes.
* ``shared_batch_shapes``: every data-parallel rank draws the same batch shape (patch
  size, grid, timesteps, location-query size) at each step, so no rank waits at the
  gradient all-reduce for one that drew a larger shape. Each rank's shape
  distribution is unchanged, but cross-rank shape independence is lost.
"""

import logging
import sys
from pathlib import Path

# Allow importing from scripts/official/.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "official"))

from olmo_core.train.common import Duration  # noqa: E402
from v1_3.base import (  # noqa: E402
    build_common_components,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
    set_student_loop_evals,
)
from v1_3.base import (  # noqa: E402
    build_dataloader_config as _v1_3_build_dataloader_config,
)
from v1_3.base import build_dataset_config as _v1_3_build_dataset_config  # noqa: E402
from v1_3.base import build_trainer_config as _v1_3_build_trainer_config  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/vnext/202612/v1_3_osm_presto.py"
WANDB_PROJECT = "2026_12_12_v1_3_osm_presto"

PRESTO_H5_DIR = "/weka/dfive-default/helios/dataset/presto/h5py_data_w_missing_timesteps_zstd_3_128_x_4/cdl_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_wri_canopy_height_map/469728"
# The release run's length: 300 epochs x 2,224 steps of osm_sampling at batch 512.
MAX_STEPS = 667_200
# Node-local disk inside the Beaker container (ephemeral NVMe on jupiter).
LOCAL_CACHE_DIR = "/tmp/olmoearth_h5_cache"
LOCAL_CACHE_MIN_FREE_GB = 200.0


def _with_local_cache(config: OlmoEarthDatasetConfig) -> OlmoEarthDatasetConfig:
    config.local_cache_dir = LOCAL_CACHE_DIR
    config.local_cache_min_free_gb = LOCAL_CACHE_MIN_FREE_GB
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """The v1.3 osm_sampling H5 followed by the presto H5, both via the local cache."""
    osm = _v1_3_build_dataset_config(common)
    presto = OlmoEarthDatasetConfig(
        h5py_dir=PRESTO_H5_DIR,
        training_modalities=common.training_modalities,
    )
    return OlmoEarthConcatDatasetConfig(
        dataset_configs=[_with_local_cache(osm), _with_local_cache(presto)]
    )


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """v1.3 dataloader with the same batch shape on every rank."""
    config = _v1_3_build_dataloader_config(common)
    config.shared_batch_shapes = True
    return config


def build_trainer_config(common: CommonComponents):
    """v1.3 trainer and in-loop evals (re-importing THIS module), release-length run."""
    config = set_student_loop_evals(_v1_3_build_trainer_config(common), MODULE_PATH)
    config.max_duration = Duration.steps(MAX_STEPS)
    config.callbacks["wandb"].project = WANDB_PROJECT
    return config


def run() -> None:
    """Run the experiment."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )


if __name__ == "__main__":
    run()
