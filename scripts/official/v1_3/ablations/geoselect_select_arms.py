"""ctrl_s1 recipe on a GeoSelect selection drawn from all GeoSelect h5 folders.

The three GeoSelect exports (OlmoEarth 285k, joined 285k, Tessera 285k) each skipped window-years an
earlier export already held, so a selection's window-years are spread over several exports' h5 folders.
``/weka/dfive-default/gabrielt/geoselect/arm_filters/{arm}/{folder}.npy`` (written by the 2026-12-22
arm-filter job) lists, per folder, the sample indices (all 4 quadrant tiles) of the window-years in the
arm's selection, each window-year once. Sampling is per tile, exactly like the full-data ``ctrl_s1`` run,
and the schedule stays pinned to the release's 667,200 steps, so ``ctrl_s1``/``ctrl_s2`` are the direct
comparisons (as for ``GS285k_tiles``).

Arms: ``joint`` (OlmoEarth + Tessera joined-embedding selection), ``tes`` (Tessera selection),
``tes_oe`` (union of the Tessera and OlmoEarth selections).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from olmo_core.train.common import Duration

sys.path.insert(0, str(Path(__file__).resolve().parent))

import strata2_arms  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402

ROOT = "/weka/dfive-default/gabrielt/geoselect"
_SUB = (
    "h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_wri_canopy_height_map"
)


OE_FOLDERS = [
    ("g285k", 718424),
    ("extra_pass0", 229896),
    ("extra_pass1", 98552),
    ("extra_pass2", 44736),
    ("extra_pass3", 19800),
    ("extra_pass4", 8308),
    ("extra_pass5", 3156),
    ("extra_pass6", 928),
    ("extra_pass7", 176),
    ("extra79_pass0", 82476),
    ("extra79_pass1", 25008),
    ("extra79_pass2", 14176),
    ("extra79_pass3", 7776),
    ("extra79_pass4", 4176),
    ("extra79_pass5", 1872),
    ("extra79_pass6", 620),
    ("extra79_pass7", 140),
]
JOINT_FOLDERS = [
    ("joint_pass0", 658960),
    ("joint_pass1", 159608),
    ("joint_pass2", 49092),
    ("joint_pass3", 15360),
    ("joint_pass4", 4680),
    ("joint_pass5", 1184),
    ("joint_pass6", 248),
    ("joint_pass7", 56),
]
TES_FOLDERS = [
    ("tes_pass0", 650044),
    ("tes_pass1", 125016),
    ("tes_pass2", 32508),
    ("tes_pass3", 8744),
    ("tes_pass4", 2248),
    ("tes_pass5", 556),
    ("tes_pass6", 108),
    ("tes_pass7", 12),
]
ALL_FOLDERS = OE_FOLDERS + JOINT_FOLDERS + TES_FOLDERS
# The current pretraining pool (osm_sampling), as in the release recipe.
CURRENT_H5 = (
    "/weka/dfive-default/helios/dataset/osm_sampling/h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_gse_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_worldpop_wri_canopy_height_map/1138828"
)


def _selected_folders(arm: str) -> list[tuple[str, int]]:
    """Folders with a non-empty filter file for ``arm``, in ``ALL_FOLDERS`` order."""
    return [
        (name, n)
        for name, n in ALL_FOLDERS
        if Path(f"{ROOT}/arm_filters/{arm}/{name}.npy").exists()
        and len(np.load(f"{ROOT}/arm_filters/{arm}/{name}.npy")) > 0
    ]


def make_select_arm(
    arm: str,
    module_path: str,
    scale: float = 1.0,
    with_current: bool = False,
    selection_factor: int = 1,
) -> SimpleNamespace:
    """Builders for ``arm``; folders without a filter file, or whose file selects nothing, are left out.

    ``with_current`` adds the whole current pool (``CURRENT_H5``) in front of the selection folders.

    ``selection_factor`` (with ``with_current``) samples the selection folders that many times per epoch
    and the current pool once, via the dataloader's ``sub_dataset_repeat_factors`` (no instance is
    repeated within a batch).

    ``scale`` stretches the schedule like ``strata2_duration_arms`` (the cosine LR reads
    ``trainer.max_steps``; warmup stays 8,000 steps).
    """
    base = strata2_arms.make_arm("ctrl_s1", module_path)
    steps = round(strata2_arms.RELEASE_STEPS * scale)

    def build_trainer_config(common):
        config = base.build_trainer_config(common)
        config.max_duration = Duration.steps(steps)
        return config

    def build_dataset_config(common):
        training_modalities = base.build_dataset_config(common).training_modalities
        current = (
            [
                OlmoEarthDatasetConfig(
                    h5py_dir=CURRENT_H5, training_modalities=training_modalities
                )
            ]
            if with_current
            else []
        )
        return OlmoEarthConcatDatasetConfig(
            dataset_configs=current
            + [
                OlmoEarthDatasetConfig(
                    h5py_dir=f"{ROOT}/olmoearth/{name}/{_SUB}/{n}",
                    training_modalities=training_modalities,
                    filter_idx_file=f"{ROOT}/arm_filters/{arm}/{name}.npy",
                )
                for name, n in _selected_folders(arm)
            ]
        )

    def build_dataloader_config(common):
        config = base.build_dataloader_config(common)
        if selection_factor > 1:
            assert with_current, "selection_factor is relative to the current pool"
            config.sub_dataset_repeat_factors = [1] + [selection_factor] * len(
                _selected_folders(arm)
            )
        return config

    def run() -> None:
        strata2_arms.main(
            common_components_builder=base.build_common_components,
            model_config_builder=base.build_model_config,
            train_module_config_builder=base.build_train_module_config,
            dataset_config_builder=build_dataset_config,
            dataloader_config_builder=build_dataloader_config,
            trainer_config_builder=build_trainer_config,
            visualize_config_builder=strata2_arms.build_visualize_config,
        )

    return SimpleNamespace(
        build_common_components=base.build_common_components,
        build_model_config=base.build_model_config,
        build_train_module_config=base.build_train_module_config,
        build_dataset_config=build_dataset_config,
        build_dataloader_config=build_dataloader_config,
        build_trainer_config=build_trainer_config,
        run=run,
    )
