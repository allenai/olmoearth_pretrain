"""v1.3 Base (ctrl_s1 recipe) trained on the global OlmoEarth GeoSelect 285k selection.

The selection (``/weka/dfive-default/gabrielt/geoselect/global``) picks 284,684 window-years
from the whole world, plus the extra-year passes of the same locations, for 315k window-years
in all. They were exported fresh and converted to 17 h5 folders under
``/weka/dfive-default/gabrielt/geoselect/olmoearth``: one per export pass, because converted
tiles are named by location only, so repeat years of a location need separate folders.

GeoSelect picks whole windows, not quadrants, so this arm uses the ``Qr_all`` recipe: one
instance per window and a random quadrant drawn on each visit, with 4 repeats per epoch.
``Qr_all`` (the current pool under the same recipe) is the direct comparison: only the
windows differ.

Trained as ``v1_3_s2_global_GS285k`` with ``--init_seed=1``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import strata2_arms  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/ablations/rc_ld1_pixtgt_pix512_s2_global_GS285k.py"

_ROOT = "/weka/dfive-default/gabrielt/geoselect/olmoearth"
_SUB = (
    "h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_wri_canopy_height_map"
)
# (folder, number of h5 samples = 4 x window-years)
H5_GROUPS = [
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
REPEATS = 4

_base = strata2_arms.make_arm("ctrl_s1", MODULE_PATH)


def build_dataset_config(common):
    """Concatenate the 17 GeoSelect h5 folders, one random quadrant per window per visit."""
    base = _base.build_dataset_config(common)
    return OlmoEarthConcatDatasetConfig(
        dataset_configs=[
            OlmoEarthDatasetConfig(
                h5py_dir=f"{_ROOT}/{name}/{_SUB}/{n}",
                training_modalities=base.training_modalities,
                random_quadrant_per_window=True,
            )
            for name, n in H5_GROUPS
        ]
    )


def build_dataloader_config(common):
    """ctrl_s1 dataloader with 4 repeats per epoch, as for Qr_all."""
    config = _base.build_dataloader_config(common)
    config.num_dataset_repeats_per_epoch = REPEATS
    return config


# Looked up by name by the in-loop eval jobs.
build_common_components = _base.build_common_components
build_model_config = _base.build_model_config
build_train_module_config = _base.build_train_module_config
build_trainer_config = _base.build_trainer_config

if __name__ == "__main__":
    strata2_arms.main(
        common_components_builder=_base.build_common_components,
        model_config_builder=_base.build_model_config,
        train_module_config_builder=_base.build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=_base.build_trainer_config,
        visualize_config_builder=strata2_arms.build_visualize_config,
    )
