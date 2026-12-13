"""GS285k with full-data sampling: every quadrant tile is its own dataset entry.

Same data as ``rc_ld1_pixtgt_pix512_s2_global_GS285k.py`` (the 17 GeoSelect h5 folders), but
indexed like the full-data ``ctrl_s1`` run: one entry per 128 px tile, one pass per epoch, no
random quadrant. The schedule stays pinned to the release's 667,200 steps, so ``ctrl_s1`` and
``ctrl_s2`` are the direct comparisons.

Trained as ``v1_3_s2_global_GS285k_tiles`` with ``--init_seed=1``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import strata2_arms  # noqa: E402
from rc_ld1_pixtgt_pix512_s2_global_GS285k import _ROOT, _SUB, H5_GROUPS  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402

MODULE_PATH = (
    "scripts/official/v1_3/ablations/rc_ld1_pixtgt_pix512_s2_global_GS285k_tiles.py"
)

_base = strata2_arms.make_arm("ctrl_s1", MODULE_PATH)


def build_dataset_config(common):
    """Concatenate the 17 GeoSelect h5 folders, one entry per quadrant tile."""
    base = _base.build_dataset_config(common)
    return OlmoEarthConcatDatasetConfig(
        dataset_configs=[
            OlmoEarthDatasetConfig(
                h5py_dir=f"{_ROOT}/{name}/{_SUB}/{n}",
                training_modalities=base.training_modalities,
            )
            for name, n in H5_GROUPS
        ]
    )


# Looked up by name by the in-loop eval jobs.
build_common_components = _base.build_common_components
build_model_config = _base.build_model_config
build_train_module_config = _base.build_train_module_config
build_dataloader_config = _base.build_dataloader_config
build_trainer_config = _base.build_trainer_config

if __name__ == "__main__":
    strata2_arms.main(
        common_components_builder=_base.build_common_components,
        model_config_builder=_base.build_model_config,
        train_module_config_builder=_base.build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=_base.build_dataloader_config,
        trainer_config_builder=_base.build_trainer_config,
        visualize_config_builder=strata2_arms.build_visualize_config,
    )
