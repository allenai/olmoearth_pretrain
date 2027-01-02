"""Seed replicate of ``v1_3_s2_global_osm_oe``: current pool plus the OlmoEarth selection, new seeds.

Identical to ``rc_ld1_pixtgt_pix512_s2_global_osm_oe.py`` except the data-loader seed, set to 2
here, and the init seed, passed on the command line as ``--init_seed=2`` (``osm_oe`` used 1 and 1),
the same way ``ctrl_s2`` replicates ``ctrl_s1``.

Trained as ``v1_3_s2_global_osm_oe_s2``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import strata2_arms  # noqa: E402
from geoselect_select_arms import make_select_arm  # noqa: E402

MODULE_PATH = (
    "scripts/official/v1_3/ablations/rc_ld1_pixtgt_pix512_s2_global_osm_oe_s2.py"
)
DATA_SEED = 2

_ARM = make_select_arm("osm_oe", MODULE_PATH, with_current=True)


def build_dataloader_config(common):
    """The ``osm_oe`` data-loader config with this replicate's data seed."""
    config = _ARM.build_dataloader_config(common)
    config.seed = DATA_SEED
    return config


# Looked up by name by the in-loop eval jobs.
build_common_components = _ARM.build_common_components
build_model_config = _ARM.build_model_config
build_train_module_config = _ARM.build_train_module_config
build_dataset_config = _ARM.build_dataset_config
build_trainer_config = _ARM.build_trainer_config

if __name__ == "__main__":
    strata2_arms.main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=strata2_arms.build_visualize_config,
    )
