"""Run C with one NISAR slot: ``nisar`` in place of ``nisar_asc`` + ``nisar_desc``.

Everything is ``nisar_naip_c.py``'s (data mix, shapes, budgets, masking, loss, steps,
in-loop evals, W&B project) except the NISAR modalities. ``nisar`` is built at load time
from osm_recent's stored passes (``OlmoEarthDataset._merge_nisar_passes``):

* a month with one pass present uses that pass;
* a month with both takes one of them, fixed per (H5 sample index, month) by
  ``nisar_pass_choice`` (seeded), so a rebuilt dataset with one NISAR array per sample
  can reproduce it exactly;
* the month mask is the union of the passes' masks.

It is normalized with the passes' pooled computed stats. With one NISAR slot a sample
with everything present has one fewer encode-decode band set, and NISAR takes half the
tokens it did in run C.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nisar_naip_c import (  # noqa: E402
    build_common_components as _nisar_naip_c_build_common_components,
)
from nisar_naip_c import (  # noqa: E402
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_trainer_config_for,
)
from v1_3.base import build_visualize_config  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.internal.experiment import (  # noqa: E402
    CommonComponents,
    SubCmd,
    main,
)

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_4/nisar_naip_c_one_slot.py"
NISAR_PASSES = [Modality.NISAR_ASC.name, Modality.NISAR_DESC.name]


def build_common_components(
    script: str, cmd: SubCmd, run_name: str, cluster: str, overrides: list[str]
) -> CommonComponents:
    """Run C's modalities with nisar_asc + nisar_desc replaced by one ``nisar`` slot.

    Module-level: the in-loop eval jobs look it up to rebuild the model's tokenization.
    """
    config = _nisar_naip_c_build_common_components(
        script, cmd, run_name, cluster, overrides
    )
    modalities = list(config.training_modalities)
    first = modalities.index(NISAR_PASSES[0])
    modalities = [m for m in modalities if m not in NISAR_PASSES]
    modalities.insert(first, Modality.NISAR.name)
    config.training_modalities = modalities
    return config


def build_trainer_config(common: CommonComponents):
    """Run C's trainer, with in-loop evals re-importing THIS module."""
    return build_trainer_config_for(common, MODULE_PATH)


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
