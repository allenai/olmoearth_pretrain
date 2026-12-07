"""Reference for the GAN arms: the v1.3 release recipe scored on the d768 teacher.

Model / train module / data are ``rc_ld1_pixtgt_pix512.py`` (OlmoEarth-v1.3-Base,
trained as ``v1_3_rc_ld1_pixtgt_pix512``) so its checkpoints load as-is; the evaluator
is the GAN arms' d768 task set (``gan_common.build_trainer_config``). Used only to
evaluate release checkpoints at the GAN arms' eval steps, never to train.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gan_common  # noqa: E402
from base import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_visualize_config,
)
from rc_ld1_pix512 import build_model_config  # noqa: E402
from rc_pixtgt_pix512 import build_train_module_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/ablations/gan_ref_release.py"


def build_trainer_config(common: CommonComponents):
    """The GAN arms' d768 evals, re-importing THIS module."""
    return gan_common.build_trainer_config(common, MODULE_PATH)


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
