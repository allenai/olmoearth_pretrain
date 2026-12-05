"""v1.3 recipe (``rc_ld1_pixtgt_pix512``, 9f5a25b02) with the S2 input routed through the R1 compression front-end.

R1 = olmoearth_compress run ``compress_r1_r1`` (full autoencoding of every S2/Landsat capture of a year into a 128-d
uint8 code per 10 m pixel), step 200000. See ``olmoearth_pretrain/nn/r1_front/front.py``. S1 and Landsat bypass it.
Everything else (data, masking, losses, targets, sampler, optimizer, 667,200 steps, loop evals) is the v1.3 recipe.

Arms (favyen 2026-12-05, card t-mefpme):
- ``r1_decode.py``: R1's frozen decoder renders S2 at each timestep -> the unchanged S2 patch embedding.
- ``r1_expand.py``: R1's decoder trunk (trainable, R1 init) -> 512-d per pixel/timestep -> a 512-channel S2 embedding.
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "ablations"))
sys.path.insert(0, str(_HERE.parent))

from base import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_visualize_config,
)
from pure_perceiver_mix import build_mix_trainer_config  # noqa: E402
from rc_ld1_pix512 import build_model_config as _v13_model_config  # noqa: E402
from rc_pixtgt_pix512 import build_train_module_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.nn.r1_front.front import R1FrontConfig  # noqa: E402
from olmoearth_pretrain.train.olmo_core_patches import (  # noqa: E402
    drop_async_checkpoint_duration_metric,
)

WANDB_PROJECT = "2026_12_05_r1_front"
R1_CKPT = "/weka/dfive-default/favyen/olmoearth_compress/oe_pretrain/r1_ckpt/compress_r1_r1_step200000.pt"

# olmo_core 2.6.0 records the async-save duration at a rank-dependent step, which hangs the gloo bookkeeping
# all-reduce (NAIP/NISAR runs, 10-26); see olmo_core_patches.
drop_async_checkpoint_duration_metric()


def model_config_builder(mode: str):
    """The v1.3 model with the R1 front-end on S2."""

    def build(common: CommonComponents) -> LatentMIMConfig:
        config = _v13_model_config(common)
        config.s2_front_config = R1FrontConfig(ckpt_path=R1_CKPT, mode=mode)
        return config

    return build


def trainer_config_builder(module_path: str):
    """The v1.3 loop evals (ps1/ps2/ps4 student + d768 registers), re-importing ``module_path``."""

    def build(common: CommonComponents):
        config = build_mix_trainer_config(
            common, module_path, ps4_student_evals=True, ps2_student_evals=True
        )
        config.callbacks["wandb"].project = WANDB_PROJECT
        return config

    return build


def run(mode: str, module_path: str) -> None:
    """Run the experiment."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=model_config_builder(mode),
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=trainer_config_builder(module_path),
        visualize_config_builder=build_visualize_config,
    )
