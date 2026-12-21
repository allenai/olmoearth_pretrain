"""FT-first efficient model, round 4 arm F2warm: arm F2 warm-started from arm RLF.

``r4_f2.py`` with the model initialised from the final checkpoint of arm RLF (the
released recipe on the leak-fixed patch embedding, random patch sizes 1-8). RLF's
native patch kernel is 8x8 and the leak-fixed embedding does not resize at the native
patch size, so the fixed-ps8 encoder takes RLF's weights unchanged and produces RLF's
ps8 tokens. The decoder, frozen target projection, supervision heads, student head and
the first AttentionPooler layer are copied too; pooler layers 2-4 are new and start as
the identity (``olmoearth_pretrain.train.warm_start``). The optimizer state is not
carried over: the run keeps the full 667,200-step schedule with its warmup.
"""

import r4_f2
from r4_f2 import (  # noqa: F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_trainer_config,
    build_visualize_config,
    run,
)

from olmoearth_pretrain.internal.experiment import CommonComponents
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)

RLF_FINAL_CHECKPOINT = "/weka/dfive-default/olmoearth_pretrain/checkpoints/favyen/ft_eff_RLF_rc_release_leakfix/step667200"


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm F2's train module, warm-started from the RLF final checkpoint."""
    config = r4_f2.build_train_module_config(common)
    config.init_checkpoint = RLF_FINAL_CHECKPOINT
    return config


if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
