"""FT-first efficient model, round 4 run W384capi: W384 with CAPI clustered targets.

``r4_w384.py`` (the best recipe on a d384 x 12 encoder, fixed patch size 4) with the
latent targets replaced by CAPI-style clustered targets (arXiv 2502.08769; see
``olmoearth_pretrain/nn/capi.py``):

* the EMA teacher encoder (arm E's, same decay schedule) gives full-depth tokens of
  the unmasked S2 / S1 / Landsat sample;
* one clustering head shared by the modalities (16384 prototypes) scores them, and a
  Sinkhorn-Knopp balancing (3 iterations, temperature 0.06, float32, per modality and
  per rank microbatch) turns the scores into soft assignments;
* the decoder's predictions of the masked tokens go through a student head and are
  trained by cross-entropy (temperature 0.12) to those assignments; the clustering
  head is trained by its own cross-entropy to the same assignments.

This REPLACES the frozen-projection latent loss, its pixel-resolution targets
(``pixel_targets`` off: the target is the cell's teacher token) and arm E's aux
regression head. The supervision heads, pixel supervision (4096 location queries),
student distillation, leak fix and masking are those of W384. The decoder is
unchanged: its blocks are already cross-attention only (the mask-token queries read
the encoder's location tokens and never each other), as in CAPI's predictor.
"""

import r4_w384
from r4_w384 import (  # noqa: F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)

from olmoearth_pretrain.internal.experiment import CommonComponents
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)

NUM_PROTOTYPES = 16384
TARGET_TEMP = 0.06
PRED_TEMP = 0.12
SK_ITERS = 3
MAX_TOKENS_PER_MODALITY = 8192


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """W384 with the CAPI heads instead of the decoder aux head."""
    config = r4_w384.build_model_config(common)
    config.decoder_config.aux_output_head = False
    config.capi_num_prototypes = NUM_PROTOTYPES
    config.capi_target_temp = TARGET_TEMP
    config.capi_pred_temp = PRED_TEMP
    config.capi_sk_iters = SK_ITERS
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """W384's train module with cell-token (not pixel) latent targets."""
    config = r4_w384.build_train_module_config(common)
    config.pixel_targets = False
    config.capi_max_tokens_per_modality = MAX_TOKENS_PER_MODALITY
    return config


if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
