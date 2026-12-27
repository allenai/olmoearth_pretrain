"""Round 5 W384featX: r4_w384_feat with distill weight 3 and an extra match at block 6.

``r4_w384_feat.py`` (r4_best on a d384 x 12 encoder + token-feature distillation from
the frozen E-final Base at fixed patch size 4) with:

- the final-output token-feature loss at weight 3 (was 1);
- a second token-feature loss between the student's block-6 output and E's block-6
  output (both of 12 blocks; raw residual stream, before the final norm), through its
  own training-only projector (non-affine LayerNorm, then 384 -> 768 linear), also at
  weight 3. The teacher target is LayerNorm'd as for the final output.

Both projectors are training-only (``feature_distill_projector``,
``feature_distill_block_projectors.6``); the FT encoder is the plain W384 encoder.
"""

from typing import Any

import r4_w384
import r4_w384_feat
from r4_best import (  # noqa: F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)

from olmoearth_pretrain.internal.experiment import CommonComponents

FEATURE_DISTILL_LOSS_WEIGHT = 3.0
FEATURE_DISTILL_BLOCK_DEPTHS = [6]
FEATURE_DISTILL_BLOCK_LOSS_WEIGHT = 3.0

_feat_model_config, _feat_train_module_config = r4_w384_feat.make_feat_builders(
    r4_w384.build_model_config,
    r4_w384.build_train_module_config,
    loss_weight=FEATURE_DISTILL_LOSS_WEIGHT,
)


def build_model_config(common: CommonComponents) -> Any:
    """W384feat's model plus the block-6 distillation projector."""
    config = _feat_model_config(common)
    config.feature_distill_block_depths = list(FEATURE_DISTILL_BLOCK_DEPTHS)
    return config


def build_train_module_config(common: CommonComponents) -> Any:
    """W384feat's train module at weight 3, with the block-6 loss at weight 3."""
    config = _feat_train_module_config(common)
    config.feature_distill_block_loss_weight = FEATURE_DISTILL_BLOCK_LOSS_WEIGHT
    return config


build_dataloader_config = r4_w384.build_dataloader_config

if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
