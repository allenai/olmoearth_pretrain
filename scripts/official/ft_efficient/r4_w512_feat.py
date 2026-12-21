"""Round 4 W512feat: r4_w512 + the r4_w384_feat token-feature distillation (E-final)."""

import r4_w512
from r4_best import (  # noqa: F401
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from r4_w384_feat import make_feat_builders

build_model_config, build_train_module_config = make_feat_builders(
    r4_w512.build_model_config, r4_w512.build_train_module_config
)
build_dataloader_config = r4_w512.build_dataloader_config

if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
