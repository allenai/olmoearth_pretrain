"""FT-first efficient model, arm HCR: HC with a 12-block stage B and a per-patch capture reconstructor.

favyen 2026-12-11 (session PLAN_hcr.md). Arm HC (``rc_hcls.py``: the released v1.3 recipe
with the per-patch-resize leak fix, random patch size 1-8, mean pooler, pixel targets,
supervision heads, d128/d64 student) with two changes:

* stage B has 12 blocks at d768 (HC: 8);
* a training-only compression branch (``HcReconConfig``, ``nn/hc_recon.py``, modelled on
  olmoearth_compress run e4w384): ``z = LayerNorm(Linear(concat(CLS1, CLS2)))`` from the
  end of stage A (its own projection; stage B keeps ``LayerNorm(concat)``), one query per
  capture (timestep, modality) present at the patch for Sentinel-2 L2A, Sentinel-1 and
  Landsat, seen and masked alike (``Linear(z)`` + time features + modality embedding), an
  8 x d512 self-attention decoder within each patch, per-modality flexi pixel heads, and
  L1 on the normalized pixels, weighted ``HC_RECON_LOSS_WEIGHT`` (calibrated so it is ~1x
  the latent loss). Its gradients reach stage A and the patch embeddings, not stage B or
  the MIM decoder. Dropped at fine-tuning and inference.

``STAGE_A_LOCAL`` (arm HCRL, ``rc_hcrl.py``) restricts stage-A attention to each patch;
``stage_a_per_modality`` (arm HCRLM, ``rc_hcrlm.py``) also gives stage A per-modality weights.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_mp8 import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
)
from rc_mp8 import build_model_config as _mp_build_model_config  # noqa: E402
from rc_mp8 import (
    build_train_module_config as _mp_build_train_module_config,  # noqa: E402
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.flexi_vit import HierarchicalClsConfig  # noqa: E402
from olmoearth_pretrain.nn.hc_recon import HcReconConfig  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

STAGE_B_DEPTH = 12
STAGE_A_LOCAL = False
# Smokes at weight 1 (2026-12-11, W&B 2026_12_05_ft_efficient_smoke cy1gl4mm / er0pr0e6): raw L1 0.194 vs latent
# loss 4.95 over steps 280-320 (both arms), so 25 puts the weighted recon loss at ~1x the latent loss there.
HC_RECON_LOSS_WEIGHT = 25.0


def build_model_config(
    common: CommonComponents,
    stage_a_local: bool = STAGE_A_LOCAL,
    stage_a_per_modality: bool = False,
) -> LatentMIMConfig:
    """MP recipe (mean pooler) with the two-stage CLS encoder and the capture reconstructor."""
    config = _mp_build_model_config(common, depth=STAGE_B_DEPTH)
    enc = config.encoder_config
    enc.hcls_config = HierarchicalClsConfig(
        stage_a_dim=384,
        stage_a_depth=4,
        stage_a_num_heads=6,
        num_cls=2,
        stage_a_local=stage_a_local,
        stage_a_per_modality=stage_a_per_modality,
    )
    config.hc_recon_config = HcReconConfig(
        cls_dim=2 * 384,
        z_dim=768,
        dim=512,
        depth=8,
        num_heads=8,
        mlp_ratio=4.0,
        max_patch_size=enc.max_patch_size,
        tokenization_config=enc.tokenization_config,
    )
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """MP train module plus the reconstructor's loss weight."""
    config = _mp_build_train_module_config(common)
    config.hc_recon_loss_weight = HC_RECON_LOSS_WEIGHT
    return config


def run(model_config_builder=build_model_config) -> None:
    """Run the experiment."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=model_config_builder,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )


if __name__ == "__main__":
    run()
