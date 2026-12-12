"""FT-first efficient model, arm HCR4: arm HCR at a fixed patch size 4.

favyen 2026-12-12 (session PLAN_hcr_ps4.md): HCR / HCRL / HCRLM were meant to run at a fixed
patch size 4, like the compression encoder, which always compresses 4 x 4 captures into one
vector per patch. This is arm HCR (``rc_hcr.py``) with arm R4's fixed-ps settings
(``rc_ps4.py``): encoder and dataloader min = max patch size 4, so the patch embedding is a
native 4 x 4 one (no kernel resize), and the location grid, supervision, pixel targets and
the reconstructor's pixel heads are all on the ps4 grid (heads ``4 x 4 x C`` per modality).
The patch embedding stays d768 followed by stage A's ``hc_in_proj`` Linear(768 -> 384), so
the frozen projection-only targets are 768-d as in R4. Same token budget (3072) and data.
Everything else is arm HCR's (stage A 4 x d384 with 2 CLS per patch, stage B 12 x d768,
mean pooler, released v1.3 losses, recon branch: own LN(Linear(768 -> 768)) z, 8 x d512
decoder, L1 weight 25).

The other ps4 arms build on :func:`build_model_config` here: HCRL4 (``rc_hcrl_ps4.py``,
local stage A), HCRLM4 (``rc_hcrlm_ps4.py``, + per-modality stage-A and recon-decoder
weights) and HCRLM4d (``rc_hcrlm_ps4_dec4.py``, HCRLM4 with a 4 x d384 recon decoder).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hcr import (  # noqa: E402
    build_common_components,
    build_dataset_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
)
from rc_hcr import build_model_config as _hcr_build_model_config  # noqa: E402
from rc_mp8 import build_dataloader_config as _mp_build_dataloader_config  # noqa: E402

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

PATCH_SIZE = 4


def build_model_config(
    common: CommonComponents,
    stage_a_local: bool = False,
    stage_a_per_modality: bool = False,
    recon_per_modality: bool = False,
    recon_dim: int = 512,
    recon_depth: int = 8,
    recon_num_heads: int = 8,
) -> LatentMIMConfig:
    """Arm HCR's model (optionally local / per-modality stage A) at a native, fixed patch size 4.

    ``recon_per_modality`` gives the recon decoder's blocks per-modality weights;
    ``recon_dim`` / ``recon_depth`` / ``recon_num_heads`` size the decoder (z stays
    LN(Linear(768 -> 768)); the query projection maps it to ``recon_dim``).
    """
    config = _hcr_build_model_config(
        common,
        stage_a_local=stage_a_local,
        stage_a_per_modality=stage_a_per_modality,
    )
    enc = config.encoder_config
    enc.min_patch_size = PATCH_SIZE
    enc.max_patch_size = PATCH_SIZE
    recon = config.hc_recon_config
    assert recon is not None
    recon.max_patch_size = PATCH_SIZE
    recon.per_modality = recon_per_modality
    recon.dim = recon_dim
    recon.depth = recon_depth
    recon.num_heads = recon_num_heads
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Arm HCR's dataloader (one location query per patch) at a fixed patch size 4."""
    config = _mp_build_dataloader_config(common)
    config.min_patch_size = PATCH_SIZE
    config.max_patch_size = PATCH_SIZE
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
