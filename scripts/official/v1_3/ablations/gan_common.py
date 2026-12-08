"""Shared builders for the v1.3 GAN-loss arms (``gan_*.py``).

The release recipe ``rc_ld1_pixtgt_pix512`` (OlmoEarth-v1.3-Base: 768 x 12 encoder,
1-layer Perceiver pooler with per-pixel random-stride latents, 768-d registers) with
the latent-MIM objective replaced by masked PIXEL modeling:

* generator: the encoder + register grid + an 8-block decoder whose blocks
  self-attend among the masked tokens, cross-attend the register grid, then apply
  an MLP; a per-modality token -> pixel head (``PixelHead``) on its output;
* discriminator (GAN arms): the shared encoder/register grid + a 4-block
  cross-attention-only decoder over the masked tokens carrying real or generated
  pixels (embedded by the encoder's patch embeddings), one real/fake logit per
  token;
* losses: L1 on the masked pixels + adaptive-weight non-saturating adversarial term
  (warmup 10k -> 20k steps) + discriminator BCE, which also trains the encoder (see
  ``olmoearth_pretrain/train/train_module/gan_mim.py``).

No student: the arms are trained and scored on the d768 teacher registers. The
distilled embedding can be added later.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import (  # noqa: E402
    STUDENT_LOOP_EVAL_INTERVAL_STEPS,
    aeftrial_loop_eval_tasks,
    route_loop_evals_through_beaker,
)
from base import build_common_components as _v1_3_build_common_components  # noqa: E402
from base import build_dataloader_config as _v1_3_build_dataloader_config  # noqa: E402
from base import build_dataset_config as _v1_3_build_dataset_config  # noqa: E402
from base import (  # noqa: E402
    build_train_module_config as _v1_3_build_train_module_config,
)
from olmo_core.optim.config import OptimGroupOverride  # noqa: E402
from olmo_core.train.common import Duration  # noqa: E402
from pure_perceiver_mix import (  # noqa: E402
    PS2_STUDENT_EVAL_DATASETS,
    REGISTER_EVAL_TASKS,
)
from rc_ld1_pix512 import (
    build_model_config as _rc_ld1_pix512_model_config,  # noqa: E402
)
from v1_2.base import MAX_PATCH_SIZE, ONLY_DECODE_MODALITIES  # noqa: E402
from v1_2.base import build_trainer_config as _v1_2_build_trainer_config  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.flexi_vit import PredictorConfig  # noqa: E402
from olmoearth_pretrain.nn.gan import PixelHeadConfig  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.masking import MaskingConfig  # noqa: E402
from olmoearth_pretrain.train.olmo_core_patches import (  # noqa: E402
    drop_async_checkpoint_duration_metric,
)
from olmoearth_pretrain.train.train_module.gan_mim import (  # noqa: E402
    GANMIMTrainModuleConfig,
)

# The async-save duration metric is recorded at a rank-dependent step and hangs or times
# out the gloo bookkeeping all-reduce (gan_l1 crashed on it at step ~278k); see
# olmo_core_patches.
drop_async_checkpoint_duration_metric()

WANDB_PROJECT = "2026_12_06_gan_loss"

PIXEL_MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]
GENERATOR_DECODER_DEPTH = 8
DISCRIMINATOR_DEPTH = 4
# Adam betas for the discriminator decoder (the usual GAN setting); the rest of the
# model keeps the v1.3 AdamW defaults.
DISCRIMINATOR_BETAS = (0.5, 0.9)
ADV_WARMUP_START_STEP = 10_000
ADV_WARMUP_END_STEP = 20_000
# At init the discriminator BCE sends a ~20-30x larger gradient into the shared
# encoder than the L1 term does (bin/grad_breakdown.py in the session folder); at 1.0
# the smoke runs' L1 already lagged the L1-only arm after 300 steps.
DISC_LOSS_WEIGHT = 0.1
# Lazy per-node copy of the H5 samples on the node's local disk (filled during the
# first epoch, read from there afterwards).
LOCAL_H5_CACHE_DIR = "/tmp/olmoearth_h5_cache"


def build_common_components(
    script: str,
    cmd,
    run_name: str,
    cluster: str,
    overrides: list[str],
    *,
    with_maps: bool,
) -> CommonComponents:
    """v1.3 common components; without maps the run trains on S2 + S1 + Landsat only."""
    config = _v1_3_build_common_components(script, cmd, run_name, cluster, overrides)
    if not with_maps:
        config.training_modalities = list(PIXEL_MODALITIES)
    return config


def _masking_config(common: CommonComponents) -> MaskingConfig:
    """v1.3 masking; the decode-only maps are listed only when they are trained on."""
    only_decode = [m for m in ONLY_DECODE_MODALITIES if m in common.training_modalities]
    return MaskingConfig(
        strategy_config={
            "type": "random_time_with_decode",
            "encode_ratio": 0.5,
            "decode_ratio": 0.5,
            "random_ratio": 0.5,
            "only_decode_modalities": only_decode,
        },
        tokenization_config=common.tokenization_config,
    )


def build_model_config(
    common: CommonComponents, *, with_maps: bool, adversarial: bool
) -> LatentMIMConfig:
    """Release encoder/pooler + 8-block self+cross decoder + pixel head (+ D)."""
    config = _rc_ld1_pix512_model_config(common)
    perceiver = config.encoder_config.perceiver_config
    assert perceiver is not None and perceiver.latent_depth == 1
    # No student / distillation head: the d768 teacher is the product here.
    perceiver.student_dims = None
    perceiver.student_output_norm = False
    config.register_distillation_head_config = None
    if not with_maps:
        config.supervision_head_config = None

    decoder = config.decoder_config
    assert isinstance(decoder, PredictorConfig)
    decoder.depth = GENERATOR_DECODER_DEPTH
    decoder.query_self_attn = True

    config.pixel_head_config = PixelHeadConfig(
        modality_names=list(PIXEL_MODALITIES),
        embedding_size=decoder.output_embedding_size or decoder.encoder_embedding_size,
        max_patch_size=MAX_PATCH_SIZE,
        tokenization_config=common.tokenization_config,
    )
    if adversarial:
        config.discriminator_config = replace(
            decoder,
            supported_modality_names=list(PIXEL_MODALITIES),
            depth=DISCRIMINATOR_DEPTH,
            query_self_attn=False,
            keep_input_tokens=True,
            output_embedding_size=1,
        )
    return config


def build_train_module_config(
    common: CommonComponents,
    *,
    with_maps: bool,
    adversarial: bool,
    disc_trains_encoder: bool = True,
    disc_loss_weight: float = DISC_LOSS_WEIGHT,
) -> GANMIMTrainModuleConfig:
    """v1.3 optimizer/precision/DP settings with the GAN (or L1-only) objective."""
    base = _v1_3_build_train_module_config(common)
    optim = base.optim_config
    if adversarial:
        optim.group_overrides = [
            OptimGroupOverride(
                params=["discriminator.*"], opts={"betas": DISCRIMINATOR_BETAS}
            )
        ]
    masking = _masking_config(common)
    return GANMIMTrainModuleConfig(
        optim_config=optim,
        rank_microbatch_size=base.rank_microbatch_size,
        transform_config=base.transform_config,
        masking_config=masking,
        loss_config=base.loss_config,  # unused by the GAN module
        token_exit_cfg=base.token_exit_cfg,
        max_grad_norm=base.max_grad_norm,
        scheduler=base.scheduler,
        ema_decay=base.ema_decay,
        dp_config=base.dp_config,
        autocast_precision=base.autocast_precision,
        compile_model=base.compile_model,
        compile_loss=base.compile_loss,
        find_unused_parameters=base.find_unused_parameters,
        state_dict_save_opts=base.state_dict_save_opts,
        state_dict_load_opts=base.state_dict_load_opts,
        pixel_targets=False,
        pixel_modalities=list(PIXEL_MODALITIES),
        supervision_only_modalities=(
            [m for m in ONLY_DECODE_MODALITIES if m in common.training_modalities]
            if with_maps
            else []
        ),
        adversarial=adversarial,
        adv_warmup_start_step=ADV_WARMUP_START_STEP,
        adv_warmup_end_step=ADV_WARMUP_END_STEP,
        disc_loss_weight=disc_loss_weight,
        disc_trains_encoder=disc_trains_encoder,
    )


def build_dataloader_config(common: CommonComponents):
    """v1.3 dataloader with this run's masking."""
    config = _v1_3_build_dataloader_config(common)
    config.masking_config = _masking_config(common)
    return config


def build_dataset_config(common: CommonComponents):
    """v1.3 dataset (osm_sampling H5) read through the local-disk cache."""
    config = _v1_3_build_dataset_config(common)
    config.local_cache_dir = LOCAL_H5_CACHE_DIR
    return config


def build_trainer_config(common: CommonComponents, module_path: str):
    """v1.3 in-loop evals, all on the d768 teacher registers.

    Mirrors ``build_mix_trainer_config(ps4_student_evals=True, ps2_student_evals=True)``
    (the release run's set) with every student task moved to the teacher: AEF trials
    + PASTIS at ps1 and ps4, the ps2 subset, and the catalog m-eurosat / PASTIS.
    """
    v1_2_trainer = _v1_2_build_trainer_config(common)
    catalog = v1_2_trainer.callbacks["downstream_evaluator"].tasks
    interval = STUDENT_LOOP_EVAL_INTERVAL_STEPS
    tasks = {}
    for name, task in aeftrial_loop_eval_tasks(interval).items():
        assert "_ps1_" in name, name
        tasks[f"{name}_d768"] = replace(task, eval_on_student_registers=False)
        tasks[name.replace("_ps1_", "_ps4_") + "_d768"] = replace(
            task, patch_size=4, eval_on_student_registers=False
        )
        if name.startswith(PS2_STUDENT_EVAL_DATASETS):
            tasks[name.replace("_ps1_", "_ps2_") + "_d768"] = replace(
                task, patch_size=2, eval_on_student_registers=False
            )
    for name in REGISTER_EVAL_TASKS:
        tasks[name] = replace(catalog[name], eval_interval=Duration.steps(interval))
    trainer_config = route_loop_evals_through_beaker(v1_2_trainer, module_path, tasks)
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    return trainer_config
