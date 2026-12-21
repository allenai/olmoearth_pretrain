"""FT-first efficient model, round 4 base: the "best recipe" at a fixed patch size 4.

The released OlmoEarth-v1_3-Base recipe (``rc_ps8.py``: pooler depth 1, pixel targets,
RoPE-mixed base 1e4, no sub-patch offset loss, arm A's trainer with permanent
checkpoints every 20,000 steps, all kept) on the leak-fixed ``FlexiPatchEmbed``
(per-patch resize, arm RLF), plus the two changes that helped fine-tuning most:

* arm E's mixed latent target (``mixed_target.py``): an EMA copy of the encoder
  (decay 0.999 -> 1.0), run at full depth on the unmasked encoder-input modalities
  without its AttentionPooler, predicted per token cell by a second decoder output
  projection, weight 1.0, next to the frozen-projection (pixel) target;
* arm M's pixel supervision (``rc_pixsup.py``): a 4096 location-query budget, so
  per-pixel location queries (and per-pixel supervision) occur on crops up to 64 px,
  with the chunked model forward for the largest rank batches.

Round-4 sibling recipes build on :func:`make_builders`, which exposes the knobs the
round varies (encoder width / depth / heads, patch-size range, pooler depth, the mixed
target, the location-query budget and the fine-patch distillation fields)::

    import r4_best
    from r4_best import (  # noqa: F401  (re-exported for tools that build the config)
        build_common_components, build_dataset_config, build_trainer_config,
        build_visualize_config, run,
    )

    build_model_config, build_train_module_config, build_dataloader_config = (
        r4_best.make_builders(embedding_size=384, num_heads=6)
    )

    if __name__ == "__main__":
        run(build_model_config, build_train_module_config, build_dataloader_config)

A sibling that needs more than the knobs wraps the returned builders (call them, then
edit the config), as the earlier ``rc_*`` recipes do.
"""

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Set before CUDA initializes (as rc_pixsup.py and distill_ps2.py).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rc_ps8  # noqa: E402
from rc_ps8 import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
)
from v1_2.base import ONLY_DECODE_MODALITIES  # noqa: E402

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

PATCH_SIZE = 4
EMBEDDING_SIZE = 768
DEPTH = 12
NUM_HEADS = 12
POOLER_DEPTH = 1
EMA_TARGET_DECAY = (0.999, 1.0)
EMA_TARGET_LOSS_WEIGHT = 1.0
# Arm M: per-pixel location queries on crops up to 64 px.
MAX_LOCATION_QUERIES = 4096
# Rank batches above this many location queries (64 samples x queries per sample) run
# the model forward in chunks (see rc_pixsup.py for the memory numbers).
MAX_FORWARD_LOCATION_QUERIES = 64 * 2048
# Arm F / P5 fine-patch distillation defaults (only used when a teacher is given).
DISTILL_TEACHER_PATCH_SIZE = 2
DISTILL_WINDOW_PX = 32
DISTILL_TEACHER_COST_BUDGET = 150_000.0
DISTILL_LOSS_WEIGHT = 1.0
E_FINAL_CHECKPOINT = "/weka/dfive-default/olmoearth_pretrain/checkpoints/favyen/ft_eff_E_mixtgt/step667200"

Builder = Callable[[CommonComponents], Any]


def make_builders(
    *,
    min_patch_size: int = PATCH_SIZE,
    max_patch_size: int = PATCH_SIZE,
    embedding_size: int = EMBEDDING_SIZE,
    depth: int = DEPTH,
    num_heads: int = NUM_HEADS,
    pooler_depth: int = POOLER_DEPTH,
    mixed_target: bool = True,
    max_location_queries: int = MAX_LOCATION_QUERIES,
    max_forward_location_queries: int | None = MAX_FORWARD_LOCATION_QUERIES,
    distill_teacher_checkpoint: str | None = None,
    distill_teacher_patch_size: int = DISTILL_TEACHER_PATCH_SIZE,
    distill_window_px: int = DISTILL_WINDOW_PX,
    distill_teacher_cost_budget: float = DISTILL_TEACHER_COST_BUDGET,
    distill_loss_weight: float = DISTILL_LOSS_WEIGHT,
) -> tuple[Builder, Builder, Builder]:
    """Model, train-module and dataloader config builders for a round-4 recipe.

    Args:
        min_patch_size: Smallest patch size drawn (model and dataloader).
        max_patch_size: Largest patch size drawn; also the encoder's native patch
            kernel, so a fixed patch size (min = max) never resizes.
        embedding_size: Encoder width. The AttentionPooler attends at this width; the
            location tokens (pooler_dim), supervision heads, student and decoder keep
            the released 768-d sizes.
        depth: Encoder depth.
        num_heads: Encoder attention heads.
        pooler_depth: AttentionPooler depth (released recipe: 1).
        mixed_target: Add arm E's EMA-encoder target and decoder aux head.
        max_location_queries: Location-query budget per sample (released: 512; arm M:
            4096).
        max_forward_location_queries: Chunk the model forward above this many location
            queries per rank batch (None = never).
        distill_teacher_checkpoint: Frozen fine-patch distillation teacher (arm F /
            P5); None = no distillation.
        distill_teacher_patch_size: The teacher's patch size.
        distill_window_px: Pixel window side per distilled sample.
        distill_teacher_cost_budget: Teacher cost per microbatch.
        distill_loss_weight: Weight on the distillation loss.

    Returns:
        ``(build_model_config, build_train_module_config, build_dataloader_config)``.
    """
    if embedding_size % num_heads:
        raise ValueError("embedding_size must be a multiple of num_heads")

    def build_model_config(common: CommonComponents) -> LatentMIMConfig:
        config = rc_ps8.build_model_config(common)
        encoder = config.encoder_config
        decoder = config.decoder_config
        encoder.min_patch_size = min_patch_size
        encoder.max_patch_size = max_patch_size
        encoder.embedding_size = embedding_size
        encoder.depth = depth
        encoder.num_heads = num_heads
        decoder.encoder_embedding_size = embedding_size
        pooler = encoder.attention_pooler_config
        assert pooler is not None
        pooler.pooler_depth = pooler_depth
        # Attention at encoder width; pooler_dim (the location-token width) is unchanged.
        pooler.attn_dim = embedding_size
        if mixed_target:
            config.ema_target_encoder = True
            decoder.aux_output_head = True
        return config

    def build_train_module_config(
        common: CommonComponents,
    ) -> LatentMIMTrainModuleConfig:
        config = rc_ps8.build_train_module_config(common)
        config.max_forward_location_queries = max_forward_location_queries
        encoder_inputs = [
            m for m in common.training_modalities if m not in ONLY_DECODE_MODALITIES
        ]
        if mixed_target:
            config.ema_target_decay = EMA_TARGET_DECAY
            config.ema_target_loss_weight = EMA_TARGET_LOSS_WEIGHT
            config.ema_target_modalities = encoder_inputs
        if distill_teacher_checkpoint is not None:
            config.distill_teacher_checkpoint = distill_teacher_checkpoint
            config.distill_teacher_patch_size = distill_teacher_patch_size
            config.distill_window_px = distill_window_px
            config.distill_teacher_cost_budget = distill_teacher_cost_budget
            config.distill_loss_weight = distill_loss_weight
            config.distill_modalities = encoder_inputs
        return config

    def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
        config = rc_ps8.build_dataloader_config(common)
        config.min_patch_size = min_patch_size
        config.max_patch_size = max_patch_size
        config.max_location_queries = max_location_queries
        return config

    return build_model_config, build_train_module_config, build_dataloader_config


build_model_config, build_train_module_config, build_dataloader_config = make_builders()


def run(
    model_config_builder: Builder = build_model_config,
    train_module_config_builder: Builder = build_train_module_config,
    dataloader_config_builder: Builder = build_dataloader_config,
) -> None:
    """Run the experiment."""
    rc_ps8.run(
        model_config_builder=model_config_builder,
        train_module_config_builder=train_module_config_builder,
        dataloader_config_builder=dataloader_config_builder,
    )


if __name__ == "__main__":
    run()
