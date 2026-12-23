"""Fast recipe: the v1.3 objective with the factorized encoder on the lean 1-GPU path.

The model is v1.3 (``scripts/official/v1_3/base.py``: AttentionPooler 768 with the
detached [128, 64] student, supervision heads, distillation head, pixel targets and the
sub-patch offset loss, projection-only frozen 768-d targets) except:

* the encoder is :class:`~olmoearth_pretrain.nn.factorized_encoder.FactorizedEncoder`:
  patches embedded at ``CELL_DIM``, ``CELL_DEPTH`` blocks at ``CELL_DIM`` attending only
  within each patch cell, one read per cell at the trunk width (``CELL_SLOTS`` tokens),
  then the trunk (the ``SIZE_NAME`` encoder blocks, ``TRUNK_DEPTH`` of them: ViT-B, d768)
  over the cells and the v1.3 AttentionPooler (``POOLER_DIM``);
* the decoder (same interface: cross-attends the location tokens, predicts the trunk-width
  targets) is ``DECODER_DEPTH`` blocks at ``DECODER_DIM``.

3.7x fewer training FLOPs per sample than ViT-B v1.3 on the ``v13_like`` buckets
(measured, ``scripts/fast_recipe/lean_flops.py``; ``research/factorized_encoder.md``).
``lean_fact_dec768.py`` is the same model with the v1.3 decoder; ``lean_fact_small.py`` has
a ViT-S trunk (d384, pooler 384). Training: the lean path (``lean_common``), compact 32 px
crops, fixed shape buckets, one CUDA graph per bucket, ``BATCH`` samples per step, peak LR
``LR``, ``WARMUP`` warmup steps, then a cosine over the wall-clock budget.

The architecture constants live here, not in environment variables: final-eval jobs
rebuild the model from this module and get no recipe environment.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_common as lc  # noqa: E402
import recipe_common as rc  # noqa: E402
from recipe_common import v13  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.factorized_encoder import (  # noqa: E402
    FactorizedEncoderConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/lean_fact_base.py"
# Final-eval jobs (checkpoint_sweep_evals) rebuild the model with this; without it they
# fall back to default components (another tokenization) and the checkpoint will not load.
build_common_components = v13.build_common_components

# --- architecture ------------------------------------------------------------------------
# Trunk = this size preset's encoder (width, heads, MLP); the pooler stores POOLER_DIM.
SIZE_NAME = "base_shallow_decoder"
POOLER_DIM = 768
CELL_DIM = 256
CELL_DEPTH = 2
CELL_SLOTS = 1
NARROW_TOKENIZER = True
TRUNK_DEPTH = 12
DECODER_DIM = 384
DECODER_HEADS = 6
DECODER_DEPTH = 4

# --- optimization --------------------------------------------------------------------------
BATCH = 128
LR = 0.0002
WARMUP = 2000


def build_fact_model_config(
    common: CommonComponents,
    *,
    size_name: str = SIZE_NAME,
    pooler_dim: int = POOLER_DIM,
    cell_dim: int = CELL_DIM,
    cell_depth: int = CELL_DEPTH,
    cell_slots: int = CELL_SLOTS,
    narrow_tokenizer: bool = NARROW_TOKENIZER,
    trunk_depth: int = TRUNK_DEPTH,
    decoder_dim: int | None = DECODER_DIM,
    decoder_heads: int | None = DECODER_HEADS,
    decoder_depth: int | None = DECODER_DEPTH,
) -> LatentMIMConfig:
    """The v1.3 model at ``size_name`` with the factorized encoder.

    ``size_name`` (a ``MODEL_SIZE_ARGS`` preset) sets the trunk's width, heads and MLP
    ratio and the default decoder; ``pooler_dim`` is the location-token width. A decoder
    argument left None keeps the preset's value. Variant modules call this with other
    settings (and their own ``MODULE_PATH``).
    """
    # The v1.3 model (pooler, supervision heads, [128, 64] student) at this size; for
    # base_shallow_decoder / 768 it is v13.build_model_config.
    config = rc.build_v13_sized_model_config(common, size_name, pooler_dim)
    encoder = FactorizedEncoderConfig.from_encoder_config(
        config.encoder_config,
        cell_dim=cell_dim,
        cell_depth=cell_depth,
        cell_slots=cell_slots,
        narrow_tokenizer=narrow_tokenizer,
    )
    encoder.depth = trunk_depth
    config.encoder_config = encoder
    decoder = config.decoder_config
    if decoder_dim is not None:
        decoder.decoder_embedding_size = decoder_dim
    if decoder_heads is not None:
        decoder.num_heads = decoder_heads
    if decoder_depth is not None:
        decoder.depth = decoder_depth
    # The factorized encoder has no token exits: the target is the frozen projection.
    config.projection_only_target = True
    return config


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The factorized-encoder model at this module's settings."""
    return build_fact_model_config(common)


def build_train_module_config(common: CommonComponents):
    """v1.3 losses/optimizer on the lean train module."""
    return lc.build_train_module_config(common, BATCH, LR, WARMUP)


def build_dataloader_config(common: CommonComponents):
    """Lean loader, BATCH samples per step."""
    return lc.build_dataloader_config(common, BATCH)


def build_trainer_config(common: CommonComponents):
    """Wall-clock budget, evals off, evals (when run) rebuild this module."""
    return lc.build_trainer_config(common, MODULE_PATH)


def run() -> None:
    """Run the experiment."""
    main(
        common_components_builder=v13.build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=lc.build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=v13.build_visualize_config,
    )


if __name__ == "__main__":
    run()
