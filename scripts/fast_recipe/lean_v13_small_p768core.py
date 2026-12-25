"""Fast recipe: lean ViT-S, 768-wide location tokens with a protected 384-d core.

``lean_v13_small_p768.py`` (pooler storage width 768, as ViT-B) widens the location
tokens that catalog PASTIS linear-probes, but costs the configs that read the 128-d
student. Here the student and the decoder's view stay on a 384-d core of the 768 dims
(``recipe_common.set_location_core``):

* the detached student reads only dims ``:384`` (``AttentionPoolerConfig.
  student_input_dims``: ``Linear(384, 128)`` + LayerNorm) and is distilled onto the
  teacher's dims ``:384`` only (``LocationTokenDistillationHeadConfig.teacher_dims``:
  the back-projections map to 384);
* nested dropout before the decoder: per sample, with probability ``CORE_DROPOUT`` (0.5),
  dims ``384:`` of the decoder's location tokens are multiplied by 0
  (``LatentMIMConfig.location_core_dims`` / ``location_core_dropout``), so the core alone
  must carry the latent-MIM task for those samples (without it, dims ``:384`` of the
  final LayerNorm are an arbitrary half, not a core);
* the supervision heads (and the eval probes of the location tokens) read all 768 dims.

``build_model_config`` carries every shape-changing field (pooler and decoder width 768,
student input 384, distillation target 384), so ``launch_final_evals.sh`` with this
module rebuilds and loads the checkpoints with no extra overrides. Another module's
rebuild (e.g. ``diag_teacher_readout.py``, which builds ``lean_v13_small``'s 384-wide
model) needs ``EXTRA_OVERRIDES="--model.encoder_config.attention_pooler_config.
pooler_dim=768 --model.decoder_config.pooler_dim=768 --model.encoder_config.
attention_pooler_config.student_input_dims=384 --model.location_token_distillation_head_config.
teacher_dims=384"`` (``location_core_dims`` / ``location_core_dropout`` have no
parameters and act only in training).

Env overrides (``recipe_common.apply_location_core``): ``FR_STUDENT_INPUT_DIMS``,
``FR_LOCATION_CORE_DIMS``, ``FR_LOCATION_CORE_DROPOUT``, ``FR_DISTILL_TEACHER_DIMS``.

Otherwise as ``lean_v13_small.py``: ``v13_small.py`` (encoder width 384, 128 samples per
step, peak LR 2e-4, 2,000 warmup steps, wall-clock cosine) trained by the lean path
(``lean_common``).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_common as lc  # noqa: E402
import recipe_common as rc  # noqa: E402
from recipe_common import v13  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/lean_v13_small_p768core.py"
# Final-eval jobs (checkpoint_sweep_evals) rebuild the model with this; without it they
# fall back to default components (another tokenization) and the checkpoint will not load.
build_common_components = v13.build_common_components
SIZE_NAME = "small_shallow_decoder"
POOLER_DIM = 768
# The protected core: the student's input and the decoder's always-kept dims.
CORE_DIMS = 384
# Per sample, the probability that the decoder sees only the core.
CORE_DROPOUT = 0.5
# The student's distillation target: the teacher's core (None would be all 768 dims).
DISTILL_TEACHER_DIMS = CORE_DIMS
BATCH = 128
LR = 0.0002
WARMUP = 2000


def build_model_config(common: CommonComponents):
    """v1.3 at the small size, 768-d location tokens with a 384-d core."""
    return rc.build_v13_sized_model_config(
        common,
        SIZE_NAME,
        POOLER_DIM,
        location_core_dims=CORE_DIMS,
        location_core_dropout=CORE_DROPOUT,
        distill_teacher_dims=DISTILL_TEACHER_DIMS,
    )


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
