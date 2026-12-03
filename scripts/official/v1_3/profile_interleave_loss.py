"""Same-run timing A/B: grouped vs per-modality patch-discrimination loss.

Separate runs land on different nodes, whose step times differ by more than a few
percent, so small CPU savings cannot be measured run against run. This run alternates
the loss implementation every ``BLOCK`` steps (even blocks: grouped, the current
code; odd blocks: one modality at a time, the previous code), so both arms share the
node, data and shape mix. Both implementations compute the same loss.

Built on ``profile_step_rc.py`` (record_function ranges and the timed gradient
all-reduce) with the torch profiler off. Compare per-step wall time from the W&B
history, grouping steps by ``(step // BLOCK) % 2``.
"""

import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_step_rc  # noqa: E402  (applies profile_step's instrumentation)
from profile_step_rc import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.train.loss import (  # noqa: E402
    ModalityPatchDiscriminationMaskedNegativesVec,
)
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModule,
)

BLOCK = 50
_STEP = {"value": 0}

_orig_train_batch = LatentMIMTrainModule.train_batch


@functools.wraps(_orig_train_batch)
def _tracking_train_batch(self, batch, dry_run: bool = False):  # noqa: ANN001, ANN202
    _STEP["value"] = self.trainer.global_step
    return _orig_train_batch(self, batch, dry_run)


LatentMIMTrainModule.train_batch = _tracking_train_batch

_grouped_compute = ModalityPatchDiscriminationMaskedNegativesVec.compute


def _per_modality_compute(self, predictions, targets, **kwargs):  # noqa: ANN001, ANN202
    """The pre-grouping implementation: one modality at a time."""
    modality_preds, modality_masks = predictions.flatten_tokens_and_masks_per_modality()
    modality_targets = targets.flatten_tokens_and_masks_per_modality()[0]
    total_loss = 0
    for preds, masks, tgts, modality in zip(
        modality_preds, modality_masks, modality_targets, targets.modalities
    ):
        loss = self._compute_modality_loss_parallel(preds, masks, tgts, modality)
        if self.modality_weights is not None:
            loss = loss * self.modality_weights.get(modality, 1.0)
        total_loss += loss
    return self.weight * total_loss


def _interleaved_compute(self, predictions, targets, **kwargs):  # noqa: ANN001, ANN202
    if (_STEP["value"] // BLOCK) % 2 == 0:
        return _grouped_compute(self, predictions, targets, **kwargs)
    return _per_modality_compute(self, predictions, targets, **kwargs)


ModalityPatchDiscriminationMaskedNegativesVec.compute = _interleaved_compute


def build_trainer_config(common: CommonComponents):
    """profile_step_rc's trainer with the torch profiler off."""
    trainer_config = profile_step_rc.build_trainer_config(common)
    trainer_config.callbacks["profiler"].enabled = False
    return trainer_config


if __name__ == "__main__":
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )
