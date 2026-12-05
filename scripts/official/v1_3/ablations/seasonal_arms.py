"""Shared builders for the eight seasonal-embedding runs (card t-t643dy).

Every run starts from the released OlmoEarth-v1.3-Base recipe (``rc_ld1_pixtgt_pix512``)
and adds the seasonal distillation loss (``olmoearth_pretrain/nn/seasonal.py``): the
student sees a year prefix and its 128-d register student (``student_detach=False``,
so it trains the encoder) is the stored seasonal embedding; 78 per-range heads map it
to the frozen v1.3 teacher's embedding of each month range.

* ``new_all``      (R1): all ranges inside the prefix, linear heads.
* ``new_prefix``   (R2): prefix ranges ``[0, Y]`` only.
* ``compat_all``   (R3): + heads also decode the annual store, full-year tie.
* ``compat_prefix``(R4): compat, prefix ranges only.
* ``compat_mlp``   (R5): compat, one conditioned MLP head instead of 78 linear maps.
* ``new_causal``   (R6): temporal-causal student; one pass reads every prefix.
* ``ft_mim``       (R7): v1.3 init, full v1.3 losses on the masked batch + seasonal.
* ``scratch_mim``  (R8): v1.3 recipe from scratch + seasonal (teacher still v1.3).

R1-R6 are pure distillation from v1.3 init (no decoder pass) on 16 px crops at ps2 with
all 12 timesteps; R7-R8 keep the release data pipeline and add the seasonal loss on a
16 px centre crop of each batch. In R7/R8 the v1.3 register-distillation head is off:
the student readout is trained by the seasonal loss instead. All runs: 667,200 steps,
the release schedule, the step-0 holdout samples excluded.
"""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import build_dataloader_config as _base_build_dataloader_config
from base import build_dataset_config as _base_build_dataset_config
from base import build_visualize_config
from olmo_core.train.common import Duration
from rc_ld1_pixtgt_pix512 import (
    build_model_config as build_release_model_config,
)
from rc_ld1_pixtgt_pix512_sized import (
    build_common_components,
    build_sized_trainer_config,
)
from rc_ld1_pixtgt_pix512_sized import (
    build_train_module_config as build_release_train_module_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main
from olmoearth_pretrain.nn.seasonal import SEASONAL_MODALITIES, SeasonalConfig

RELEASE_STEPS = 667200
# H5 indices minus the 30,000 step-0 holdout samples (holdout_idx.npy next to it).
TRAIN_KEEP_IDX = "/weka/dfive-default/favyen/seasonal_emb/data/train_keep_idx.npy"
# Distillation crops: 8 x 8 tokens at ps2 = 16 px (production's Searchlight box), all
# 12 timesteps (time-first draw with an overwhelming bias toward the full sequence).
DISTILL_PATCH_SIZE = 2
DISTILL_HW_P = 8
DISTILL_TEMPORAL_BIAS = 200.0
MIM_RANK_MICROBATCH_SIZE = 32
# 12-timestep distill crops (2304 tokens) OOM at the release microbatch of 64.
DISTILL_RANK_MICROBATCH_SIZE = 32


@dataclass
class SeasonalArm:
    """What one run changes."""

    seasonal: SeasonalConfig
    causal_encoder: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


ARMS: dict[str, SeasonalArm] = {
    "new_all": SeasonalArm(SeasonalConfig()),
    "new_prefix": SeasonalArm(SeasonalConfig(prefix_only=True)),
    "compat_all": SeasonalArm(SeasonalConfig(compat=True)),
    "compat_prefix": SeasonalArm(SeasonalConfig(compat=True, prefix_only=True)),
    "compat_mlp": SeasonalArm(SeasonalConfig(compat=True, head="mlp")),
    "new_causal": SeasonalArm(SeasonalConfig(causal=True), causal_encoder=True),
    "ft_mim": SeasonalArm(SeasonalConfig(mim=True)),
    "scratch_mim": SeasonalArm(
        SeasonalConfig(mim=True, init_student_from_teacher=False)
    ),
}


def make_arm(arm: str, module_path: str) -> SimpleNamespace:
    """Builders for ``arm`` (see the module docstring)."""
    spec = ARMS[arm]
    seasonal = spec.seasonal
    distill = not seasonal.mim

    def build_model_config(common: CommonComponents):
        config = build_release_model_config(common)
        config.seasonal_config = replace(seasonal)
        perceiver = config.encoder_config.perceiver_config
        assert perceiver is not None
        perceiver.student_detach = False
        if spec.causal_encoder:
            config.encoder_config.temporal_causal = True
        if seasonal.mim:
            # The student readout is trained by the seasonal loss, not distilled
            # from the registers.
            config.register_distillation_head_config = None
        return config

    def build_train_module_config(common: CommonComponents):
        config = build_release_train_module_config(common)
        if seasonal.mim:
            # The seasonal teacher/student passes on top of the release losses OOM
            # at 64 on an H100 (first launch 2026-12-05); same global batch.
            config.rank_microbatch_size = MIM_RANK_MICROBATCH_SIZE
        else:
            config.rank_microbatch_size = DISTILL_RANK_MICROBATCH_SIZE
        return config

    def build_dataloader_config(common: CommonComponents):
        config = _base_build_dataloader_config(common)
        if distill:
            config.min_patch_size = DISTILL_PATCH_SIZE
            config.max_patch_size = DISTILL_PATCH_SIZE
            config.sampled_hw_p_list = [DISTILL_HW_P]
            config.min_tokens_per_instance = 0
            config.time_priority_prob = 1.0
            config.temporal_bias = DISTILL_TEMPORAL_BIAS
            # Count the model's band groups (one per sensor) against the budget. With
            # the default groups (S2 3, Landsat 2, S1 1) max_t is 3072 // 384 = 8, so
            # periods 8-11 never appear and their range heads never train.
            config.tokenization_config = build_release_model_config(
                common
            ).encoder_config.tokenization_config
        return config

    def build_dataset_config(common: CommonComponents):
        config = _base_build_dataset_config(common)
        config.filter_idx_file = TRAIN_KEEP_IDX
        if distill:
            # The seasonal passes only encode the annual store's three sensors.
            config.training_modalities = [
                m for m in config.training_modalities if m in SEASONAL_MODALITIES
            ]
        return config

    def build_trainer_config(common: CommonComponents):
        config = build_sized_trainer_config(common, module_path)
        config.max_duration = Duration.steps(RELEASE_STEPS)
        return config

    def run() -> None:
        main(
            common_components_builder=build_common_components,
            model_config_builder=build_model_config,
            train_module_config_builder=build_train_module_config,
            dataset_config_builder=build_dataset_config,
            dataloader_config_builder=build_dataloader_config,
            trainer_config_builder=build_trainer_config,
            visualize_config_builder=build_visualize_config,
        )

    return SimpleNamespace(
        spec=spec,
        build_common_components=build_common_components,
        build_model_config=build_model_config,
        build_train_module_config=build_train_module_config,
        build_dataloader_config=build_dataloader_config,
        build_dataset_config=build_dataset_config,
        build_trainer_config=build_trainer_config,
        run=run,
    )
