"""Shared builders for the ten Strata-loss arms on the released v1.3 Base (card t-fb89zv).

Every arm is ``rc_ld1_pixtgt_pix512`` (the OlmoEarth-v1.3-Base recipe) plus ONE change,
and every arm also keeps a slow EMA copy of the encoder (``slow_ema_decay``, never used
in training) so the EMA-of-weights checkpoint can be scored afterwards:

* ``ctrl_s1``: nothing else; new init and data seeds (seed-noise control).
* ``split``: time-block view -> EMA full-view teacher (``SplitInvarianceConfig``).
* ``tblock_mim``: time-masked instances decode one contiguous 1-4 timestep span.
* ``aef_distill``: register head regresses AEF (the H5's ``gse``) with 1 - cos.
* ``tess_distill``: same for TESSERA v2 Large from Strata's cache (30% of samples).
* ``multi_distill``: both heads.
* ``tess_map``: TESSERA as one more decode-only map modality instead of a head: it joins
  the model's modalities, so the decoder predicts it and the patch-discrimination loss
  scores it against the frozen random-projection target encoder, like worldcover.
* ``resid_rec``: L1 head on decoded S2/S1/Landsat tokens -> temporal residual.
* ``mixup``: slot mixup with the cell half a crop away (``MixupConfig``).
* ``cropover``: cropland-heavy samples x3 per epoch, schedule pinned to 667,200 steps.

Each arm script calls :func:`make_arm` and re-exports the builders by name: in-loop eval
jobs import the script from ``MODULE_PATH`` and look up ``build_common_components``,
``build_model_config``, ``build_train_module_config`` and ``build_trainer_config``.
Implementation: ``olmoearth_pretrain/nn/strata_losses.py``.
"""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import (
    build_dataloader_config as _base_build_dataloader_config,
)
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

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.internal.experiment import CommonComponents, main
from olmoearth_pretrain.nn.strata_losses import (
    MixupConfig,
    ResidRecConfig,
    SplitInvarianceConfig,
)
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionModalityConfig,
    SupervisionTaskType,
)

SLOW_EMA_DECAY = 0.9998
RELEASE_STEPS = 667200
SESSION_DATA = "/weka/dfive-default/agent/favyen/2026-11-28-favyen-strata-losses-for-olmoearth/data"
TESSERA_CACHE_DIR = "/weka/dfive-default/favyen/strata/teacher_cache/tessera_v2_large"
TESSERA_INDEX_FILE = f"{SESSION_DATA}/tessera_sid_by_oe_index.npy"
CROPLAND_IDX_FILE = f"{SESSION_DATA}/cropland_oversample_idx.npy"
CTRL_INIT_SEED = 1
CTRL_DATA_SEED = 1


@dataclass
class ArmSpec:
    """What one arm changes."""

    split: SplitInvarianceConfig | None = None
    mixup: MixupConfig | None = None
    resid_rec: ResidRecConfig | None = None
    time_block: list[int] | None = None
    distill: tuple[str, ...] = ()
    # Extra decode-only map modalities (model + dataset + masking; no supervision head).
    map_modalities: tuple[str, ...] = ()
    oversample_factor: int = 1
    new_seeds: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


ARMS: dict[str, ArmSpec] = {
    "ctrl_s1": ArmSpec(new_seeds=True),
    "split": ArmSpec(split=SplitInvarianceConfig()),
    "tblock_mim": ArmSpec(time_block=[1, 4]),
    "aef_distill": ArmSpec(distill=(Modality.GSE.name,)),
    "tess_distill": ArmSpec(distill=(Modality.TESSERA_V2.name,)),
    "multi_distill": ArmSpec(distill=(Modality.GSE.name, Modality.TESSERA_V2.name)),
    "resid_rec": ArmSpec(resid_rec=ResidRecConfig()),
    "mixup": ArmSpec(mixup=MixupConfig()),
    "cropover": ArmSpec(oversample_factor=3),
    "tess_map": ArmSpec(map_modalities=(Modality.TESSERA_V2.name,)),
}

# 1 - cos heads on the register grid; GSE is stored (aef + 1) * 8192 and normalized
# by / 16384, so the unit AEF vector is (x - 0.5) * 2.
DISTILL_HEADS = {
    Modality.GSE.name: SupervisionModalityConfig(
        task_type=SupervisionTaskType.REGRESSION,
        num_output_channels=Modality.GSE.num_bands,
        weight=1.0,
        regression_loss_type="cos",
        cos_target_offset=0.5,
    ),
    Modality.TESSERA_V2.name: SupervisionModalityConfig(
        task_type=SupervisionTaskType.REGRESSION,
        num_output_channels=Modality.TESSERA_V2.num_bands,
        weight=1.0,
        regression_loss_type="cos",
    ),
}


def _add_decode_only(masking_config, names: tuple[str, ...], time_block):
    """Copy of a masking config with extra decode-only modalities / a time block."""
    strategy = dict(masking_config.strategy_config)
    if names:
        strategy["only_decode_modalities"] = list(
            strategy["only_decode_modalities"]
        ) + [n for n in names if n not in strategy["only_decode_modalities"]]
    if time_block is not None:
        assert strategy["type"] == "random_time_with_decode", strategy["type"]
        strategy["time_block"] = list(time_block)
    return replace(masking_config, strategy_config=strategy)


def make_arm(arm: str, module_path: str) -> SimpleNamespace:
    """Builders for ``arm`` (see the module docstring)."""
    spec = ARMS[arm]

    def build_model_config(common: CommonComponents):
        config = build_release_model_config(common)
        config.slow_ema_decay = SLOW_EMA_DECAY
        config.split_invariance_config = spec.split
        config.mixup_config = spec.mixup
        config.resid_rec_config = spec.resid_rec
        if spec.distill:
            sup = config.supervision_head_config
            assert sup is not None
            for name in spec.distill:
                sup.modality_configs[name] = DISTILL_HEADS[name]
        return config

    def build_train_module_config(common: CommonComponents):
        config = build_release_train_module_config(common)
        decode_only = spec.distill + spec.map_modalities
        if decode_only or spec.time_block is not None:
            config.masking_config = _add_decode_only(
                config.masking_config, decode_only, spec.time_block
            )
        return config

    def build_dataloader_config(common: CommonComponents):
        config = _base_build_dataloader_config(common)
        decode_only = spec.distill + spec.map_modalities
        if decode_only or spec.time_block is not None:
            config.masking_config = _add_decode_only(
                config.masking_config, decode_only, spec.time_block
            )
        if spec.new_seeds:
            config.seed = CTRL_DATA_SEED
        return config

    def build_dataset_config(common: CommonComponents):
        config = _base_build_dataset_config(common)
        if spec.distill:
            config.training_modalities = list(config.training_modalities) + list(
                spec.distill
            )
        if Modality.TESSERA_V2.name in spec.distill + spec.map_modalities:
            config.tessera_cache_dir = TESSERA_CACHE_DIR
            config.tessera_index_file = TESSERA_INDEX_FILE
        if spec.oversample_factor > 1:
            config.oversample_idx_file = CROPLAND_IDX_FILE
            config.oversample_factor = spec.oversample_factor
        return config

    def build_trainer_config(common: CommonComponents):
        config = build_sized_trainer_config(common, module_path)
        # The release ran 300 epochs = 667,200 steps; pin it so an oversampled
        # (longer) epoch keeps the same schedule.
        config.max_duration = Duration.steps(RELEASE_STEPS)
        return config

    def build_common(script, cmd, run_name, cluster, overrides):
        common = build_common_components(script, cmd, run_name, cluster, overrides)
        # Map modalities join the model's modality list (patch embeddings, decoder,
        # target encoder); the dataset config and token exits derive from it.
        for name in spec.map_modalities:
            if name not in common.training_modalities:
                common.training_modalities = list(common.training_modalities) + [name]
        return common

    def run() -> None:
        main(
            common_components_builder=build_common,
            model_config_builder=build_model_config,
            train_module_config_builder=build_train_module_config,
            dataset_config_builder=build_dataset_config,
            dataloader_config_builder=build_dataloader_config,
            trainer_config_builder=build_trainer_config,
            visualize_config_builder=build_visualize_config,
        )

    return SimpleNamespace(
        spec=spec,
        build_common_components=build_common,
        build_model_config=build_model_config,
        build_train_module_config=build_train_module_config,
        build_dataloader_config=build_dataloader_config,
        build_dataset_config=build_dataset_config,
        build_trainer_config=build_trainer_config,
        run=run,
    )
