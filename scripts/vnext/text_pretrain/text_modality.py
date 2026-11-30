r"""Text as a modality of the published v1.3 (design: 2026-11-21-piperw-text-modality/DESIGN.md).

text_emb (data/text_embedding.py: each labelled pixel's EmbeddingGemma embedding, 64 PCA
channels) is added to the encoder and decoder, on the labels-only data of
labels_bank_finetune_clean.py (551k open-set bank, clean split). There is no text head:
text is only a modality, trained by v1.3's own latent-MIM loss. The published weights are
frozen; LoRA on the encoder blocks, the new text_emb patch embedding and the decoder train.

Arms (TEXT_MODALITY_ARM, read at config time):
  decode: text_emb is a decode-only target, like v1.3's maps.
  input:  text_emb is also an encoder input (random_time_with_decode_text_input): an
          instance seeing text drops the label-layer maps from its targets, and 10% of
          instances with text see text only.

TEXT_MODALITY_ARM=decode python scripts/vnext/text_pretrain/text_modality.py launch text_modality_decode_lora ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import labels_bank_finetune_clean as data  # noqa: E402
import labels_finetune as base  # noqa: E402
from clean import TEXT_HOLDOUT_SPEC  # noqa: E402
from finetune import WARMUP  # noqa: E402
from olmo_core.launch.beaker import BeakerEnvVar  # noqa: E402
from olmo_core.optim import AdamWConfig  # noqa: E402
from olmo_core.optim.scheduler import CosWithWarmup  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import (  # noqa: E402
    CommonComponents,
    SubCmd,
    main,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.nn.lora import LoRAConfig  # noqa: E402
from olmoearth_pretrain.train.masking import MaskingConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

ARM = os.environ.get("TEXT_MODALITY_ARM", "decode")
assert ARM in ("decode", "input"), ARM
TEXT_EMB_DIR = (
    "/weka/dfive-default/agent/piperbots/2026-11-21-piperw-text-modality/text_emb_table"
)
TEXT_EMB = Modality.TEXT_EMB.name
LR = 2e-4
TRAINABLE = [r"^encoder\.patch_embeddings\..*text_emb", r"^decoder\."]


def build_common_components(
    script: str, cmd: SubCmd, run_name: str, cluster: str, overrides: list[str]
) -> CommonComponents:
    """The fine-tune's components; the Beaker job gets TEXT_MODALITY_ARM, read at config time."""
    common = base.build_common_components(script, cmd, run_name, cluster, overrides)
    if common.launch is not None:
        common.launch.env_vars.append(BeakerEnvVar(name="TEXT_MODALITY_ARM", value=ARM))
    return common


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The published v1.3 with text_emb, no text head, LoRA on the encoder blocks."""
    config = base.build_model_config(common)
    config.text_head_config = None
    for side in (config.encoder_config, config.decoder_config):
        side.supported_modality_names = [*side.supported_modality_names, TEXT_EMB]
    config.lora_config = LoRAConfig()
    config.trainable_patterns = TRAINABLE
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """labels_bank_finetune_clean.py's datasets, each deriving text_emb from text_label."""
    config = data.build_dataset_config(common)
    for dataset in config.dataset_configs:
        dataset.training_modalities = [*dataset.training_modalities, TEXT_EMB]
        dataset.text_emb_dir = TEXT_EMB_DIR
        assert dataset.text_holdout_spec == TEXT_HOLDOUT_SPEC
    return config


def with_text_emb(masking: MaskingConfig) -> None:
    """The arm's masking: text_emb decode-only, or the text-input strategy."""
    strategy = dict(masking.strategy_config)
    if ARM == "decode":
        strategy["only_decode_modalities"] = [
            *strategy["only_decode_modalities"],
            TEXT_EMB,
        ]
    else:
        strategy["type"] = "random_time_with_decode_text_input"
    masking.strategy_config = strategy


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """The fine-tune dataloader, whose workers mask with the arm's masking."""
    config = base.build_dataloader_config(common)
    assert config.masking_config is not None and config.masking_config_b is None
    with_text_emb(config.masking_config)
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """The fine-tune train module at the LoRA rate, text_emb in the masking and loss."""
    config = base.build_train_module_config(common)
    config.optim_config = AdamWConfig(
        lr=LR, weight_decay=config.optim_config.weight_decay, fused=True
    )
    config.scheduler = CosWithWarmup(warmup=WARMUP)
    with_text_emb(config.masking_config)
    loss = dict(config.loss_config.loss_config)
    loss["mask_negatives_for_modalities"] = [
        *loss["mask_negatives_for_modalities"],
        TEXT_EMB,
    ]
    config.loss_config.loss_config = loss
    return config


if __name__ == "__main__":
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=base.build_trainer_config,
        visualize_config_builder=base.build_visualize_config,
    )
