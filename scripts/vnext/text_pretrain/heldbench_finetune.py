r"""Fine-tune and LoRA arms on the new captions, clean split + benchmark val/test holdout.

The published-v1.3 counterparts of the from-scratch arms labels_heldbench_clean.py,
captions_clean.py and captions_labels_clean.py: the same data, head and holdout, finetune.py's
schedule (50k steps, backbone 2e-5, head 1e-3). The LoRA arm keeps v1.3 frozen but for LoRA
on the encoder blocks, the decoder and the text head (text_modality.py's rate, 2e-4; head 1e-3).
"""

from collections.abc import Callable

import text_mix as common_base
from finetune import HEAD_LR, STEPS, WARMUP, from_published
from finetune import build_train_module_config as finetune_train_module
from frozen import shorten
from olmo_core.optim import AdamWConfig, OptimGroupOverride
from olmo_core.optim.scheduler import CosWithWarmup
from olmo_core.train.config import TrainerConfig

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig
from olmoearth_pretrain.internal.experiment import CommonComponents, main
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.nn.lora import LoRAConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)

LORA_LR = 2e-4
LORA_TRAINABLE = [r"^decoder\.", r"^text_head\."]

ModelBuilder = Callable[[CommonComponents], LatentMIMConfig]
DatasetBuilder = Callable[
    [CommonComponents], OlmoEarthDatasetConfig | OlmoEarthConcatDatasetConfig
]


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """text_mix.py's trainer, run for the fine-tuning schedule."""
    return shorten(common_base.build_trainer_config(common), STEPS)


def lora(config: LatentMIMConfig) -> LatentMIMConfig:
    """Published v1.3 with LoRA on the encoder; LoRA, decoder and text head train."""
    config = from_published(config)
    config.lora_config = LoRAConfig()
    config.trainable_patterns = LORA_TRAINABLE
    return config


def lora_train_module(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """The fine-tune train module at the LoRA rate, the head at HEAD_LR."""
    config = finetune_train_module(common)
    config.optim_config = AdamWConfig(
        lr=LORA_LR,
        weight_decay=config.optim_config.weight_decay,
        fused=True,
        group_overrides=[
            OptimGroupOverride(params=["text_head.*"], opts={"lr": HEAD_LR})
        ],
    )
    config.scheduler = CosWithWarmup(warmup=WARMUP)
    return config


def run(model: ModelBuilder, dataset: DatasetBuilder, use_lora: bool = False) -> None:
    """Fine-tune (or LoRA) the given arm's model on its data."""
    wrap = lora if use_lora else from_published
    main(
        common_components_builder=common_base.build_common_components,
        model_config_builder=lambda common: wrap(model(common)),
        train_module_config_builder=lora_train_module
        if use_lora
        else finetune_train_module,
        dataset_config_builder=dataset,
        dataloader_config_builder=common_base.build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=common_base.build_visualize_config,
    )
