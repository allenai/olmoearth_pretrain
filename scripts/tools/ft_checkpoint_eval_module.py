"""``TRAIN_SCRIPT_PATH`` module for evaluating a pretraining checkpoint by its own config.json.

Use with ``full_eval_sweep_finetune --checkpoint_path <step dir> --load_arch_from_checkpoint``:
the harness rebuilds the architecture from ``<step dir>/config.json`` and loads the weights
from ``--trainer.load_path``; the train module (which holds the model while the weights
load) is rebuilt from the same config.json. This module exists for recipes whose own
scripts do not import on this branch (e.g. the efficient-model arms'
``scripts/official/ft_efficient/*.py``, which import ``v1_3/base.py``).
"""

import json
from typing import Any

from upath import UPath

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.internal.all_evals import _load_path_from_argv
from olmoearth_pretrain.train.train_module.train_module import _strip_unknown_fields


def _checkpoint_config() -> dict:
    load_path = _load_path_from_argv()
    if load_path is None:
        raise ValueError("ft_checkpoint_eval_module needs --trainer.load_path")
    return json.loads((UPath(load_path) / "config.json").read_text())


def build_model_config(common: Any) -> Any:
    """Never used with --load_arch_from_checkpoint; fail loudly if reached."""
    raise ValueError(
        "ft_checkpoint_eval_module needs --load_arch_from_checkpoint and a checkpoint "
        "with config.json"
    )


# Loss configs lose their "type" key in the saved config.json (LossConfig.build pops it
# before ConfigSaverCallback writes the config). Fine-tuning never builds a loss from the
# train module, but the train module's __init__ does, so restore the types the efficient-
# model recipes use (v1_2/base.py latent loss; ft_efficient/conv_skip_mae.py MAE loss).
_DEFAULT_LOSS_TYPES = {
    "loss_config": "modality_patch_discrimination_masked_negatives_vec",
    "mae_loss_config": "mae",
}


def _restore_loss_types(train_module: dict) -> dict:
    for key, loss_type in _DEFAULT_LOSS_TYPES.items():
        inner = (train_module.get(key) or {}).get("loss_config")
        if isinstance(inner, dict) and "type" not in inner:
            inner["type"] = loss_type
    return train_module


def build_train_module_config(common: Any) -> Any:
    """The checkpoint's own train module config (fields unknown to this branch dropped)."""
    tm = _restore_loss_types(_checkpoint_config()["train_module"])
    cfg = Config.from_dict(_strip_unknown_fields(tm))
    cfg.compile_model = False
    return cfg
