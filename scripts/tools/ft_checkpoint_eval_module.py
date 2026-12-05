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


def build_train_module_config(common: Any) -> Any:
    """The checkpoint's own train module config (fields unknown to this branch dropped)."""
    cfg = Config.from_dict(_strip_unknown_fields(_checkpoint_config()["train_module"]))
    cfg.compile_model = False
    return cfg
