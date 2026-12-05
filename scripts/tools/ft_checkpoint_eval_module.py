"""``TRAIN_SCRIPT_PATH`` module for evaluating a pretraining checkpoint by its own config.json.

Use with ``full_eval_sweep_finetune --checkpoint_path <step dir> --load_arch_from_checkpoint``:
the harness rebuilds the architecture from ``<step dir>/config.json`` and loads the weights
from ``--trainer.load_path``. This module only satisfies the harness's import contract, for
recipes whose own scripts do not import on this branch (e.g. the efficient-model arms'
``scripts/official/ft_efficient/*.py``, which import ``v1_3/base.py``).
"""

from typing import Any


def build_model_config(common: Any) -> Any:
    """Never used with --load_arch_from_checkpoint; fail loudly if reached."""
    raise ValueError(
        "ft_checkpoint_eval_module needs --load_arch_from_checkpoint and a checkpoint "
        "with config.json"
    )
