"""Initialise a model from another pretraining checkpoint (a warm start).

Every tensor of the source checkpoint's model with the same name and shape is copied.
An ``AttentionPooler`` that is deeper than the source's gets the source's
``[read -> self-attend]`` layers as its first layers: a depth-1 source keeps a single
shared ``input_norm``, which becomes the first of the per-depth ``input_norms``. The
extra layers keep their fresh initialisation, except that the output projection of
each residual branch (``attn.proj``, ``mlp.fc2``) is zeroed, so the extra layers start
as the identity and the warm-started model computes exactly what the source does.

The warm start is applied when the train module is built, before the optimizer is
created. On a resume the trainer then loads the run's own checkpoint over it.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor, nn

logger = logging.getLogger(__name__)

POOLER_PREFIX = "encoder.attention_pooler."
# A depth-1 pooler's shared norm -> the first per-depth norm of a deeper pooler.
RENAMES = {
    f"{POOLER_PREFIX}input_norm.weight": f"{POOLER_PREFIX}input_norms.0.weight",
    f"{POOLER_PREFIX}input_norm.bias": f"{POOLER_PREFIX}input_norms.0.bias",
}


@dataclass
class WarmStartReport:
    """What a warm start did, by state-dict key."""

    copied: list[str] = field(default_factory=list)
    shape_mismatch: list[str] = field(default_factory=list)
    not_in_source: list[str] = field(default_factory=list)
    unused_source: list[str] = field(default_factory=list)
    zeroed: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """One line for the log."""
        return (
            f"copied {len(self.copied)}, shape mismatch {len(self.shape_mismatch)}, "
            f"not in source {len(self.not_in_source)}, unused source "
            f"{len(self.unused_source)}, zeroed {len(self.zeroed)}"
        )


def _zero_branch_outputs(block: nn.Module, prefix: str) -> list[str]:
    """Zero the output projection of both residual branches of a ``Block``."""
    zeroed = []
    for name in ("attn.proj", "mlp.fc2"):
        layer = block.get_submodule(name)
        assert isinstance(layer, nn.Linear)
        nn.init.zeros_(layer.weight)
        zeroed.append(f"{prefix}.{name}.weight")
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
            zeroed.append(f"{prefix}.{name}.bias")
    return zeroed


def warm_start_from_state_dict(
    model: nn.Module, source: dict[str, Tensor]
) -> WarmStartReport:
    """Copy the matching tensors of ``source`` into ``model`` (see the module doc)."""
    report = WarmStartReport()
    target = model.state_dict()
    source = dict(source)
    for old, new in RENAMES.items():
        if old in source and old not in target and new in target:
            source[new] = source.pop(old)
    to_load = {}
    for key, value in target.items():
        if key not in source:
            report.not_in_source.append(key)
        elif source[key].shape != value.shape:
            report.shape_mismatch.append(key)
        else:
            to_load[key] = source[key]
            report.copied.append(key)
    report.unused_source = [k for k in source if k not in target]
    model.load_state_dict(to_load, strict=False)

    # Pooler layers the source does not have start as the identity.
    pooler = getattr(getattr(model, "encoder", None), "attention_pooler", None)
    if pooler is not None:
        copied = set(report.copied)
        for kind in ("read_blocks", "self_attn_blocks"):
            for i, block in enumerate(getattr(pooler, kind)):
                prefix = f"{POOLER_PREFIX}{kind}.{i}"
                if not any(k.startswith(prefix + ".") for k in copied):
                    report.zeroed += _zero_branch_outputs(block, prefix)
    return report


def warm_start_from_checkpoint(
    model: nn.Module, checkpoint_dir: str | Path
) -> WarmStartReport:
    """Warm-start ``model`` from the model of a pretraining checkpoint directory."""
    from olmoearth_pretrain.model_loader import load_pretrain_checkpoint

    source_model = load_pretrain_checkpoint(checkpoint_dir)
    source = {k: v.detach().clone() for k, v in source_model.state_dict().items()}
    del source_model
    with torch.no_grad():
        report = warm_start_from_state_dict(model, source)
    logger.info(f"Warm start from {checkpoint_dir}: {report.summary()}")
    if report.shape_mismatch:
        logger.warning(f"Warm start shape mismatches: {report.shape_mismatch}")
    return report
