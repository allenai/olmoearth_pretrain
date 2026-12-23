"""Check that an eval module rebuilds a checkpoint's model exactly, on CPU.

    python scripts/fast_recipe/verify_ckpt_load.py MODULE CKPT_STEP_DIR [CKPT_STEP_DIR ...]
        [--source-dcp SRC_STEP_DIR ...]

For each step dir (``weights.pth``, as convert_legacy_checkpoint.py writes, or a DCP
``model_and_optim/``):

* builds ``MODULE.build_model_config(common).build()`` the way checkpoint_sweep_evals.py
  does, and loads the weights with ``strict=True`` (``weights.pth``), so any missing or
  unexpected key or shape mismatch fails;
* compares the module's model config with the step dir's ``config.json`` ``model``
  block, field by field (encoder fields must match; other differences are listed);
* with ``--source-dcp``, lists the source DCP's ``model.*`` keys that the conversion
  did not carry (expected: only ``slow_ema_encoder.*`` for the Strata-losses arms).
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from olmoearth_pretrain.internal.all_evals import load_user_module
from olmoearth_pretrain.internal.common import (
    build_common_components as default_common,
)


def _diff(a, b, path: str, out: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted((set(a) | set(b)) - {"_CLASS_"}):
            _diff(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}.{k}", out)
    elif a != b:
        out.append(f"{path}: checkpoint={str(a)[:80]} module={str(b)[:80]}")


def main() -> int:
    """Verify each step dir; exit 1 on any failure."""
    p = argparse.ArgumentParser()
    p.add_argument("module")
    p.add_argument("steps", nargs="+", type=Path)
    p.add_argument("--source-dcp", nargs="*", type=Path, default=[])
    a = p.parse_args()

    mod = load_user_module(a.module)
    common = getattr(mod, "build_common_components", default_common)(
        a.module, "evaluate", "verify_load", "local", []
    )
    model_config = mod.build_model_config(common)
    mine = model_config.as_config_dict()
    bad = 0
    for step in a.steps:
        model = model_config.build()
        weights = step / "weights.pth"
        state = torch.load(weights, map_location="cpu", weights_only=True)
        result = model.load_state_dict(state, strict=True)
        n_params = sum(t.numel() for t in model.state_dict().values())
        print(
            f"{step}: strict load OK ({len(state)} tensors, {n_params / 1e6:.1f}M values; "
            f"missing {len(result.missing_keys)}, unexpected {len(result.unexpected_keys)})"
        )
        cfg = step / "config.json"
        if cfg.exists():
            diffs: list[str] = []
            _diff(json.loads(cfg.read_text())["model"], mine, "model", diffs)
            enc = [d for d in diffs if d.startswith("model.encoder_config")]
            for d in diffs:
                print(f"   config diff{' (ENCODER)' if d in enc else ''}: {d}")
            if enc:
                bad += 1
    for src in a.source_dcp:
        from torch.distributed.checkpoint import FileSystemReader

        stored = FileSystemReader(str(src / "model_and_optim")).read_metadata()
        keys = [k for k in stored.state_dict_metadata if k.startswith("model.")]
        counts: dict[str, int] = {}
        for k in keys:
            counts[k.split(".")[1]] = counts.get(k.split(".")[1], 0) + 1
        built: dict[str, int] = {}
        for k in model_config.build().state_dict():
            built[k.split(".")[0]] = built.get(k.split(".")[0], 0) + 1
        print(f"{src}: DCP model.* tensors per top-level module {counts}")
        print(f"   rebuilt model's tensors per top-level module {built}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
