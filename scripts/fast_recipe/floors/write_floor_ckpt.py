"""Write a floor module's untrained model as a final-eval checkpoint.

    python scripts/fast_recipe/floors/write_floor_ckpt.py <module> <out_dir> [--seed 0]

Builds ``<module>``'s ``build_model_config`` under ``seed_all(seed)`` and saves the
model's full state dict (parameters and persistent buffers, e.g. a floor's random
projections) to ``<out_dir>/step0/weights.pth``: the flat-weights format
``checkpoint_sweep_evals.evaluate_checkpoints`` loads with ``model.load_state_dict``
when a step has no ``model_and_optim/``. Then

    REPO=... bash scripts/fast_recipe/launch_final_evals.sh <out_dir> 0 <module> <prefix>

scores it. A manifest (module, commit, seed, tensor count, sha256) goes beside it.
"""

import argparse
import hashlib
import json
import subprocess  # nosec
import sys
from pathlib import Path

import torch
from olmo_core.utils import seed_all

from olmoearth_pretrain.internal.all_evals import load_user_module
from olmoearth_pretrain.internal.common import (
    build_common_components as default_common,
)


def main() -> int:
    """Build, save, and describe the checkpoint."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("module", help="repo-relative floor module path")
    p.add_argument("out_dir", help="checkpoint dir; step0/weights.pth is written in it")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    mod = load_user_module(a.module)
    build_common = getattr(mod, "build_common_components", default_common)
    common = build_common(a.module, "evaluate", "floor_ckpt", "local", [])
    model_config = mod.build_model_config(common)
    seed_all(a.seed)
    model = model_config.build()
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}

    step = Path(a.out_dir) / "step0"
    step.mkdir(parents=True, exist_ok=True)
    path = step / "weights.pth"
    torch.save(state, path)
    # Round trip: a fresh build must accept the file strictly, as the eval job's will.
    seed_all(a.seed + 1)
    model_config.build().load_state_dict(torch.load(path, weights_only=True))

    commit = subprocess.run(  # nosec B603 B607 - fixed git command
        ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    manifest = {
        "module": a.module,
        "commit": commit,
        "seed": a.seed,
        "model_config": model_config.as_config_dict(),
        "tensors": len(state),
        "numel": sum(v.numel() for v in state.values()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (Path(a.out_dir) / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {path}: {manifest['tensors']} tensors, {manifest['numel']:,} values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
