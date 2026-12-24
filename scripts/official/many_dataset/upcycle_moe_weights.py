r"""Sparse-upcycle a dense ``weights.pth`` to the MoE encoder of arm R7.

Every MoE block's experts get copies of the block's dense MLP (``nn/moe.py``
``upcycle_state_dict``), each router a fresh near-uniform init (seeded); every other
tensor passes through unchanged. The output loads with ``init_weights_path`` into a
model built with the same :class:`~olmoearth_pretrain.nn.moe.MoEConfig` (the
loader rejects any key or shape mismatch). A ``config.json`` next to the input is
copied with the ``moe_config`` added to its encoder config.

Usage::

    python scripts/official/many_dataset/upcycle_moe_weights.py \
        --src /weka/.../md_train_init/release_v13_step667200 \
        --dst /weka/.../md_moe_init/release_v13_step667200_e8k2_last6 \
        --num-experts 8 --top-k 2 --layers 6,7,8,9,10,11
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from olmoearth_pretrain.nn.moe import (  # noqa: E402
    MoEConfig,
    MoEMlp,
    upcycle_state_dict,
)

logger = logging.getLogger(__name__)


def moe_model_state(
    dense: dict[str, torch.Tensor],
    moe: MoEConfig,
    depth: int,
    seed: int,
    prefix: str = "encoder.blocks",
) -> dict[str, torch.Tensor]:
    """State-dict entries (expert shapes + seeded routers) of the MoE layers."""
    out: dict[str, torch.Tensor] = {}
    for i in moe.layer_indices(depth):
        p = f"{prefix}.{i}.mlp"
        w1 = dense[f"{p}.fc1.weight"]
        torch.manual_seed(seed + i)
        layer = MoEMlp(
            in_features=w1.shape[1],
            hidden_features=w1.shape[0],
            num_experts=moe.num_experts,
            top_k=moe.top_k,
            router_init_std=moe.router_init_std,
        )
        for k, v in layer.state_dict().items():
            out[f"{p}.{k}"] = v
    return out


def main() -> None:
    """Convert ``--src``/weights.pth to ``--dst``/weights.pth (+ config.json)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir with weights.pth (+config.json)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--num-experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--layers", default=None, help="comma list; default every block")
    ap.add_argument("--aux-loss-weight", type=float, default=0.01)
    ap.add_argument("--z-loss-weight", type=float, default=0.001)
    ap.add_argument("--router-init-std", type=float, default=0.002)
    ap.add_argument("--noise-std", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    src, dst = Path(args.src), Path(args.dst)
    sd = torch.load(src / "weights.pth", map_location="cpu", weights_only=True)
    depth = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("encoder.blocks."))
    moe = MoEConfig(
        num_experts=args.num_experts,
        top_k=args.top_k,
        layers=None
        if args.layers is None
        else [int(x) for x in args.layers.split(",")],
        aux_loss_weight=args.aux_loss_weight,
        z_loss_weight=args.z_loss_weight,
        router_init_std=args.router_init_std,
    )
    moe.validate(depth)
    target = {k: v for k, v in sd.items()}
    target.update(moe_model_state(sd, moe, depth, args.seed))
    for i in moe.layer_indices(depth):
        for name in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"):
            del target[f"encoder.blocks.{i}.mlp.{name}"]
    out = upcycle_state_dict(sd, target, noise_std=args.noise_std, seed=args.seed)
    assert set(out) == set(target), set(out) ^ set(target)
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst / "weights.pth")
    if (src / "config.json").exists():
        config = json.loads((src / "config.json").read_text())
        enc = config["model"]["encoder_config"]
        enc["moe_config"] = {
            "_CLASS_": "olmoearth_pretrain.nn.moe.MoEConfig",
            **moe.as_dict(),
        }
        config["_upcycled_from"] = str(src)
        (dst / "config.json").write_text(json.dumps(config, indent=1))
    n_dense = sum(v.numel() for v in sd.values())
    n_out = sum(v.numel() for v in out.values())
    logger.info(
        "Upcycled %s -> %s: %d MoE layers %s, %.1fM -> %.1fM values",
        src,
        dst,
        len(moe.layer_indices(depth)),
        moe.layer_indices(depth),
        n_dense / 1e6,
        n_out / 1e6,
    )


if __name__ == "__main__":
    main()
