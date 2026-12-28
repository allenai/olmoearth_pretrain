r"""Convert a trainer checkpoint (olmo-core distcp) into a frozen_backbone_weights directory (CPU only).

``LatentMIMConfig.frozen_backbone_weights`` (and ``init_weights``) read a released ``weights.pth`` with
``torch.load``: the published v1.3 layout (frozen.PUBLISHED_WEIGHTS). A trainer checkpoint is a distributed
``model_and_optim/`` directory instead, so it does not load there. This writes ``<dst>/weights.pth`` holding the
checkpoint's model state dict under the published names (encoder, decoder, target-encoder patch embeddings,
supervision and distillation heads), without:

* ``text_head.*``: the frozen-head arms train a fresh head on top (frozen_head_compare_clean_heldxf.py);
* LoRA factors: with a ``lora_config`` in the checkpoint's config, every ``<name>.lora_A`` / ``<name>.lora_B`` pair is
  merged into ``<name>.weight`` as ``W + (alpha / rank) * B @ A`` (in float64, stored in the weight's dtype), which
  is exactly what ``LoRALinear`` computes with LoRA enabled.

The key set and every shape must equal the published weights' (or ``--reference``), else nothing is written. Also
writes ``config.json`` (the checkpoint's ``model`` block without the text head, LoRA and init fields, so
``model_loader.load_model_from_path`` builds the plain model) and ``provenance.json``.

python scripts/vnext/text_pretrain/convert_frozen_encoder.py \
        /weka/dfive-default/olmoearth_pretrain/checkpoints/favyen/notext_v1_3_seed2/step667200 \
        /weka/dfive-default/olmoearth_pretrain/checkpoints/favyen/frozen_encoders/notext_v1_3_seed2_step667200

The destination directory must exist (create it with a relative mkdir on WEKA).
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
from olmo_core.distributed.checkpoint import get_checkpoint_metadata, load_keys
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

sys.path.insert(0, str(Path(__file__).parent))
from frozen import PUBLISHED_WEIGHTS  # noqa: E402

MODEL_PREFIX = "model."
DROP_PREFIXES = ("text_head.",)
DROP_MODEL_FIELDS = (
    "text_head_config",
    "lora_config",
    "init_weights",
    "frozen_backbone_weights",
    "trainable_patterns",
)


def read_model_state(checkpoint_dir: str) -> dict[str, torch.Tensor]:
    """The ``model.*`` tensors of a distcp ``model_and_optim/`` directory, names without the prefix.

    Read with olmo-core's reader (torch's own FileSystemReader fails on checkpoints written by an older torch).
    """
    directory = os.path.join(checkpoint_dir, "model_and_optim")
    metadata = get_checkpoint_metadata(directory)
    keys = []
    for key, meta in metadata.state_dict_metadata.items():
        if not key.startswith(MODEL_PREFIX):
            continue
        if not isinstance(meta, TensorStorageMetadata):
            raise ValueError(f"non-tensor model entry {key}")
        keys.append(key)
    return {k[len(MODEL_PREFIX) :]: v for k, v in zip(keys, load_keys(directory, keys))}


def merge_lora(state: dict[str, torch.Tensor], scale: float) -> int:
    """Fold every LoRA pair into its base weight in place; returns the number merged."""
    merged = 0
    for key in [k for k in state if k.endswith(".lora_A")]:
        base = key[: -len(".lora_A")]
        a, b = state.pop(key), state.pop(f"{base}.lora_B")
        weight = state[f"{base}.weight"]
        delta = (b.double() @ a.double()) * scale
        state[f"{base}.weight"] = (weight.double() + delta).to(weight.dtype)
        merged += 1
    if any(".lora_" in k for k in state):
        raise ValueError("unpaired LoRA factors left")
    return merged


def sha256(path: str) -> str:
    """Hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(src: str, dst: str, reference: str = PUBLISHED_WEIGHTS) -> dict:
    """Write ``dst``/weights.pth, config.json and provenance.json from checkpoint ``src``; returns the provenance."""
    if not os.path.isdir(dst):
        raise FileNotFoundError(f"{dst} must exist (relative mkdir on WEKA)")
    with open(os.path.join(src, "config.json")) as f:
        config = json.load(f)
    model_config = config["model"]
    state = read_model_state(src)
    dropped = sorted(k for k in state if k.startswith(DROP_PREFIXES))
    for k in dropped:
        del state[k]
    lora = model_config.get("lora_config")
    merged, scale = 0, None
    if lora is not None:
        scale = float(lora["alpha"]) / int(lora["rank"])
        merged = merge_lora(state, scale)
    ref = torch.load(os.path.join(reference, "weights.pth"), map_location="cpu")
    if set(state) != set(ref):
        raise ValueError(
            f"key mismatch vs {reference}: extra {sorted(set(state) - set(ref))[:5]}, "
            f"missing {sorted(set(ref) - set(state))[:5]}"
        )
    bad = [
        k
        for k in ref
        if state[k].shape != ref[k].shape or state[k].dtype != ref[k].dtype
    ]
    if bad:
        raise ValueError(f"shape/dtype mismatch vs {reference}: {bad[:5]}")
    state = {k: state[k].contiguous() for k in ref}  # the reference's key order
    weights = os.path.join(dst, "weights.pth")
    torch.save(state, weights + ".tmp")
    os.replace(weights + ".tmp", weights)
    plain = {k: v for k, v in model_config.items() if k not in DROP_MODEL_FIELDS}
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump({"_converted_from": src, "model": plain}, f, indent=1)
    provenance = {
        "source": src,
        "converted_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "num_tensors": len(state),
        "dropped": dropped,
        "lora_merged": merged,
        "lora_scale": scale,
        "reference_layout": reference,
        "weights_sha256": sha256(weights),
    }
    with open(os.path.join(dst, "provenance.json"), "w") as f:
        json.dump(provenance, f, indent=1)
    return provenance


def main() -> None:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "src", help="trainer checkpoint step directory (config.json + model_and_optim/)"
    )
    p.add_argument("dst", help="existing output directory")
    p.add_argument(
        "--reference",
        default=PUBLISHED_WEIGHTS,
        help="released weights dir whose layout must match",
    )
    a = p.parse_args()
    print(json.dumps(convert(a.src, a.dst, a.reference), indent=1))


if __name__ == "__main__":
    main()
