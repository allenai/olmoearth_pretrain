"""Check how much the decode-only map modalities move a full-depth target.

The student replaces the decode-only map modalities with zero tokens, so their
patch embeddings never train, and the EMA target keeps them at their initial
values. A full-depth target still embeds the maps and attends over them. This
script loads a ``rc_full_depth_target.py`` checkpoint and reports:

1. whether the map patch embeddings are unchanged: the final checkpoint against
   the earliest one kept, and the student against the target;
2. how much the target's tokens for the other modalities change when the maps
   are left out of its input (relative L2 and mean cosine similarity over present
   tokens), on a few real training batches.

Usage (one GPU, reads Weka):

    CHECKPOINT_DIR=/weka/.../checkpoints/josiahs/v13_full_depth_target \
    python scripts/official/v1_3/ablations/check_full_depth_map_tokens.py
"""

import logging
import os
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from olmo_core.distributed.checkpoint import load_model_and_optim_state  # noqa: E402
from rc_full_depth_target import (  # noqa: E402
    TARGET_EXIT_DEPTH,
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
)
from v1_2.base import ONLY_DECODE_MODALITIES  # noqa: E402

from olmoearth_pretrain.datatypes import MaskValue  # noqa: E402
from olmoearth_pretrain.internal.experiment import SubCmd  # noqa: E402
from olmoearth_pretrain.nn.utils import unpack_encoder_output  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("check_map_tokens")

NUM_BATCHES = int(os.environ.get("NUM_BATCHES", "8"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
FINAL_STEP = int(os.environ.get("FINAL_STEP", "667200"))


def steps_in(checkpoint_dir: str) -> list[int]:
    """Steps with a saved model_and_optim, ascending."""
    out = []
    for name in os.listdir(checkpoint_dir):
        m = re.fullmatch(r"step(\d+)", name)
        if m and os.path.isdir(os.path.join(checkpoint_dir, name, "model_and_optim")):
            out.append(int(m.group(1)))
    return sorted(out)


def load(common, checkpoint_dir: str, step: int) -> torch.nn.Module:
    """Build the recipe's model and load one checkpoint's weights."""
    model = build_model_config(common).build()
    load_model_and_optim_state(
        os.path.join(checkpoint_dir, f"step{step}", "model_and_optim"), model
    )
    return model


def map_params(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Patch-embedding parameters of the decode-only modalities."""
    return {
        n: p.detach().float().cpu()
        for n, p in module.patch_embeddings.named_parameters()
        if any(m in n for m in ONLY_DECODE_MODALITIES)
    }


def main() -> None:
    """Run the checks and log the results."""
    checkpoint_dir = os.environ["CHECKPOINT_DIR"]
    common = build_common_components(
        sys.argv[0], SubCmd.train, "check_map_tokens", "local", []
    )
    steps = steps_in(checkpoint_dir)
    logger.info("checkpoints: %s", steps)
    assert FINAL_STEP in steps, f"step{FINAL_STEP} not found"
    early = steps[0]

    final = load(common, checkpoint_dir, FINAL_STEP)
    first = load(common, checkpoint_dir, early)

    # 1. Map embeddings: never trained?
    fs, ft, es = (
        map_params(final.encoder),
        map_params(final.target_encoder),
        map_params(first.encoder),
    )
    logger.info("map embedding tensors: %d", len(fs))
    for n in fs:
        logger.info(
            "MAPEMB %s | final student vs step%d student max|d|=%.3g | student vs target max|d|=%.3g | norm %.3g",
            n,
            early,
            (fs[n] - es[n]).abs().max().item(),
            (fs[n] - ft[n]).abs().max().item(),
            fs[n].norm().item(),
        )
    s2 = [
        n
        for n, _ in final.encoder.patch_embeddings.named_parameters()
        if "sentinel2" in n
    ][0]
    a = (
        dict(final.encoder.patch_embeddings.named_parameters())[s2]
        .detach()
        .float()
        .cpu()
    )
    b = (
        dict(first.encoder.patch_embeddings.named_parameters())[s2]
        .detach()
        .float()
        .cpu()
    )
    logger.info(
        "CONTROL %s | final vs step%d max|d|=%.3g",
        s2,
        early,
        (a - b).abs().max().item(),
    )
    del first

    # 2. How much do the maps move the other modalities' targets?
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = final.target_encoder.to(device).eval()
    dataset = build_dataset_config(common).build()
    dl_config = build_dataloader_config(common)
    dl_config.global_batch_size = BATCH_SIZE
    dl_config.num_workers = 4
    dl_config.reserved_cores_per_rank = 0
    dl_config.pin_main_thread = False
    data_loader = dl_config.build(dataset, dp_process_group=None)
    data_loader.reshuffle(epoch=1)

    stats: dict[str, list[tuple[float, float, int]]] = {}
    for i, batch in enumerate(data_loader):
        if i >= NUM_BATCHES:
            break
        patch_size = batch[0]
        sample = (
            next(b for b in batch if hasattr(b, "unmask")).unmask().to_device(device)
        )
        drop = {}
        for m in ONLY_DECODE_MODALITIES:
            if getattr(sample, m, None) is not None:
                drop[m] = None
                drop[sample.get_masked_modality_name(m)] = None
        no_maps = sample._replace(**drop)
        cfg = {m: TARGET_EXIT_DEPTH for m in common.training_modalities}
        with torch.no_grad():
            with_maps = unpack_encoder_output(
                enc(sample, patch_size=patch_size, token_exit_cfg=cfg)
            )[0]
            without = unpack_encoder_output(
                enc(no_maps, patch_size=patch_size, token_exit_cfg=cfg)
            )[0]
        for m in without.modalities:
            if m in ONLY_DECODE_MODALITIES:
                continue
            t1 = getattr(with_maps, m).float()
            t2 = getattr(without, m).float()
            mask = getattr(without, f"{m}_mask") != MaskValue.MISSING.value
            v1, v2 = t1[mask], t2[mask]
            if v1.numel() == 0:
                continue
            rel = ((v1 - v2).norm() / v1.norm()).item()
            cos = F.cosine_similarity(v1, v2, dim=-1).mean().item()
            stats.setdefault(m, []).append((rel, cos, v1.shape[0]))
            logger.info(
                "TARGETS batch %d ps=%d %s: rel L2 %.4f, mean cos %.4f over %d tokens",
                i,
                patch_size,
                m,
                rel,
                cos,
                v1.shape[0],
            )
    for m, v in stats.items():
        n = sum(x[2] for x in v)
        logger.info(
            "SUMMARY %s: rel L2 %.4f, mean cos %.4f (token-weighted, %d batches, %d tokens)",
            m,
            sum(x[0] * x[2] for x in v) / n,
            sum(x[1] * x[2] for x in v) / n,
            len(v),
            n,
        )


if __name__ == "__main__":
    main()
