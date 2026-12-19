"""Linear probes of frozen ERA5 encoders: the pretrained and random-init references.

For every encoder of ``checkpoints.json`` (each recipe's three pretraining
runs at the listed step, and the reference recipe at random init with three
seeds) and every eval of ``tasks.json``:

1. embed the train, val and test windows with the frozen encoder, reading the
   eval's readout (``probe_pooling``: the pooled vector, or the last 4 tokens);
2. train the in-loop evals' linear probe (``evals.linear_probe``: 50 epochs,
   batch 256, probe seed 1202) at each learning rate of ``LRS``;
3. append one line with the val and test metrics at every learning rate to
   ``<root>/probe/<encoder>.jsonl``.

``summarize.py`` picks the learning rate on val and reports test. Evals already
in an encoder's file are skipped, so a retried job resumes.

Usage (repo root; ``eval_data.py`` must have run)::

    python scripts/era5_supervised/v0/weather_references/probe.py [--shard 0/2]
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path

import eval_data
import torch
from olmo_core.config import Config
from olmo_core.distributed.checkpoint import unshard_checkpoint
from olmo_core.utils import seed_all

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.evals.datasets.configs import EvalDatasetConfig, TaskType
from olmoearth_pretrain.evals.linear_probe import ProbeType, train_and_eval_probe
from olmoearth_pretrain.train.callbacks.era5_evaluator_callback import _probe_input

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
CHECKPOINTS = json.loads((HERE / "checkpoints.json").read_text())
CKPT_ROOT = Path("/weka/dfive-default/olmoearth_pretrain/checkpoints/hadriens")
LRS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
PROBE_SEED = 1202
PROBE_EPOCHS = 50
PROBE_BATCH = 256
EMBED_BATCH = 512


def encoders() -> list[dict]:
    """Every encoder to probe.

    Returns:
        ``{name, recipe, run}`` per pretraining run and ``{name, recipe, seed}``
        per random init of the reference recipe.
    """
    listed = [
        {"name": recipe + suffix, "recipe": recipe, "run": recipe + suffix}
        for recipe in CHECKPOINTS["recipes"]
        for suffix in CHECKPOINTS["run_suffixes"]
    ]
    return listed + [
        {"name": f"untrained_seed{seed}", "recipe": "untrained", "seed": seed}
        for seed in CHECKPOINTS["untrained_seeds"]
    ]


def build_model(recipe: str, seed: int) -> torch.nn.Module:
    """A recipe's model at random init, built from its saved run config.

    Args:
        recipe: Recipe name (the unsuffixed run of ``checkpoints.json``).
        seed: Seed of the initialization.

    Returns:
        The model; ``.encoder`` is the ERA5 encoder.
    """
    step_dir = CKPT_ROOT / recipe / f"step{CHECKPOINTS['step']}"
    model = json.loads((step_dir / "config.json").read_text())["model"]
    # Fields that configs saved before a knob existed lack: the old behaviour.
    encoder = model["encoder_config"]
    encoder["position_embedding"] = encoder.get("position_embedding") or "none"
    encoder["patch_day_of_year"] = encoder.get("patch_day_of_year") or "mean"
    encoder["pooled_norm"] = encoder.get("pooled_norm") or "none"
    decoder = model["reconstruction_objective"]["decoder"]
    decoder["key_position_embedding"] = decoder.get("key_position_embedding") or "none"
    for key in ("patch_kernel_size", "patch_stride"):
        if decoder.get(key) is None and encoder.get(key) is not None:
            decoder[key] = encoder[key]
    seed_all(seed)
    return Config.from_dict(model).build()


def load_weights(model: torch.nn.Module, run: str) -> None:
    """Load a pretraining run's saved weights into its model, strictly.

    Args:
        model: The run's model, from :func:`build_model`.
        run: Run name under ``CKPT_ROOT``.
    """
    step_dir = CKPT_ROOT / run / f"step{CHECKPOINTS['step']}"
    with tempfile.TemporaryDirectory() as tmp:
        path, _ = unshard_checkpoint(
            step_dir / "model_and_optim", tmp, optim=False, quiet=True
        )
        state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state, strict=True)


@torch.no_grad()
def embed(
    encoder: torch.nn.Module, split: eval_data.Split, pooling: str, device: torch.device
) -> torch.Tensor:
    """Frozen embeddings of one split.

    Args:
        encoder: The encoder, on ``device``.
        split: The split's tensors.
        pooling: The eval's readout (``pooled`` or ``last4``).
        device: Device.

    Returns:
        ``[N, D]`` float32 embeddings on CPU.
    """
    encoder.eval()
    parts = []
    for rows in torch.arange(len(split["labels"])).split(EMBED_BATCH):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = encoder(
                era5=split["era5"][rows].to(device),
                timestamps=split["timestamps"][rows].to(device),
                valid_mask=split["valid"][rows].to(device),
            )
        parts.append(_probe_input(out, pooling).cpu())
    return torch.cat(parts)


def probe(
    entry: eval_data.DirectRslearnTaskEntry,
    embeddings: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    lr: float,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Train one linear probe and score it.

    Args:
        entry: Eval entry.
        embeddings: ``{split: [N, D]}``.
        labels: ``{split: [N]}``.
        lr: Probe learning rate.
        device: Device.

    Returns:
        ``{"val": metrics, "test": metrics}``.
    """
    task_type = TaskType(entry.task_type)
    x, y = dict(embeddings), dict(labels)
    if task_type == TaskType.PER_PIXEL_REGRESSION:
        # The regression probe expects a map: one 1 x 1 cell per window.
        x = {s: v[:, None, None, :] for s, v in x.items()}
        y = {s: v[:, None, None] for s, v in y.items()}
    config = EvalDatasetConfig(
        task_type=task_type,
        num_classes=entry.num_classes,
        is_multilabel=False,
        imputes=[],
        supported_modalities=[Modality.ERA5L_DAY_10.name],
        height_width=entry.height_width,
    )
    torch.manual_seed(PROBE_SEED)
    result = train_and_eval_probe(
        config=config,
        lr=lr,
        train_embeddings=x["train"],
        train_labels=y["train"],
        val_embeddings=x["val"],
        val_labels=y["val"],
        test_embeddings=x["test"],
        test_labels=y["test"],
        device=device,
        batch_size=PROBE_BATCH,
        epochs=PROBE_EPOCHS,
        eval_interval=PROBE_EPOCHS,
        probe_type=ProbeType.LINEAR,
    )
    return {"val": result.val_result.metrics, "test": result.test_result.metrics}


def main() -> None:
    """Probe every encoder of this shard on every eval."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(eval_data.ROOT))
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th encoder from i")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = torch.device(args.device)
    root = Path(args.root)
    (root / "probe").mkdir(parents=True, exist_ok=True)
    entries = eval_data.tasks()
    splits = {name: eval_data.load(name, root) for name in entries}
    index, count = (int(v) for v in args.shard.split("/"))
    for encoder in encoders()[index::count]:
        out = root / "probe" / f"{encoder['name']}.jsonl"
        lines = out.read_text().splitlines() if out.exists() else []
        done = {json.loads(line)["task"] for line in lines}
        if "run" in encoder:
            model = build_model(encoder["recipe"], seed=0)
            load_weights(model, encoder["run"])
        else:
            model = build_model(CHECKPOINTS["reference"], encoder["seed"])
        model = model.encoder.to(device)
        for name, entry in entries.items():
            if name in done:
                continue
            x = {
                s: embed(model, split, entry.probe_pooling, device)
                for s, split in splits[name].items()
            }
            y = {s: split["labels"] for s, split in splits[name].items()}
            record = {
                "encoder": encoder["name"],
                "recipe": encoder["recipe"],
                "task": name,
                "lrs": {f"{lr:g}": probe(entry, x, y, lr, device) for lr in LRS},
            }
            with out.open("a") as f:
                f.write(json.dumps(record) + "\n")
            key = eval_data.metric(entry)
            best = max(record["lrs"].values(), key=lambda r: r["val"][key])
            logger.info(
                "%s %s: %s val %.3f test %.3f at the val-picked learning rate",
                encoder["name"], name, key, best["val"][key], best["test"][key],
            )  # fmt: skip


if __name__ == "__main__":
    main()
