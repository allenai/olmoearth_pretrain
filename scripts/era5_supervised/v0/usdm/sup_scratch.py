"""Train the reference ERA5 encoder from scratch on one USDM eval set.

The fully supervised counterpart of the frozen-encoder probes (``emb_probe.py``)
and of the ridge reference (``baselines.py``): the encoder of a pretraining
recipe (default ``era5enc_1601_doyc``) starts from random init and is trained
end to end, with a linear head on one readout, on the ``train`` windows of a
window table against one regression target. It sees the same training windows
as the probes and the ridge, and nothing else.

Readouts are the probes' two (``dump_embeddings.py``): ``last4`` (mean of the
last 4 tokens, the final 35 days, parameter-free LayerNorm) and ``mean`` (the
encoder's pooled vector: mean of all tokens, same LayerNorm).

Training: AdamW (the recipe's weight decay and gradient clipping), batch 32,
linear warmup over the first 5% of the steps then cosine decay to zero, MSE on
the target z-scored with the train split. After every epoch the model is scored
on the ``val`` and ``test`` windows with the probes' R2
(``evals.metrics.regression_metrics``). A run stops when the validation R2 has
not improved for ``--patience`` epochs. It reports its best validation R2 and
the test R2 of that same epoch, i.e. of the checkpoint a selection on
validation keeps. The test score plays no part in any choice.

One JSON line per run (readout, learning rate, seed) is appended to
``<out dir>/<table>__<target>.jsonl``; runs already there are skipped, so a
retried job resumes. Seeds default to those of the three untrained encoders of
the probe queue (``queues/arms.json``), so each run starts from one of them.

Usage (repo root)::

    python scripts/era5_supervised/v0/usdm/sup_scratch.py --table windows_eval_k7w52_0 --target dpast52
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fluxnet"))
from cpu_probe import CKPT_ROOT, model_config
from olmo_core.utils import seed_all

# This folder's dump_embeddings.py shares its module name with the FLUXNET one
# it imports from, so it is loaded by path.
_spec = importlib.util.spec_from_file_location(
    "usdm_dump_embeddings", Path(__file__).with_name("dump_embeddings.py")
)
_dump = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dump)
eval_inputs = _dump.eval_inputs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

USDM_ROOT = Path("/weka/dfive-default/rslearn-eai/datasets/usdm")
READOUTS = ("last4", "mean")
WARMUP_FRACTION = 0.05
MAX_GRAD_NORM = 1.0


def read_out(result: dict[str, torch.Tensor], readout: str) -> torch.Tensor:
    """The vector the head reads, as ``dump_embeddings.embed`` defines it.

    Args:
        result: Encoder output (``tokens`` ``[B, N, D]``, ``pooled`` ``[B, D]``).
        readout: ``last4`` or ``mean``.

    Returns:
        ``[B, D]`` float32 features.
    """
    if readout == "mean":
        return result["pooled"].float()
    tokens = result["tokens"].float()
    return F.layer_norm(tokens[:, -4:].mean(dim=1), (tokens.shape[-1],))


def r2_score(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """R2 as ``evals.metrics.regression_metrics`` computes it.

    Args:
        predictions: Predictions.
        labels: Labels of the same shape.

    Returns:
        ``1 - residual / total`` sum of squares.
    """
    total = (labels - labels.mean()).pow(2).sum()
    residual = (predictions - labels).pow(2).sum()
    return (1.0 - residual / (total + 1e-8)).item()


class Run:
    """One from-scratch training run on fixed train / val / test tensors."""

    def __init__(self, data: dict[str, tuple[torch.Tensor, ...]], args: argparse.Namespace,
                 device: torch.device) -> None:  # fmt: skip
        """Keep the split tensors and the settings shared by every run.

        Args:
            data: ``{split: (era5, timestamps, valid, labels)}`` on ``device``.
            args: CLI arguments.
            device: Training device.
        """
        self.data = data
        self.args = args
        self.device = device
        labels = data["train"][3]
        self.mean, self.std = labels.mean(), labels.std()

    def _forward(self, encoder: torch.nn.Module, head: torch.nn.Module, split: str,
                 rows: torch.Tensor, readout: str) -> torch.Tensor:  # fmt: skip
        """Z-scored predictions for some windows of a split.

        Args:
            encoder: The encoder.
            head: The linear head.
            split: Split name.
            rows: Row indices into the split.
            readout: ``last4`` or ``mean``.

        Returns:
            ``[len(rows)]`` float32 predictions.
        """
        era5, stamps, valid, _ = self.data[split]
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            result = encoder(
                era5=era5[rows], timestamps=stamps[rows], valid_mask=valid[rows]
            )
        return head(read_out(result, readout)).squeeze(-1)

    @torch.no_grad()
    def _score(self, encoder: torch.nn.Module, head: torch.nn.Module, split: str,
               readout: str) -> float:  # fmt: skip
        """R2 of the model on a split, on the target's own scale.

        Args:
            encoder: The encoder.
            head: The linear head.
            split: Split name.
            readout: ``last4`` or ``mean``.

        Returns:
            R2.
        """
        encoder.eval()
        labels = self.data[split][3]
        order = torch.arange(len(labels), device=self.device)
        predictions = torch.cat(
            [
                self._forward(encoder, head, split, rows, readout)
                for rows in order.split(self.args.eval_batch)
            ]
        )
        return r2_score(predictions * self.std + self.mean, labels)

    def train(self, readout: str, lr: float, seed: int) -> dict[str, object]:
        """Train one model and score it after every epoch.

        Args:
            readout: ``last4`` or ``mean``.
            lr: Peak learning rate.
            seed: Seed of the init and of the batch order.

        Returns:
            The run's record (best validation R2, test R2 of that epoch, curves).
        """
        args = self.args
        config = model_config(
            CKPT_ROOT / args.source / f"step{args.load_step}" / "config.json"
        )
        seed_all(seed)
        encoder = config.build().encoder.to(self.device)
        head = torch.nn.Linear(encoder.embedding_size, 1).to(self.device)
        params = [*encoder.parameters(), *head.parameters()]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
        count = len(self.data["train"][3])
        steps_per_epoch = math.ceil(count / args.batch)
        total = args.epochs * steps_per_epoch
        warmup = max(1, round(WARMUP_FRACTION * total))

        def scale(step: int) -> float:
            """LR multiplier: linear warmup, then cosine decay to zero.

            Args:
                step: Optimizer step, from 0.

            Returns:
                Multiplier in [0, 1].
            """
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
        generator = torch.Generator().manual_seed(seed)
        targets = (self.data["train"][3] - self.mean) / self.std
        curve: dict[str, list[float]] = {"train_loss": [], "val": [], "test": []}
        best, start = 0, time.time()
        for epoch in range(args.epochs):
            encoder.train()
            losses = []
            order = torch.randperm(count, generator=generator).to(self.device)
            for rows in order.split(args.batch):
                loss = F.mse_loss(
                    self._forward(encoder, head, "train", rows, readout), targets[rows]
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                losses.append(loss.item())
            curve["train_loss"].append(float(np.mean(losses)))
            curve["val"].append(self._score(encoder, head, "val", readout))
            curve["test"].append(self._score(encoder, head, "test", readout))
            # A diverged epoch (non-finite score) never becomes the best one.
            if math.isfinite(curve["val"][epoch]) and not (
                curve["val"][epoch] <= curve["val"][best]
            ):
                best = epoch
            logger.info(
                "%s %s lr %g seed %d epoch %d: train loss %.3f val %.3f test %.3f",
                args.table, readout, lr, seed, epoch + 1, curve["train_loss"][epoch],
                curve["val"][epoch], curve["test"][epoch],
            )  # fmt: skip
            if not math.isfinite(curve["train_loss"][epoch]):
                break
            if epoch - best >= args.patience:
                break
        return {
            "table": args.table, "target": args.target, "readout": readout, "lr": lr,
            "seed": seed, "source": args.source, "val": curve["val"][best],
            "test": curve["test"][best], "best_epoch": best + 1,
            "epochs_run": len(curve["val"]), "max_epochs": args.epochs,
            "patience": args.patience, "batch": args.batch,
            "weight_decay": args.weight_decay, "steps_per_epoch": steps_per_epoch,
            "n": {s: len(d[3]) for s, d in self.data.items()}, "curve": curve,
            "seconds": round(time.time() - start, 1), "device": self.device.type,
        }  # fmt: skip


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--table", required=True, help="window table under meta")
    ap.add_argument("--target", required=True, help="regression column, e.g. dpast26")
    ap.add_argument("--root", default=str(USDM_ROOT))
    ap.add_argument("--out-dir", default=None, help="default <root>/sup_scratch")
    ap.add_argument(
        "--source", default="era5enc_1601_doyc", help="run whose recipe is built"
    )
    ap.add_argument("--load-step", type=int, default=50000)
    ap.add_argument("--readouts", default="last4,mean")
    ap.add_argument("--lrs", default="1e-4,3e-4,1e-3")
    ap.add_argument("--seeds", default="12536,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--threads", type=int, default=None, help="CPU threads (4 on GPU, else 16)"
    )
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(args.threads or (4 if device.type == "cuda" else 16))
    root = Path(args.root)
    out_dir = Path(args.out_dir or root / "sup_scratch")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.table}__{args.target}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            record = json.loads(line)
            done.add((record["readout"], record["lr"], record["seed"]))
    windows, era5, stamps, valid = eval_inputs(root, args.table)
    labels = torch.tensor(windows[args.target].to_numpy(), dtype=torch.float32)
    if not torch.isfinite(labels).all():
        raise ValueError(f"{args.table} has undefined {args.target} values")
    split = windows["split"].to_numpy()
    data = {}
    for name in ("train", "val", "test"):
        rows = torch.from_numpy(np.flatnonzero(split == name))
        data[name] = tuple(t[rows].to(device) for t in (era5, stamps, valid, labels))
    run = Run(data, args, device)
    for readout in args.readouts.split(","):
        if readout not in READOUTS:
            raise ValueError(f"unknown readout {readout}")
        for lr in (float(v) for v in args.lrs.split(",")):
            for seed in (int(v) for v in args.seeds.split(",")):
                if (readout, lr, seed) in done:
                    continue
                record = run.train(readout, lr, seed)
                with open(out, "a") as f:
                    f.write(json.dumps(record) + "\n")
                logger.info(
                    "%s %s %s lr %g seed %d: val %.3f test %.3f at epoch %d of %d (%.0f s)",
                    args.table, args.target, readout, lr, seed, record["val"],
                    record["test"], record["best_epoch"], record["epochs_run"],
                    record["seconds"],
                )  # fmt: skip


if __name__ == "__main__":
    main()
