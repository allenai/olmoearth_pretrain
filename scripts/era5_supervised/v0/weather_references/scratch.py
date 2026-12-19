"""The reference encoder trained from scratch on each eval: the supervised reference.

The reference recipe's encoder (``checkpoints.json``) starts at random init
and is trained end to end on an eval's train windows, with a linear head on
the eval's readout (the pooled vector, or the last 4 tokens). It sees the same
windows as the probes and the ridge, and nothing else.

Training: AdamW (weight decay 0.02, gradient norm clipped at 1), batch 32,
linear warmup over the first 5 % of the steps then cosine decay to zero; mean
squared error on the target z-scored with train (regression) or cross-entropy
(classification). After every epoch the model is scored on val and test with
the probes' metrics. A run stops once val has not improved for ``PATIENCE``
epochs and keeps the epoch with the best val: it reports that val score and
the test score of the same epoch. Test plays no part in any choice.

One line per run (learning rate, seed) is appended to
``<root>/scratch/<eval>.jsonl``; ``summarize.py`` picks the learning rate on
val. Runs already there are skipped, so a retried job resumes. The seeds are
those of the random-init encoders that ``probe.py`` probes.

Usage (repo root; ``eval_data.py`` must have run)::

    python scripts/era5_supervised/v0/weather_references/scratch.py [--tasks a,b]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import eval_data
import torch
import torch.nn.functional as F
from probe import CHECKPOINTS, build_model

from olmoearth_pretrain.evals.metrics import classification_metrics, regression_metrics
from olmoearth_pretrain.train.callbacks.era5_evaluator_callback import _probe_input

logger = logging.getLogger(__name__)

LRS = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
EPOCHS = 40
PATIENCE = 12
BATCH = 32
EVAL_BATCH = 512
WEIGHT_DECAY = 0.02
MAX_GRAD_NORM = 1.0
WARMUP_FRACTION = 0.05


class Run:
    """Training runs of one eval, on its train / val / test tensors."""

    def __init__(
        self,
        entry: eval_data.DirectRslearnTaskEntry,
        splits: dict[str, eval_data.Split],
        device: torch.device,
    ) -> None:
        """Move the eval's tensors to the device.

        Args:
            entry: Eval entry.
            splits: ``{split: tensors}``.
            device: Training device.
        """
        self.entry = entry
        self.device = device
        self.splits = {
            s: {k: v.to(device) for k, v in split.items()}
            for s, split in splits.items()
        }
        self.regression = entry.task_type == "regression"
        labels = self.splits["train"]["labels"]
        if self.regression:
            self.mean, self.std = labels.mean(), labels.std()

    def _forward(
        self, model: torch.nn.ModuleDict, split: str, rows: torch.Tensor
    ) -> torch.Tensor:
        """The head's outputs for some windows of a split.

        Args:
            model: ``encoder`` and ``head``.
            split: Split name.
            rows: Row indices into the split.

        Returns:
            ``[len(rows)]`` z-scored predictions, or ``[len(rows), classes]`` logits.
        """
        tensors = self.splits[split]
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            out = model["encoder"](
                era5=tensors["era5"][rows],
                timestamps=tensors["timestamps"][rows],
                valid_mask=tensors["valid"][rows],
            )
        outputs = model["head"](_probe_input(out, self.entry.probe_pooling))
        return outputs.squeeze(-1) if self.regression else outputs

    @torch.no_grad()
    def _score(self, model: torch.nn.ModuleDict, split: str) -> dict[str, float]:
        """The probes' metrics of the model on a split.

        Args:
            model: ``encoder`` and ``head``.
            split: Split name.

        Returns:
            Metrics, on the target's own scale.
        """
        model.eval()
        labels = self.splits[split]["labels"]
        order = torch.arange(len(labels), device=self.device)
        outputs = torch.cat(
            [self._forward(model, split, rows) for rows in order.split(EVAL_BATCH)]
        )
        if self.regression:
            return regression_metrics(outputs * self.std + self.mean, labels).metrics
        return classification_metrics(
            outputs.argmax(-1), labels, outputs.softmax(-1)
        ).metrics

    def train(self, lr: float, seed: int) -> dict[str, object]:
        """Train one model, scoring it after every epoch.

        Args:
            lr: Peak learning rate.
            seed: Seed of the init and of the batch order.

        Returns:
            The run's record: val and test metrics at the best val epoch
            (absent if no epoch gave a finite val score), and the per-epoch
            curves of the eval's metric.
        """
        encoder = build_model(CHECKPOINTS["reference"], seed).encoder
        outputs = 1 if self.regression else self.entry.num_classes
        head = torch.nn.Linear(encoder.embedding_size, outputs)
        model = torch.nn.ModuleDict({"encoder": encoder, "head": head}).to(self.device)
        params = list(model.parameters())
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
        labels = self.splits["train"]["labels"]
        targets = (labels - self.mean) / self.std if self.regression else labels
        steps_per_epoch = math.ceil(len(labels) / BATCH)
        total = EPOCHS * steps_per_epoch
        warmup = max(1, round(WARMUP_FRACTION * total))

        def scale(step: int) -> float:
            """Learning-rate multiplier: linear warmup, then cosine decay to zero.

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
        key = eval_data.metric(self.entry)
        curve: dict[str, list[float]] = {"train_loss": [], "val": [], "test": []}
        best: dict[str, object] = {}
        start = time.time()
        for epoch in range(1, EPOCHS + 1):
            model.train()
            losses = []
            order = torch.randperm(len(labels), generator=generator).to(self.device)
            for rows in order.split(BATCH):
                outputs = self._forward(model, "train", rows)
                loss = (
                    F.mse_loss(outputs, targets[rows])
                    if self.regression
                    else F.cross_entropy(outputs, targets[rows])
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                losses.append(loss.item())
            curve["train_loss"].append(sum(losses) / len(losses))
            if not math.isfinite(curve["train_loss"][-1]):
                break
            val, test = self._score(model, "val"), self._score(model, "test")
            curve["val"].append(val[key])
            curve["test"].append(test[key])
            # A diverged epoch (non-finite score) never becomes the best one.
            if math.isfinite(val[key]) and (not best or val[key] > best["val"][key]):
                best = {"val": val, "test": test, "best_epoch": epoch}
            logger.info(
                "%s lr %g seed %d epoch %d: train loss %.3f, %s val %.3f test %.3f",
                self.entry.name, lr, seed, epoch, curve["train_loss"][-1], key,
                val[key], test[key],
            )  # fmt: skip
            if epoch - best.get("best_epoch", 0) >= PATIENCE:
                break
        return {
            "task": self.entry.name,
            "lr": lr,
            "seed": seed,
            **best,
            "epochs_run": len(curve["train_loss"]),
            "curve": curve,
            "seconds": round(time.time() - start, 1),
        }


def main() -> None:
    """Train every missing (eval, learning rate, seed) run."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(eval_data.ROOT))
    ap.add_argument("--tasks", default=None, help="comma-separated (default: all)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    root = Path(args.root)
    (root / "scratch").mkdir(parents=True, exist_ok=True)
    entries = eval_data.tasks()
    for name in args.tasks.split(",") if args.tasks else entries:
        out = root / "scratch" / f"{name}.jsonl"
        lines = out.read_text().splitlines() if out.exists() else []
        done = {(r["lr"], r["seed"]) for r in map(json.loads, lines)}
        run = Run(entries[name], eval_data.load(name, root), torch.device(args.device))
        for lr in LRS:
            for seed in CHECKPOINTS["untrained_seeds"]:
                if (lr, seed) in done:
                    continue
                with out.open("a") as f:
                    f.write(json.dumps(run.train(lr, seed)) + "\n")


if __name__ == "__main__":
    main()
