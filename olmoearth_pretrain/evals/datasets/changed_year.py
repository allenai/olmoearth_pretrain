"""Test metrics for the PASTIS changed-year benchmark (pastis_changed_s2).

The test split mixes three sets of windows: the official 2019 PASTIS test fold, and
the train-fold and test-fold places re-imaged in a year when their crop changed. The
plain test mIoU averages over all of them; these metrics score each set on its own and
measure memorisation: on pixels whose crop changed, how often the model still outputs
the 2019 class, at places it trained on versus places it never saw.

The dataset root holds a scoring file, ``changed_year_scoring.npz``, with one row per test
window:
  label            int8 (N, S, S)  the window's test label as the loader yields it
                                   (void = -1); used to match predictions to windows
  label_2019       int8 (N, S, S)  2019 crop class (1..) where the 2019 label is
                                   trusted for the change test, else -1
  bench            str  (N,)       ref2019 | changed_trainloc | changed_testloc
  year             int  (N,)       label year
Tiles of one window are consecutive in the test predictions, so they are stitched back
to S x S and matched to a row by label content.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from logging import getLogger

import numpy as np
import torch
from upath import UPath

logger = getLogger(__name__)

SCORING_FILE = "changed_year_scoring.npz"
BENCH_KEYS = {
    "ref2019": "ref2019",
    "changed_trainloc": "trainloc",
    "changed_testloc": "testloc",
}
# Metrics reported for the 2019 reference set, each changed set, and each changed
# set split by label year.
REF_METRICS: tuple[str, ...] = ("miou", "windows")
SET_METRICS = ("miou", "windows", "changed_acc", "changed_pred_2019", "unchanged_acc")
YEAR_METRICS = ("changed_acc", "changed_pred_2019")


def _key(a: np.ndarray) -> str:
    return hashlib.md5(a.astype(np.int8).tobytes(), usedforsecurity=False).hexdigest()


def _miou(confusion: np.ndarray) -> float:
    tp = np.diag(confusion).astype(float)
    union = confusion.sum(0) + confusion.sum(1) - tp
    return (
        float((tp[union > 0] / union[union > 0]).mean()) if (union > 0).any() else 0.0
    )


@dataclass
class _Row:
    bench: str
    year: int
    label_2019: np.ndarray


@dataclass
class _ScoringFile:
    size: int
    labels: np.ndarray
    label_2019: np.ndarray
    bench: np.ndarray
    year: np.ndarray
    rows_by_key: dict[str, list[int]] = field(default_factory=dict)

    def match(self, label: np.ndarray) -> _Row | None:
        """The row whose label equals this window's label, if exactly one does."""
        hit = self.rows_by_key.get(_key(label), [])
        if len(hit) != 1:
            return None
        i = hit[0]
        return _Row(
            bench=BENCH_KEYS[str(self.bench[i])],
            year=int(self.year[i]),
            label_2019=self.label_2019[i].astype(np.int64),
        )


def _load_scoring_file(path: str) -> _ScoringFile:
    with UPath(path).open("rb") as f:
        side = dict(np.load(f))
    scoring_file = _ScoringFile(
        size=side["label"].shape[-1],
        labels=side["label"],
        label_2019=side["label_2019"],
        bench=side["bench"],
        year=side["year"],
    )
    for i, label in enumerate(scoring_file.labels):
        scoring_file.rows_by_key.setdefault(_key(label), []).append(i)
    return scoring_file


def _stitch_windows(
    preds: torch.Tensor, labels: torch.Tensor, size: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Reassemble consecutive tiles into size x size windows, or None if they do not tile."""
    p, lab = preds.cpu().numpy(), labels.cpu().numpy()
    ws = p.shape[-1]
    t = size // ws if ws and size % ws == 0 else 0
    if p.ndim != 3 or not t or len(p) % (t * t):
        logger.warning(
            f"changed-year metrics skipped: predictions {p.shape} do not tile {size}x{size}"
        )
        return None

    def stitch(a: np.ndarray) -> np.ndarray:
        return (
            a.reshape(-1, t, t, ws, ws).transpose(0, 1, 3, 2, 4).reshape(-1, size, size)
        )

    return stitch(p), stitch(lab)


@dataclass
class _Counts:
    cm: np.ndarray
    windows: int = 0
    changed: int = 0
    changed_correct: int = 0
    changed_as_2019: int = 0
    unchanged: int = 0
    unchanged_correct: int = 0

    @classmethod
    def empty(cls, num_classes: int) -> _Counts:
        return cls(cm=np.zeros((num_classes, num_classes), np.int64))

    def add(self, pred: np.ndarray, label: np.ndarray, label_2019: np.ndarray) -> None:
        """Accumulate one window. Change is scored where both years have a crop."""
        n = len(self.cm)
        valid = label >= 0
        self.cm += np.bincount(label[valid] * n + pred[valid], minlength=n * n).reshape(
            n, n
        )
        scored = (label_2019 >= 1) & (label >= 1)
        changed = scored & (label != label_2019)
        unchanged = scored & (label == label_2019)
        self.windows += 1
        self.changed += int(changed.sum())
        self.changed_correct += int((changed & (pred == label)).sum())
        self.changed_as_2019 += int((changed & (pred == label_2019)).sum())
        self.unchanged += int(unchanged.sum())
        self.unchanged_correct += int((unchanged & (pred == label)).sum())

    def metrics(self) -> dict[str, float]:
        return {
            "miou": _miou(self.cm),
            "windows": float(self.windows),
            "changed_acc": self.changed_correct / max(self.changed, 1),
            "changed_pred_2019": self.changed_as_2019 / max(self.changed, 1),
            "unchanged_acc": self.unchanged_correct / max(self.unchanged, 1),
        }


def changed_year_metrics(
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    scoring_file_path: str,
) -> dict[str, float]:
    """Per-set mIoU and changed/unchanged-pixel scores, keyed cy_<set>[_<year>]_<metric>."""
    scoring_file = _load_scoring_file(scoring_file_path)
    windows = _stitch_windows(preds, labels, scoring_file.size)
    if windows is None:
        return {}

    groups: dict[tuple[str, int], _Counts] = {}
    unmatched = 0
    for pred, label in zip(*windows):
        row = scoring_file.match(label)
        if row is None:
            unmatched += 1
            continue
        keys = [(row.bench, 0)]
        if row.bench != "ref2019":
            keys.append((row.bench, row.year))
        label = label.astype(np.int64)
        for k in keys:
            groups.setdefault(k, _Counts.empty(num_classes)).add(
                pred, label, row.label_2019
            )

    if unmatched:
        logger.warning(
            f"changed-year metrics: {unmatched} of {len(windows[0])} windows not matched"
        )
    out = {"cy_unmatched_windows": float(unmatched)}
    for (bench, year), counts in sorted(groups.items()):
        if bench == "ref2019":
            prefix, names = f"cy_{bench}", REF_METRICS
        elif year:
            prefix, names = f"cy_{bench}_{year}", YEAR_METRICS
        else:
            prefix, names = f"cy_{bench}", SET_METRICS
        metrics = counts.metrics()
        out |= {f"{prefix}_{name}": metrics[name] for name in names}
    return out
