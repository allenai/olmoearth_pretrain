"""Read every eval of ``tasks.json`` once and keep it as tensors.

``probe.py``, ``ridge.py`` and ``scratch.py`` all start from the tensors
written here, so the three weather references see the same windows, the same
448-day ERA5 series and the same labels.

The windows are read with the ERA5 encoder's own loader (``Era5TaskDataset``,
as the in-loop evals do): per-band z-scored series, no-data flagged and set to
zero. Per eval and split, ``<root>/data/<eval>.pt`` holds::

    era5        [N, 448, 14] float32   z-scored series
    timestamps  [N, 448, 3]  int64     day of year, month - 1, year
    valid       [N, 448, 14] bool      False where the source has no data
    labels      [N]                    float32 (regression) or int64 (class id)

Usage (repo root)::

    python scripts/era5_supervised/v0/weather_references/eval_data.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from olmoearth_pretrain.data.constants import ERA5_INPUT_SEQUENCE_LENGTH
from olmoearth_pretrain.train.callbacks.era5_evaluator_callback import (
    Era5LinearProbeTaskConfig,
    _build_eval_dataset,
    _materialize_batches,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from direct_registry import DirectRslearnRegistry, DirectRslearnTaskEntry  # noqa: E402

logger = logging.getLogger(__name__)

ROOT = Path("/weka/dfive-default/hadriens/era5_weather_references")
SPLITS = ("train", "val", "test")
Split = dict[str, torch.Tensor]


def tasks() -> dict[str, DirectRslearnTaskEntry]:
    """The evals of ``tasks.json``, in file order.

    Returns:
        Eval name -> entry (the format of ``direct_registry.json``).
    """
    return DirectRslearnRegistry.load(str(HERE / "tasks.json")).tasks


def metric(entry: DirectRslearnTaskEntry) -> str:
    """The metric an eval is scored and selected on.

    Args:
        entry: Eval entry.

    Returns:
        ``r2`` for regression, ``prauc_class_1`` (area under the
        precision-recall curve of the positive class) for classification: keys
        of ``olmoearth_pretrain.evals.metrics`` results.
    """
    return "r2" if entry.task_type == "regression" else "prauc_class_1"


def load(name: str, root: Path = ROOT) -> dict[str, Split]:
    """The stored tensors of one eval.

    Args:
        name: Eval name.
        root: Results root.

    Returns:
        ``{split: {era5, timestamps, valid, labels}}``.
    """
    return torch.load(root / "data" / f"{name}.pt", weights_only=True)


def read_split(entry: DirectRslearnTaskEntry, split: str) -> Split:
    """Read one split of an eval from its rslearn windows.

    Args:
        entry: Eval entry.
        split: ``train``, ``val`` or ``test``.

    Returns:
        The split's tensors.
    """
    config = Era5LinearProbeTaskConfig(
        name=entry.name,
        weka_path=entry.weka_path,
        model_yaml_path=entry.model_yaml_path,
        task_type=entry.task_type,
        num_classes=entry.num_classes,
        modality_layer_name=entry.modality_layer_name,
        label_extractor_name=entry.label_extractor_name,
        train_groups=entry.groups,
        train_tags=entry.tags,
        val_groups=entry.val_groups,
        val_tags=entry.val_tags,
        test_groups=entry.test_groups,
        test_tags=entry.test_tags,
    )
    dataset = _build_eval_dataset(config, split, ERA5_INPUT_SEQUENCE_LENGTH)
    # Read in this process: a window takes about 0.04 s, and DataLoader workers
    # (started with spawn here) take minutes to come up.
    batches = _materialize_batches(dataset, 128, 0)
    tensors = {
        "era5": torch.cat([b.era5 for b in batches]),
        "timestamps": torch.cat([b.timestamps for b in batches]),
        "valid": torch.cat([b.valid_mask for b in batches]),
        "labels": torch.cat([b.labels for b in batches]),
    }
    # The loader marks a window without a usable label with NaN (regression)
    # or a negative class id; such windows are left out.
    labels = tensors["labels"]
    keep = torch.isfinite(labels) if labels.is_floating_point() else labels >= 0
    if not keep.all():
        logger.warning("%s %s: %d windows without a label", entry.name, split,
                       (~keep).sum())  # fmt: skip
    return {key: value[keep] for key, value in tensors.items()}


def summary(entry: DirectRslearnTaskEntry, split: Split) -> dict[str, float]:
    """Counts of one split.

    Args:
        entry: Eval entry.
        split: The split's tensors.

    Returns:
        Windows, label mean and spread (or the positive share), the share of
        no-data values and the share of windows with real dates.
    """
    labels = split["labels"]
    if entry.task_type == "regression":
        stats = {"label_mean": labels.mean().item(), "label_sd": labels.std().item()}
    else:
        stats = {"positive_share": (labels == 1).float().mean().item()}
    return {
        "windows": len(labels),
        **stats,
        "no_data_share": 1 - split["valid"].float().mean().item(),
        # The loader invents dates from 1970 when a window stores none.
        "dated_share": (split["timestamps"][:, -1, 2] > 1970).float().mean().item(),
    }


def read_eval(name: str, out: Path) -> dict[str, dict[str, float]]:
    """Read one eval and store its tensors.

    Args:
        name: Eval name.
        out: Folder of the ``<eval>.pt`` files.

    Returns:
        The counts of each split.
    """
    entry = tasks()[name]
    splits = {split: read_split(entry, split) for split in SPLITS}
    torch.save(splits, out / f"{name}.pt")
    return {split: summary(entry, splits[split]) for split in SPLITS}


def main() -> None:
    """Read the evals, one process each, and print the counts."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--tasks", default=None, help="comma-separated (default: all)")
    ap.add_argument("--jobs", type=int, default=9, help="evals read in parallel")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(args.root) / "data"
    out.mkdir(parents=True, exist_ok=True)
    names = args.tasks.split(",") if args.tasks else list(tasks())
    with ProcessPoolExecutor(args.jobs) as pool:
        counts = dict(zip(names, pool.map(read_eval, names, [out] * len(names))))
    for name in names:
        logger.info("%s: %s", name, json.dumps(counts[name]))
    path = out / "counts.json"
    if path.exists():
        counts = {**json.loads(path.read_text()), **counts}
    path.write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
