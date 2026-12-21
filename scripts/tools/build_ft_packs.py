"""Build fast-FT packs (olmoearth_pretrain/evals/datasets/packed.py) for FT eval tasks.

Each split of each task is run once through the same eval dataset the FT harness builds
(DownstreamEvaluator._get_data_loader: same crops / tiles / normalization) and written to
``<out_root>/<pack name>/{train,valid,test}``. The pack name defaults to the task's dataset
name; tasks reading the same dataset with different inputs need distinct names.

    python scripts/tools/build_ft_packs.py --tasks pastis_year_aligned_ft \
        --out-root /weka/dfive-default/favyen/ftfast/packs --workers 48

A task's ``fast_pack_dir`` then points at ``<out_root>/<pack name>``.

``--split-file`` re-splits a registry dataset: a JSON ``{"train": [...], "valid": [...],
"test": [...]}`` of ``"group/name"`` window keys; each output split pools the windows of
the dataset's own train/valid/test splits that the file assigns to it (windows in no list
are dropped). ``--tile N`` cuts every sample (imagery, masks and a 2-D label) into
non-overlapping ``N x N`` tiles, e.g. 512 px GeoBench-2 scenes into 64 px crops.

Random-crop train packs (``ft_train_pack_dir`` / ``ft_random_crop``) store larger windows
than the task's input crop: ``--window-size`` overrides the task's window_size (e.g.
PASTIS 64 px tiles instead of 32) and ``--dataset`` reads another registry entry of the
same source (e.g. solar_farm_c128, 128 px crops instead of 64)::

    python scripts/tools/build_ft_packs.py --tasks pastis_year_aligned_ft --splits train \
        --window-size 64 --name pastis_year_aligned_w64 --out-root /weka/dfive-default/favyen/ftfast/packs_rc
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import subprocess  # nosec
import time

import torch
from torch.utils.data import ConcatDataset, Dataset, Subset

from olmoearth_pretrain.evals.datasets import get_eval_dataset
from olmoearth_pretrain.evals.datasets.configs import DATASET_TO_CONFIG
from olmoearth_pretrain.evals.datasets.packed import build_pack
from olmoearth_pretrain.internal.all_evals import FT_EVAL_TASKS
from olmoearth_pretrain.train.callbacks.evaluator_callback import DownstreamTaskConfig
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample

logger = logging.getLogger(__name__)


def dataset_kwargs(task: DownstreamTaskConfig) -> dict:
    """The get_eval_dataset extra kwargs DownstreamEvaluator._get_data_loader passes."""
    kw: dict = {}
    if task.dataset in ("pastis", "pastis128") and task.window_size is not None:
        kw["window_size"] = task.window_size
    if task.dataset not in DATASET_TO_CONFIG:  # registry dataset
        if task.window_size is not None:
            kw["window_size"] = task.window_size
        if task.label_at_center_pixel:
            kw["label_at_center_pixel"] = True
        if task.tile_samples:
            kw["tile_samples"] = True
        if task.dense_pack_dir:
            kw["dense_pack_dir"] = task.dense_pack_dir
    return kw


class TiledDataset(Dataset):
    """Every ``tile x tile`` crop (row-major) of each sample of a fixed-size dataset."""

    def __init__(self, ds: Dataset, tile: int, size: int) -> None:
        """``size``: the samples' (square) height/width; must be a multiple of ``tile``."""
        if size % tile:
            raise ValueError(f"sample size {size} is not a multiple of tile {tile}")
        self.ds, self.tile, self.per_side = ds, tile, size // tile
        self._cache: tuple[int, tuple[MaskedOlmoEarthSample, torch.Tensor]] | None = (
            None
        )

    def __len__(self) -> int:
        """Number of tiles."""
        return len(self.ds) * self.per_side**2  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> tuple[MaskedOlmoEarthSample, torch.Tensor]:
        """One tile: spatial (H, W, ...) fields and the (H, W) label cropped alike."""
        base, t = divmod(idx, self.per_side**2)
        if self._cache is None or self._cache[0] != base:
            self._cache = (base, self.ds[base])
        sample, label = self._cache[1]
        h, w = label.shape[-2:]
        r, c = divmod(t, self.per_side)
        rows = slice(r * self.tile, (r + 1) * self.tile)
        cols = slice(c * self.tile, (c + 1) * self.tile)
        d = {
            k: v[rows, cols]
            if isinstance(v, torch.Tensor)
            and v.ndim >= 3
            and tuple(v.shape[:2]) == (h, w)
            else v
            for k, v in sample.as_dict().items()
        }
        return MaskedOlmoEarthSample.from_dict(d), label[..., rows, cols]


def _window_keys(ds: Dataset) -> list[str]:
    """The group/name key of every sample of a (non-tiled) registry dataset, in order."""
    if len(ds) != len(ds.dataset):  # type: ignore[attr-defined,arg-type]
        raise ValueError("--split-file needs one sample per window (no tile_samples)")
    return [f"{w.group}/{w.name}" for w in ds.dataset.get_dataset_examples()]  # type: ignore[attr-defined]


def main() -> None:
    """Build packs for the requested tasks and splits."""
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True, help="comma-separated FT_EVAL_TASKS keys")
    p.add_argument("--out-root", required=True)
    p.add_argument("--name", default=None, help="pack name (single task only)")
    p.add_argument("--splits", default="train,valid,test")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--t-max", type=int, default=12)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--split-file", default=None, help="re-split JSON (single task)")
    p.add_argument("--tile", type=int, default=None, help="tile size (single task)")
    p.add_argument(
        "--tile-from",
        type=int,
        default=None,
        help="sample size for --tile (default: from sample 0)",
    )
    p.add_argument("--window-size", type=int, default=None, help="override window_size")
    p.add_argument("--dataset", default=None, help="override the task's dataset")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.abspath(__file__)),
    ).stdout.strip()  # nosec
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if (args.name or args.split_file or args.tile or args.window_size or args.dataset) and len(tasks) != 1:
        raise ValueError("--name / --split-file / --tile / --window-size / --dataset need exactly one task")
    resplit = json.load(open(args.split_file)) if args.split_file else None
    for name in tasks:
        task = FT_EVAL_TASKS[name]
        if args.window_size is not None:
            task = dataclasses.replace(task, window_size=args.window_size)
        if args.dataset is not None:
            task = dataclasses.replace(task, dataset=args.dataset)
        pack_name = args.name or task.dataset
        for split in args.splits.split(","):
            out = os.path.join(args.out_root, pack_name, split)
            t0 = time.time()

            def _ds(src_split: str) -> Dataset:
                return get_eval_dataset(
                    eval_dataset=task.dataset,
                    split=src_split,
                    label_fraction=task.label_fraction,
                    norm_stats_from_pretrained=task.norm_stats_from_pretrained,
                    input_modalities=task.input_modalities,
                    norm_method=task.norm_method,
                    **dataset_kwargs(task),
                )

            if resplit is not None:
                want = set(resplit[split])
                parts, found = [], set()
                for src in ("train", "valid", "test"):
                    src_ds = _ds(src)
                    keys = _window_keys(src_ds)
                    idx = [i for i, k in enumerate(keys) if k in want]
                    found.update(keys[i] for i in idx)
                    logger.info(f"{name} {split}: {len(idx)} windows from source {src}")
                    parts.append(Subset(src_ds, idx))
                ds: Dataset = ConcatDataset(parts)
                # windows the dataset index leaves out (e.g. missing layers) are dropped
                missing = sorted(want - found)
                if missing:
                    logger.warning(
                        f"{split}: {len(missing)} windows not in dataset: {missing}"
                    )
                if len(missing) > 0.01 * len(want):
                    raise ValueError(
                        f"{split}: found {len(found)} of {len(want)} windows"
                    )
            else:
                ds = _ds(split)
            if args.tile:
                size = args.tile_from or int(ds[0][1].shape[-1])
                ds = TiledDataset(ds, args.tile, size)
            n = build_pack(
                ds,
                out,
                t_max=args.t_max,
                num_workers=args.workers,
                chunk=args.chunk,
                provenance={
                    "task": name,
                    "split": split,
                    "split_file": args.split_file,
                    "tile": args.tile,
                    "olmoearth_pretrain_commit": commit,
                    "task_config": {
                        f.name: str(getattr(task, f.name))
                        for f in dataclasses.fields(task)
                    },
                    "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            logger.info(
                f"{name} {split}: {n} samples -> {out} ({time.time() - t0:.0f}s)"
            )


if __name__ == "__main__":
    main()
