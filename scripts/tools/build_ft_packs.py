"""Build fast-FT packs (olmoearth_pretrain/evals/datasets/packed.py) for FT eval tasks.

Each split of each task is run once through the same eval dataset the FT harness builds
(DownstreamEvaluator._get_data_loader: same crops / tiles / normalization) and written to
``<out_root>/<pack name>/{train,valid,test}``. The pack name defaults to the task's dataset
name; tasks reading the same dataset with different inputs need distinct names.

    python scripts/tools/build_ft_packs.py --tasks pastis_year_aligned_ft \
        --out-root /weka/dfive-default/favyen/ftfast/packs --workers 48

A task's ``fast_pack_dir`` then points at ``<out_root>/<pack name>``.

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
import logging
import os
import subprocess  # nosec
import time

from olmoearth_pretrain.evals.datasets import get_eval_dataset
from olmoearth_pretrain.evals.datasets.configs import DATASET_TO_CONFIG
from olmoearth_pretrain.evals.datasets.packed import build_pack
from olmoearth_pretrain.internal.all_evals import FT_EVAL_TASKS
from olmoearth_pretrain.train.callbacks.evaluator_callback import DownstreamTaskConfig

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
    if (args.name or args.window_size or args.dataset) and len(tasks) != 1:
        raise ValueError("--name / --window-size / --dataset need exactly one task")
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
            ds = get_eval_dataset(
                eval_dataset=task.dataset,
                split=split,
                label_fraction=task.label_fraction,
                norm_stats_from_pretrained=task.norm_stats_from_pretrained,
                input_modalities=task.input_modalities,
                norm_method=task.norm_method,
                **dataset_kwargs(task),
            )
            n = build_pack(
                ds,
                out,
                t_max=args.t_max,
                num_workers=args.workers,
                chunk=args.chunk,
                provenance={
                    "task": name,
                    "split": split,
                    "olmoearth_pretrain_commit": commit,
                    "task_config": {
                        f.name: str(getattr(task, f.name))
                        for f in dataclasses.fields(task)
                    },
                    "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            logger.info(f"{name} {split}: {n} samples -> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
