"""Why do ranks finish a step at different times? Per-rank timing for the RC recipe.

Builds on ``profile_step_rc.py`` (record_function ranges and the timed gradient
all-reduce), with the torch profiler off by default. Every rank appends one CSV row
per step to ``<save_folder>/rank_timing/rank{R}.csv``:

    step, patch_size, height_px, timesteps, location_query_patch_size,
    present_modalities, dispatch_s, compute_s, enc_tokens, enc_max_len

* ``dispatch_s``: CPU time for ``train_batch`` (forward + backward issued).
* ``compute_s``: time until the GPU has finished that work (device sync after it).
* ``enc_tokens`` / ``enc_max_len``: encoder tokens kept after masking, and the padded
  length the encoder runs at (``Encoder.remove_masked_tokens``).
* ``present_modalities``: modalities with any non-missing value in the rank batch.

Near the end rank 0 logs "RANK_TIMING_SUMMARY": how far apart ranks finish per step,
and how much of each rank's deviation from its step's mean is explained by each
feature. The timing syncs perturb step time slightly; compare ranks, not runs.
"""

import functools
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_step_rc  # noqa: E402  (applies profile_step's instrumentation)
from olmo_core.train.callbacks import Callback  # noqa: E402
from profile_step import logger  # noqa: E402
from profile_step_rc import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)

from olmoearth_pretrain.data.constants import MISSING_VALUE  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.flexi_vit import Encoder  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModule,
)

_ENCODER_LENGTHS: list[tuple[torch.Tensor, torch.Tensor]] = []

_orig_remove = Encoder.remove_masked_tokens


def _recording_remove(x, mask):  # noqa: ANN001, ANN202
    out = _orig_remove(x, mask)
    _ENCODER_LENGTHS.append((out[3].sum().detach(), out[4].detach()))
    return out


Encoder.remove_masked_tokens = staticmethod(_recording_remove)

_orig_train_batch = LatentMIMTrainModule.train_batch


@functools.wraps(_orig_train_batch)
def _timed_train_batch(self, batch, dry_run: bool = False):  # noqa: ANN001, ANN202
    if dry_run or not torch.cuda.is_available():
        return _orig_train_batch(self, batch, dry_run)
    _ENCODER_LENGTHS.clear()
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = _orig_train_batch(self, batch, dry_run)
    dispatched = time.perf_counter()
    torch.cuda.synchronize()
    computed = time.perf_counter()

    patch_size, sample = batch[0], batch[1]
    lqps = batch[-1] if len(batch) > 2 else None
    height = timesteps = -1
    present = 0
    for name in sample._fields:
        value = getattr(sample, name)
        if name.endswith("_mask") or not torch.is_tensor(value) or value.ndim < 4:
            continue
        if bool((value != MISSING_VALUE).any()):
            present += 1
        if name == "sentinel2_l2a":
            height, timesteps = int(value.shape[1]), int(value.shape[3])
    enc_tokens = sum(int(n) for n, _ in _ENCODER_LENGTHS)
    enc_max = max((int(m) for _, m in _ENCODER_LENGTHS), default=0)

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    out_dir = Path(str(self.trainer.work_dir)) / "rank_timing"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"rank{rank}.csv", "a") as f:
        f.write(
            f"{self.trainer.global_step},{int(patch_size)},{height},{timesteps},"
            f"{lqps if lqps is not None else -1},{present},"
            f"{dispatched - start:.5f},{computed - start:.5f},{enc_tokens},{enc_max}\n"
        )
    return result


LatentMIMTrainModule.train_batch = _timed_train_batch


class RankTimingSummaryCallback(Callback):
    """Rank 0: summarize every rank's CSV a few steps before the end."""

    def post_step(self) -> None:
        """Log the summary once, 3 steps before max_steps."""
        if self.step != self.trainer.max_steps - 3 or torch.distributed.get_rank() != 0:
            return
        import pandas as pd

        out_dir = Path(str(self.trainer.work_dir)) / "rank_timing"
        cols = [
            "step",
            "ps",
            "h",
            "t",
            "lqps",
            "present",
            "dispatch_s",
            "compute_s",
            "enc_tokens",
            "enc_max_len",
        ]
        frames = []
        for path in sorted(out_dir.glob("rank*.csv")):
            df = pd.read_csv(path, header=None, names=cols)
            df["rank"] = int(path.stem[4:])
            frames.append(df)
        df = pd.concat(frames, ignore_index=True)
        df = df[df["step"] > 100]
        g = df.groupby("step")
        spread = (g["compute_s"].max() - g["compute_s"].min()).describe()
        disp_spread = (g["dispatch_s"].max() - g["dispatch_s"].min()).describe()
        feats = ["dispatch_s", "enc_tokens", "enc_max_len", "present", "lqps"]
        dev = df[["compute_s", *feats]] - g[["compute_s", *feats]].transform("mean")
        corr = dev.corr()["compute_s"].drop("compute_s")
        slowest = df.loc[g["compute_s"].idxmax(), "rank"].value_counts().sort_index()
        with pd.option_context("display.width", 200):
            logger.info(
                "RANK_TIMING_SUMMARY\n"
                f"rank-steps: {len(df)}\n"
                f"\n== per-step spread of compute_s (max - min over ranks) ==\n{spread}\n"
                f"\n== per-step spread of dispatch_s ==\n{disp_spread}\n"
                "\n== correlation with a rank's compute_s deviation from its step mean "
                f"==\n{corr}\n"
                f"\n== times each rank was slowest ==\n{slowest}\n"
                f"\n== mean per rank ==\n{df.groupby('rank')[cols[6:]].mean()}\n"
            )


def build_trainer_config(common: CommonComponents):
    """profile_step_rc's trainer with the torch profiler off and the rank summary on."""
    trainer_config = profile_step_rc.build_trainer_config(common)
    trainer_config.callbacks["profiler"].enabled = False
    trainer_config.add_callback("rank_timing_summary", RankTimingSummaryCallback())
    return trainer_config


if __name__ == "__main__":
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )
