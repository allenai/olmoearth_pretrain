"""``profile_ranks_rc.py`` with the dataloader workers at lower CPU priority.

The training process's forward+backward CPU time grows during a run (16 workers per
rank: 0.217 s around step 200, 0.288 s by step 1,000) from CPU contention with its
dataloader workers. Here every worker lowers its own priority (``os.nice(NICE)``)
in its init function, so the scheduler favors the training processes whenever
both want a CPU, while workers still use any idle CPU. No affinity changes.
Per-rank timing CSVs as in ``profile_ranks_rc.py``.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_ranks_rc  # noqa: E402  (applies the per-rank timing instrumentation)
from profile_ranks_rc import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
)

import olmoearth_pretrain.data.dataloader as dl_mod  # noqa: E402
from olmoearth_pretrain.internal.experiment import main  # noqa: E402

NICE = 10

_orig_worker_init = dl_mod._worker_ignore_sigterm


def _nice_worker_init(worker_id: int) -> None:
    _orig_worker_init(worker_id)
    niceness = os.nice(NICE)
    if worker_id == 0:
        print(
            f"WORKER_NICE local_rank={os.environ.get('LOCAL_RANK')} niceness={niceness}",
            flush=True,
        )


dl_mod._worker_ignore_sigterm = _nice_worker_init

assert profile_ranks_rc is not None  # keep the instrumentation import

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
