"""``profile_ranks_rc.py`` with dataloader workers kept off cores reserved for training.

Like ``profile_ranks_rc_pinned.py`` (same per-rank core blocks: the first
``MAIN_CORES`` physical cores of each rank's block are reserved, the rest go to
that rank's workers), but the training process itself is NOT pinned: it keeps its
full affinity, so its communication and other helper threads can run anywhere,
while no worker ever runs on the reserved cores. In the pinned run, confining the
whole training process to 6 logical CPUs tripled the time outside forward/backward.
Per-rank timing CSVs as in ``profile_ranks_rc.py``.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Importing the pinned script installs its worker init, which pins a worker to the
# CPUs in OE_PROFILE_WORKER_CPUS when that variable is set (and does nothing else).
import profile_ranks_rc_pinned as pinned  # noqa: E402
from profile_ranks_rc import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
)

from olmoearth_pretrain.internal.experiment import main  # noqa: E402

if __name__ == "__main__" and "LOCAL_RANK" in os.environ:
    cpu_sets = pinned._cpu_sets(pinned.LOCAL_RANK)
    if cpu_sets is not None:
        reserved, workers = cpu_sets
        os.environ[pinned.WORKER_CPUS_ENV] = ",".join(str(c) for c in sorted(workers))
        print(
            f"CPU_RESERVED local_rank={pinned.LOCAL_RANK} reserved={sorted(reserved)} "
            f"workers={sorted(workers)} main_affinity={len(os.sched_getaffinity(0))} cpus",
            flush=True,
        )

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
