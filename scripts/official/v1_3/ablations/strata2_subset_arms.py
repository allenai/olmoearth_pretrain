"""Data-size x location-diversity sweep on the v1.3 Base recipe (Strata batch-2 ``ctrl_s1`` arm).

Each arm is ``ctrl_s1`` (the release recipe + its never-trained slow EMA copy, data seed 1; launch
with ``--init_seed=1``) trained on a window-level subset of the osm_sampling pool, with the schedule
pinned to the release's 667,200 steps. Subsets (written by the 2026-12-03 subset job) live in
``SUBSET_DIR``; tile id = 4 * window + quadrant:

* ``W_<frac>``: whole export windows, all 4 quadrant tiles.
* ``Q_<frac>``: one fixed quadrant per window, so 4x as many distinct windows at the same tile count.
* ``GSW_<frac>``: GeoSelect twins of ``W_<frac>``: the same number of whole windows, picked by
  GeoSelect over per-window OlmoEarth v1.3 features inside the same pool (``GS_SUBSET_DIR``).
* ``Qr_all``: every window, one instance per window, a random quadrant drawn on each visit
  (``random_quadrant_per_window``). Same index structure and repeats as ``Q_25``; differs from it
  only in drawing the quadrant per visit instead of fixing it.

``num_dataset_repeats_per_epoch`` brings each epoch back to about the full pool's size, so short
subsets do not hit thousands of epoch boundaries; repeats are reshuffled within an epoch.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import strata2_arms  # noqa: E402

SUBSET_DIR = "/weka/dfive-default/gabrielt/coverage_diag/subsets"
GS_SUBSET_DIR = "/weka/dfive-default/gabrielt/coverage_diag/subsets_geoselect"
REPEATS = {"6p25": 16, "25": 4, "all": 4}


def make_subset_arm(subset: str, module_path: str) -> SimpleNamespace:
    """Builders for subset ``subset`` (e.g. ``"W_25"``) on the ctrl_s1 recipe."""
    frac = subset.split("_", 1)[1]
    base = strata2_arms.make_arm("ctrl_s1", module_path)

    def build_dataset_config(common):
        config = base.build_dataset_config(common)
        if subset == "Qr_all":
            config.random_quadrant_per_window = True
        else:
            subset_dir = GS_SUBSET_DIR if subset.startswith("GS") else SUBSET_DIR
            config.filter_idx_file = f"{subset_dir}/subset_{subset}.npy"
        return config

    def build_dataloader_config(common):
        config = base.build_dataloader_config(common)
        config.num_dataset_repeats_per_epoch = REPEATS[frac]
        return config

    def run() -> None:
        strata2_arms.main(
            common_components_builder=base.build_common_components,
            model_config_builder=base.build_model_config,
            train_module_config_builder=base.build_train_module_config,
            dataset_config_builder=build_dataset_config,
            dataloader_config_builder=build_dataloader_config,
            trainer_config_builder=base.build_trainer_config,
            visualize_config_builder=strata2_arms.build_visualize_config,
        )

    return SimpleNamespace(
        build_common_components=base.build_common_components,
        build_model_config=base.build_model_config,
        build_train_module_config=base.build_train_module_config,
        build_dataset_config=build_dataset_config,
        build_dataloader_config=build_dataloader_config,
        build_trainer_config=base.build_trainer_config,
        run=run,
    )
