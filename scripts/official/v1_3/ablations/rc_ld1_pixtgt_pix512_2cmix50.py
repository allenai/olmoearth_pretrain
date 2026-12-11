"""``rc_ld1_pixtgt_pix512`` (the released v1.3 recipe) with 2c-decoded S2 on the online side for half the samples.

Per sample, with probability 0.5, the online encoder's ``sentinel2_l2a`` (all timesteps) is the olmoearth_compress
``compress_pb_2c`` step-200000 reconstruction of the same images (side H5s, 12 bands incl. 2c's predicted B01/B09);
the MIM targets and supervision always read the real S2 (``split_online_s2`` in latent_mim.py). S1, Landsat and the
maps stay real. Everything else is ``rc_ld1_pixtgt_pix512.py``. favyen 2026-12-11, card t-mefpme.

W&B project ``2026_12_11_2c_mix``; trained as ``v1_3_rc_ld1_pixtgt_pix512_2cmix50``.
"""

import logging
import os
import sys
from pathlib import Path

# DataLoader workers are spawned and read these at startup: big per-sample arrays (the [real | online] S2 is
# 128x128x12x24) then reuse heap memory instead of a fresh mmap + page faults per temporary. Measured on CPU
# (2026-12-11): __getitem__ 0.54 -> 0.08 s/sample with the decoded copy, 0.20 -> 0.05 without.
for _k, _v in (("MALLOC_MMAP_THRESHOLD_", "4294967296"), ("MALLOC_TRIM_THRESHOLD_", "4294967296"),
               ("MALLOC_TOP_PAD_", "1073741824")):
    os.environ.setdefault(_k, _v)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_visualize_config,
)
from base import build_dataset_config as _v13_dataset_config  # noqa: E402
from pure_perceiver_mix import build_mix_trainer_config  # noqa: E402
from rc_ld1_pix512 import build_model_config  # noqa: E402
from rc_pixtgt_pix512 import build_train_module_config  # noqa: E402

from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.train.olmo_core_patches import (  # noqa: E402
    drop_async_checkpoint_duration_metric,
)

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_3/ablations/rc_ld1_pixtgt_pix512_2cmix50.py"
WANDB_PROJECT = "2026_12_11_2c_mix"
S2_DECODED_H5_DIR = "/weka/dfive-default/favyen/olmoearth_compress/osm_sampling_2c_decoded"
S2_DECODED_PROB = 0.5

# olmo_core 2.6.0 records the async-save duration at a rank-dependent step, which hangs the gloo bookkeeping
# all-reduce (NAIP/NISAR runs, 10-26); see olmo_core_patches.
drop_async_checkpoint_duration_metric()


def build_dataset_config(common: CommonComponents) -> OlmoEarthDatasetConfig:
    """The v1.3 dataset plus the 2c-decoded S2 side files."""
    config = _v13_dataset_config(common)
    config.s2_decoded_h5_dir = S2_DECODED_H5_DIR
    config.s2_decoded_prob = S2_DECODED_PROB
    return config


def build_trainer_config(common: CommonComponents):
    """rc_ld1_pixtgt_pix512's loop evals (real inputs), re-importing THIS module."""
    config = build_mix_trainer_config(
        common, MODULE_PATH, ps4_student_evals=True, ps2_student_evals=True
    )
    config.callbacks["wandb"].project = WANDB_PROJECT
    return config


__all__ = [
    "build_common_components",
    "build_dataloader_config",
    "build_dataset_config",
    "build_model_config",
    "build_train_module_config",
    "build_trainer_config",
    "build_visualize_config",
]


def run() -> None:
    """Run the experiment."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )


if __name__ == "__main__":
    run()
