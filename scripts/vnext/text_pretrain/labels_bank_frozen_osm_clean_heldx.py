r"""labels_bank_frozen_osm_clean.py without the held-out-datasets eval's data (and with the bank month-shift fix).

Family B: the frozen published v1.3 and only the text head trains (20k steps), Qwen8 vocabulary with the OSM names,
open-set bank + pretraining windows with the OSM label store, clean split. Differs from labels_bank_frozen_qwen8_osm_clean
(control, 2 seeds) only by the filter files of heldout_exclusion.py (bank and pretraining windows of the held-out
datasets or within 1 km of their samples dropped) and the loader's handling of the bank's uncompacted timesteps
(OlmoEarthDataset._compact_stored_timesteps, on this branch).

python scripts/vnext/text_pretrain/labels_bank_frozen_osm_clean_heldx.py launch labels_bank_frozen_qwen8_osm_clean_heldx \
        ai2/jupiter --launch.num_gpus=8 --launch.priority=urgent '--launch.clusters=[ai2/jupiter,ai2/ceres]'
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import labels_bank_frozen_osm_clean as osm_arm  # noqa: E402
import text_mix_frozen  # noqa: E402
from heldout_exclusion import with_heldout_exclusion  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """The OSM arm's datasets, each filtered to samples clean of the held-out datasets."""
    return with_heldout_exclusion(osm_arm.build_dataset_config(common))


if __name__ == "__main__":
    main(
        common_components_builder=text_mix_frozen.build_common_components,
        model_config_builder=osm_arm.build_model_config,
        train_module_config_builder=text_mix_frozen.build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=text_mix_frozen.build_dataloader_config,
        trainer_config_builder=text_mix_frozen.build_trainer_config,
        visualize_config_builder=text_mix_frozen.build_visualize_config,
    )
