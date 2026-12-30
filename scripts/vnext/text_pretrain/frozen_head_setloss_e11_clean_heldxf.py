r"""E14: frozen_head_setloss_clean_heldxf.py (FEH-S, the S* head) plus the six E11 label products as training labels.

Same frozen encoder, head, set loss, schedule, data and held-out + final-set exclusion as FEH-S. Three differences,
and only these (familyb/e14_e11_train/DESIGN.md in the piper-text-work session, written before any E14 result):
1. vocabulary: every dataset and the text head move from vocab_gemma_gea_new (5,057 names) to
   familyb/e14_e11_train/vocab_gemma_gea_e11 (the same 5,057 names, ids and EmbeddingGemma vectors unchanged, plus
   327 E11 legend names; held names and held synonyms never added);
2. legends: <vocab>/legends.json = FEH-S's 228 legends unchanged plus 6 ``e11:<product>`` legends
   (familyb/e14_e11_train/scripts/build_legends_e11.py);
3. one more dataset: the E11 windows (familyb/bank_only/h5/14299: NOAA C-CAP 2021, GLAD GLCLUC 2020, ESA CCI HRLC
   2019, Luxembourg LIS-L 2021, Finland MS-NFI 2023, Basque EUNIS 2019; 128 px at 10 m, S2 L2A + S1 of the label
   year, dense text_label channel 0 = the product's legend name), filtered by idx_text_usable_heldx.npy (10,266
   samples: clean-split "train" locations, > 1 km from every core-6 / HLS / Flanders held-out sample, FINAL test-set
   sample, benchmark test footprint, TerraMesh tile and clean-split text-eval window; re-checked by
   familyb/e14_e11_train/scripts/check_overlap.py).
Licence note: the Basque EUNIS licence (like the final set's Danish Section-3 data) is unconfirmed; internal research
use only.

python scripts/vnext/text_pretrain/frozen_head_setloss_e11_clean_heldxf.py launch \
        frozenhead_setloss_e11_a_v13pub_lw0.01_sw1 ai2/jupiter --launch.num_gpus=8 --launch.priority=urgent \
        '--launch.clusters=[ai2/jupiter,ai2/ceres]' --launch.follow=false \
        --model.text_head_config.label_weight=0.01 --model.text_head_config.label_set_weight=1.0 \
        --model.frozen_backbone_weights=/weka/dfive-default/agent/piperbots/2026-11-10-piperw-terramesh-eval/hf_v1_3_base \
        --trainer.callbacks.wandb.project=2026_12_23_text_work
(seed 2: name suffix _seed2 and --init_seed=2 --data_loader.seed=2)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import frozen_head_setloss_clean_heldxf as fehs  # noqa: E402
import text_mix  # noqa: E402
from frozen import build_train_module_config  # noqa: E402
from new_labels import NEW_H5PY_DIR, VOCAB_GEMMA_GEA_NEW  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

_W = "/weka/dfive-default/agent/favyen/2026-12-23-favyen-piper-text-work/familyb"
E11_H5PY_DIR = f"{_W}/bank_only/h5/14299"
E11_FILTER_TEXT_HELDX = f"{E11_H5PY_DIR}/idx_text_usable_heldx.npy"
VOCAB_GEMMA_GEA_E11 = f"{_W}/e14_e11_train/vocab_gemma_gea_e11"


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """FEH-S's model and head on the E11 vocabulary (legends.json next to it)."""
    config = fehs.build_model_config(common)
    head = config.text_head_config
    assert head is not None and head.label_vocab_dir == VOCAB_GEMMA_GEA_NEW and head.label_set_legends is None
    head.label_vocab_dir = VOCAB_GEMMA_GEA_E11
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """FEH-S's datasets (held-out- and final-set-excluded) on the E11 vocabulary, plus the E11 windows."""
    config = fehs.build_dataset_config(common)
    assert config.dataset_configs[-1].h5py_dir == NEW_H5PY_DIR
    for dataset in config.dataset_configs:
        if dataset.label_vocab_dir is not None:
            assert dataset.label_vocab_dir == VOCAB_GEMMA_GEA_NEW
            dataset.label_vocab_dir = VOCAB_GEMMA_GEA_E11
    e6 = config.dataset_configs[-1]
    config.dataset_configs.append(
        OlmoEarthDatasetConfig(
            h5py_dir=E11_H5PY_DIR,
            training_modalities=list(e6.training_modalities),
            label_vocab_dir=VOCAB_GEMMA_GEA_E11,
            text_holdout_spec=e6.text_holdout_spec,
            filter_idx_file=E11_FILTER_TEXT_HELDX,
        )
    )
    return config


if __name__ == "__main__":
    main(
        common_components_builder=text_mix.build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=text_mix.build_dataloader_config,
        trainer_config_builder=fehs.build_trainer_config,
        visualize_config_builder=text_mix.build_visualize_config,
    )
