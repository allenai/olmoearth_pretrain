"""Shared builders for the six highres pretraining runs (card t-yqqszk, 2026-12-03).

Every run is NAIP+NISAR run C (``../nisar/nisar_naip_c.py``: the v1.3 control model
with pixel targets; per rank batch ``e ~ U{1..4}`` visible band sets, encoder budget
``e * hw^2 * t / 2 <= 512``, at most 1024 predicted input tokens per sample with every
map token predicted on top, patch-disc truncated to the decoder tokens, the same
shapes on every rank, grid ``hw <= 20``; 667,200 steps) with:

* no NISAR and no naip_10; ``highres`` (R, G, B) and ``highres_nir`` instead. Both are
  stored at 0.625 m (16 pixels per 10 m pixel) and every token is embedded from a fixed
  ``Modality.HIGHRES.token_pixels`` square input. Up to hr_c_distill that was 32 x 32
  (native at patch size 2, bilinear-up at 1, area-averaged at 4 and 8); on this branch
  it is 8 x 8 and the hr_c_fine* runs put ``m x m`` highres tokens in each base token
  (``FINE_*`` below; native 0.625 m at patch size ``p`` when ``m = 2 p``).
* data: set A = 500K osm_sampling samples without NAIP (128 x 128 tiles, highres
  absent), plus the highres chip sets at 64 and 32 (10 m pixels), each with up to 3
  highres images within the sample's 12 months and the v1.3 modalities. Every
  global batch comes from one set (``batch_per_sub_dataset``), in proportion to the set
  sizes unless a run sets sampling group fractions.

The run-specific knobs are the keyword arguments of the builders below. The entry
scripts (hr_c.py, ...) bind them.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "claude_findings"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nisar"))

import nisar_naip_c  # noqa: E402
from common import build_common_components as _v13_build_common_components  # noqa: E402
from common import build_trainer_config as _v13_build_trainer_config  # noqa: E402
from olmo_core.train.common import Duration  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import (  # noqa: E402
    CommonComponents,
    SubCmd,
)
from olmoearth_pretrain.train.olmo_core_patches import (  # noqa: E402
    drop_async_checkpoint_duration_metric,
)

# The async-save duration metric is recorded at a rank-dependent step and hangs the gloo
# bookkeeping all-reduce (see olmo_core_patches); run C had the same patch.
drop_async_checkpoint_duration_metric()

HIGHRES = Modality.HIGHRES.name
HIGHRES_NIR = Modality.HIGHRES_NIR.name

# Set A: osm_sampling (all v1.3 modalities; the filter indices refer to this H5's order).
OSM_SAMPLING_H5_DIR = (
    "/weka/dfive-default/helios/dataset/osm_sampling/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_glo30_gse_landsat_meta_canopy_height_naip_10_open_buildings_"
    "openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_viirs_worldcereal_worldcover_"
    "worldpop_wri_canopy_height_map/1138828"
)
# 500,000 random samples with no naip_10 and >= 1 of S2/S1/Landsat (README.txt there).
OSM_SAMPLING_FILTER = (
    "/weka/dfive-default/favyen/highres_pretrain/set_a/osm_sampling_no_naip_500k.npy"
)
# h5py_data_w_missing_timesteps_zstd_3_<size>_x_1/<modalities>/<N> under this root.
# HIGHRES_H5_ROOT (propagated to Beaker jobs by the launcher) overrides it, e.g. for
# smoke tests on a small H5 set.
HIGHRES_H5_ROOT = os.environ.get(
    "HIGHRES_H5_ROOT", "/weka/dfive-default/favyen/highres_pretrain/h5_full"
)
# Chip sizes used when present under HIGHRES_H5_ROOT (stage A has only 64; at least
# one must exist). Use a fixed root per run so restarts see the same sets.
HIGHRES_SIZES = [64, 32]
SET_A_GROUP = "osm_sampling"
HIGHRES_GROUP = "highres"

# Lazy per-node copy of the sample H5s on the container's local disk (jupiter/ceres
# have ~9 TiB free in /tmp): filled during the first epoch, read from there afterwards;
# a restarted job starts the copy again (2026-12-06, from favyen/20261206-gan-loss).
LOCAL_H5_CACHE_DIR = "/tmp/olmoearth_h5_cache"

# Fine highres tokens (hr_c_fine*): every highres-set rank batch draws m; each base
# token then holds m x m highres tokens (8 x 8 input each), so at patch size p a
# highres token covers 10 p / m metres. m = 4 is the expensive one.
FINE_FACTOR_CHOICES = [1, 2, 3, 4]
FINE_FACTOR_PROBS = [0.2, 0.4, 0.2, 0.2]
# Largest highres token grid side (base grid * m): 40 x 40 tokens = 320 x 320 pixels.
MAX_FINE_GRID = 40
# Visible highres tokens per sample and band set (divided by the batch's visible
# count, like the encoder budget) and predicted highres tokens per sample.
MAX_VISIBLE_FINE_TOKENS = 512
MAX_FINE_DECODE_TOKENS = 512

WANDB_PROJECT = "2026_12_03_highres_pretrain"
MAX_STEPS = 667_200


def highres_h5_dir(size: int) -> str:
    """The <modalities>/<N> directory of the highres H5s at one chip size."""
    parent = Path(HIGHRES_H5_ROOT) / f"h5py_data_w_missing_timesteps_zstd_3_{size}_x_1"
    dirs = [d for d in parent.glob("*/*") if d.name.isdigit()]
    if len(dirs) != 1:
        raise ValueError(f"expected one <modalities>/<N> dir under {parent}: {dirs}")
    return str(dirs[0])


def build_common_components_fn(highres_modalities: list[str]):
    """``build_common_components`` with the v1.3 modalities + ``highres_modalities``."""

    def build_common_components(
        script: str, cmd: SubCmd, run_name: str, cluster: str, overrides: list[str]
    ) -> CommonComponents:
        config = _v13_build_common_components(script, cmd, run_name, cluster, overrides)
        config.training_modalities = [
            *config.training_modalities,
            *highres_modalities,
        ]
        return config

    return build_common_components


def build_dataset_config(
    common: CommonComponents,
    highres_patch_sizes: list[int] | None = None,
    local_cache: bool = False,
) -> OlmoEarthConcatDatasetConfig:
    """Set A (highres absent) + the highres chip sets (64 and/or 32) under HIGHRES_H5_ROOT.

    ``highres_patch_sizes``: patch sizes of the highres-set batches (None = the
    loader's 1..8). Highres modalities that are not training modalities (ctrl_nohr,
    hr_c_rgb) are simply not read. ``local_cache``: read every set through
    ``LOCAL_H5_CACHE_DIR``.
    """
    local_cache_dir = LOCAL_H5_CACHE_DIR if local_cache else None
    highres_in_training = [
        m for m in (HIGHRES, HIGHRES_NIR) if m in common.training_modalities
    ]
    configs = [
        OlmoEarthDatasetConfig(
            h5py_dir=OSM_SAMPLING_H5_DIR,
            training_modalities=common.training_modalities,
            filter_idx_file=OSM_SAMPLING_FILTER,
            tile_size=128,
            absent_modalities=highres_in_training or None,
            sampling_group=SET_A_GROUP,
            local_cache_dir=local_cache_dir,
        )
    ]
    sizes = [
        size
        for size in HIGHRES_SIZES
        if (
            Path(HIGHRES_H5_ROOT) / f"h5py_data_w_missing_timesteps_zstd_3_{size}_x_1"
        ).is_dir()
    ]
    if not sizes:
        raise ValueError(
            f"no highres H5 sets ({HIGHRES_SIZES}) under {HIGHRES_H5_ROOT}"
        )
    for size in sizes:
        configs.append(
            OlmoEarthDatasetConfig(
                h5py_dir=highres_h5_dir(size),
                training_modalities=common.training_modalities,
                tile_size=size,
                patch_sizes=highres_patch_sizes,
                sampling_group=HIGHRES_GROUP,
                local_cache_dir=local_cache_dir,
            )
        )
    return OlmoEarthConcatDatasetConfig(dataset_configs=configs)


def build_train_module_config(
    common: CommonComponents,
    solo_visible_prob: float = 0.0,
    fine_tokens: bool = False,
):
    """Run C's train module; optionally highres-alone visible (see the masking docs).

    ``fine_tokens``: the fine-grid token caps of the masking (``FINE_*`` above).
    """
    config = nisar_naip_c.build_train_module_config(common)
    _set_solo(config.masking_config, common, solo_visible_prob)
    if fine_tokens:
        _set_fine(config.masking_config)
    return config


def build_dataloader_config(
    common: CommonComponents,
    solo_visible_prob: float = 0.0,
    highres_batch_fraction: float | None = None,
    num_workers: int | None = None,
    fine_tokens: bool = False,
) -> OlmoEarthDataLoaderConfig:
    """Run C's loader, one sub-dataset per global batch.

    ``highres_batch_fraction``: share of batches from the highres sets (None = by size).
    ``num_workers``: data loader workers per rank (None = run C's 16).
    ``fine_tokens``: highres on a fine grid nested in the base grid (``FINE_*`` above).
    """
    config = nisar_naip_c.build_dataloader_config(common)
    if num_workers is not None:
        config.num_workers = num_workers
    _set_solo(config.masking_config, common, solo_visible_prob)
    if fine_tokens:
        _set_fine(config.masking_config)
        config.fine_factor_choices = list(FINE_FACTOR_CHOICES)
        config.fine_factor_probs = list(FINE_FACTOR_PROBS)
        config.max_fine_grid = MAX_FINE_GRID
    config.batch_per_sub_dataset = True
    if highres_batch_fraction is not None:
        config.sampling_group_fractions = {
            SET_A_GROUP: 1 - highres_batch_fraction,
            HIGHRES_GROUP: highres_batch_fraction,
        }
    return config


def _set_fine(masking_config) -> None:
    strategy = masking_config.strategy_config
    strategy["max_visible_fixed_input_tokens"] = MAX_VISIBLE_FINE_TOKENS
    strategy["max_fixed_input_decode_tokens"] = MAX_FINE_DECODE_TOKENS


def _set_solo(masking_config, common: CommonComponents, prob: float) -> None:
    if prob <= 0:
        return
    assert HIGHRES in common.training_modalities
    strategy = masking_config.strategy_config
    strategy["solo_visible_prob"] = prob
    strategy["solo_visible_modalities"] = [
        m for m in (HIGHRES, HIGHRES_NIR) if m in common.training_modalities
    ]


def build_trainer_config(common: CommonComponents, module_path: str):
    """Run C's v1.3 in-loop evals re-importing ``module_path``; own W&B project, 667,200 steps."""
    trainer_config = _v13_build_trainer_config(common, module_path)
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    trainer_config.max_duration = Duration.steps(MAX_STEPS)
    return trainer_config
