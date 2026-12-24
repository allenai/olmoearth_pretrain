"""Launch script for evaluation allowing you to easily run all the evals for your model by just pointing at your training script."""

import importlib.util
import json
import os
import sys
from dataclasses import replace
from logging import getLogger
from typing import Any

from olmo_core.config import Config
from olmo_core.train.callbacks import (
    BeakerCallback,
    ConfigSaverCallback,
    GarbageCollectorCallback,
    GPUMemoryMonitorCallback,
)
from olmo_core.train.checkpoint import CheckpointerConfig
from olmo_core.train.common import Duration, LoadStrategy
from olmo_core.train.config import TrainerConfig
from upath import UPath

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.evals.balanced_trial import BalancedTrialConfig
from olmoearth_pretrain.evals.datasets.normalize import NormMethod
from olmoearth_pretrain.evals.metrics import EvalMetric
from olmoearth_pretrain.internal.constants import EVAL_WANDB_PROJECT, WANDB_ENTITY
from olmoearth_pretrain.internal.experiment import (
    CommonComponents,
    main,
)
from olmoearth_pretrain.model_loader import patch_legacy_encoder_config
from olmoearth_pretrain.nn.pooling import PoolingType
from olmoearth_pretrain.train.callbacks import (
    DownstreamEvaluatorCallbackConfig,
    OlmoEarthWandBCallback,
)
from olmoearth_pretrain.train.callbacks.evaluator_callback import (
    DownstreamTaskConfig,
    EvalMode,
)
from olmoearth_pretrain.train.train_module.train_module import _strip_unknown_fields

logger = getLogger(__name__)


def load_user_module(path: str) -> Any:
    """Load the user module from the given path."""
    logger.info(f"Loading user module from {path}")

    # Add the script's directory to sys.path so relative imports work
    script_dir = os.path.dirname(os.path.abspath(path))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    # Ensure helios shim is available for dynamic module loading
    # The helios shim's meta path finder needs to be active when the module executes
    try:
        import helios  # noqa: F401 # This ensures the helios shim is loaded and meta path finder is active
    except ImportError:
        pass  # If helios is not available, continue without it

    spec = importlib.util.spec_from_file_location("user_module", path)
    assert spec is not None
    user_mod = importlib.util.module_from_spec(spec)
    sys.modules["user_module"] = user_mod
    loader = spec.loader
    assert loader is not None
    loader.exec_module(user_mod)
    return user_mod


def _load_path_from_argv() -> str | None:
    """Extract the checkpoint path from a ``--trainer.load_path=...`` CLI override."""
    prefix = "--trainer.load_path="
    for arg in sys.argv:
        if arg.startswith(prefix):
            return arg[len(prefix) :]
    return None


def build_model_config_from_checkpoint(fallback_builder: Any) -> Any:
    """Wrap a model-config builder to reconstruct the architecture from a checkpoint.

    When ``LOAD_ARCH_FROM_CHECKPOINT`` is set, the returned builder reads
    ``{load_path}/config.json`` -- the fully-resolved config that ConfigSaverCallback
    writes alongside every checkpoint -- and deserializes its ``model`` block. This
    rebuilds the EXACT architecture the checkpoint weights expect, so train-time
    architecture overrides (e.g.
    ``--model.encoder_config.attention_pooler_config.pooler_dim=768``) do NOT
    need to be re-passed at eval time.

    Falls back to ``fallback_builder`` (the training module's ``build_model_config``)
    when no ``--trainer.load_path`` is given or the ``config.json`` is missing -- e.g.
    older checkpoints or baseline models -- so existing flows are unaffected.
    """

    def builder(common: Any) -> Any:
        load_path = _load_path_from_argv()
        if load_path is None:
            logger.warning(
                "LOAD_ARCH_FROM_CHECKPOINT is set but no --trainer.load_path was "
                "provided; falling back to the module's build_model_config."
            )
            return fallback_builder(common)
        config_path = UPath(load_path) / "config.json"
        if not config_path.exists():
            logger.warning(
                "LOAD_ARCH_FROM_CHECKPOINT is set but %s does not exist; falling back "
                "to the module's build_model_config.",
                config_path,
            )
            return fallback_builder(common)
        logger.info("Reconstructing model architecture from %s", config_path)
        # Use the same reconstruction pipeline as the train-module compatibility check
        # (patch legacy fields, strip fields unknown to the current schema) so the eval
        # model and that check agree exactly.
        config_dict = patch_legacy_encoder_config(json.loads(config_path.read_text()))
        return Config.from_dict(_strip_unknown_fields(config_dict["model"]))

    return builder


EVAL_TASKS = {
    "m_eurosat": DownstreamTaskConfig(
        dataset="m-eurosat",
        embedding_batch_size=128,
        num_workers=0,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        eval_interval=Duration.epochs(5),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        eval_mode=EvalMode.KNN,
        primary_metric=EvalMetric.ACCURACY,
    ),
    "similar_but_different": DownstreamTaskConfig(
        dataset="similar_but_different",
        embedding_batch_size=128,
        probe_batch_size=128,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(5),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.KNN,
        primary_metric=EvalMetric.ACCURACY,
    ),
    "m_forestnet": DownstreamTaskConfig(
        dataset="m-forestnet",
        embedding_batch_size=64,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=False,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        eval_interval=Duration.epochs(5),
        input_modalities=[Modality.LANDSAT.name],
        eval_mode=EvalMode.KNN,
        primary_metric=EvalMetric.ACCURACY,
    ),
    "m_bigearthnet": DownstreamTaskConfig(
        dataset="m-bigearthnet",
        embedding_batch_size=64,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        eval_interval=Duration.epochs(5),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        eval_mode=EvalMode.KNN,
        primary_metric=EvalMetric.MACRO_F1,
    ),
    "m_so2sat": DownstreamTaskConfig(
        dataset="m-so2sat",
        embedding_batch_size=128,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        eval_interval=Duration.epochs(5),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        eval_mode=EvalMode.KNN,
        primary_metric=EvalMetric.ACCURACY,
    ),
    "m_brick_kiln": DownstreamTaskConfig(
        dataset="m-brick-kiln",
        embedding_batch_size=128,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        eval_interval=Duration.epochs(5),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        eval_mode=EvalMode.KNN,
        primary_metric=EvalMetric.ACCURACY,
    ),
    "m_sa_crop_type": DownstreamTaskConfig(
        dataset="m-sa-crop-type",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=False,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.1,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "m_cashew_plant": DownstreamTaskConfig(
        dataset="m-cashew-plant",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=False,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.1,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "mados": DownstreamTaskConfig(
        dataset="mados",
        embedding_batch_size=128,
        probe_batch_size=128,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=False,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MICRO_F1,
    ),
    "sen1floods11": DownstreamTaskConfig(
        dataset="sen1floods11",
        embedding_batch_size=128,
        probe_batch_size=128,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL1.name],
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "pastis_sentinel2": DownstreamTaskConfig(
        dataset="pastis",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "pastis_sentinel1": DownstreamTaskConfig(
        dataset="pastis",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL1.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "pastis_sentinel1_sentinel2": DownstreamTaskConfig(
        dataset="pastis",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(20),
        input_modalities=[Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "pastis128_sentinel2": DownstreamTaskConfig(
        dataset="pastis128",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=2,
        pooling_type=PoolingType.MAX,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "pastis128_sentinel1": DownstreamTaskConfig(
        dataset="pastis128",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL1.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "pastis128_sentinel1_sentinel2": DownstreamTaskConfig(
        dataset="pastis128",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(20),
        input_modalities=[Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    # 50Cities: single-timestep S2+S1 land-cover segmentation, 64x64 tiles.
    # Three split modes (random / by_city / by_continent), each with an S2-only,
    # an S1-only, and an S1+S2 task. The split mode is carried by the dataset
    # name; the modality choice is the per-task input_modalities here.
    "fifty_cities_sentinel2": DownstreamTaskConfig(
        dataset="fifty_cities",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "fifty_cities_sentinel1": DownstreamTaskConfig(
        dataset="fifty_cities",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL1.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "fifty_cities_sentinel1_sentinel2": DownstreamTaskConfig(
        dataset="fifty_cities",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(20),
        input_modalities=[Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "fifty_cities_by_city_sentinel2": DownstreamTaskConfig(
        dataset="fifty_cities_by_city",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "fifty_cities_by_city_sentinel1": DownstreamTaskConfig(
        dataset="fifty_cities_by_city",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL1.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "fifty_cities_by_city_sentinel1_sentinel2": DownstreamTaskConfig(
        dataset="fifty_cities_by_city",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(20),
        input_modalities=[Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "fifty_cities_by_continent_sentinel2": DownstreamTaskConfig(
        dataset="fifty_cities_by_continent",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "fifty_cities_by_continent_sentinel1": DownstreamTaskConfig(
        dataset="fifty_cities_by_continent",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL1.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    "fifty_cities_by_continent_sentinel1_sentinel2": DownstreamTaskConfig(
        dataset="fifty_cities_by_continent",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(20),
        input_modalities=[Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
    ),
    # TODO: Auto-generate EVAL_TASKS from registry entries. Most of this config
    # (dataset name, task_type -> eval_mode, modalities) is not task-specific and
    # can be derived from EvalDatasetEntry. Only batch sizes and learning rates
    # need manual tuning. See: olmoearth_pretrain.evals.studio_ingest.registry
    "tolbi_crop": DownstreamTaskConfig(
        dataset="tolbi_crop",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=16,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.1,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
    ),
    # TODO: commenting out for now to avoid the errors.
    # "burnrisk_8d_nbac": DownstreamTaskConfig(
    #     dataset="burnrisk_8d_nbac",
    #     embedding_batch_size=32,
    #     probe_batch_size=16,
    #     patch_size=5,
    #     num_workers=4,
    #     pooling_type=PoolingType.MEAN,
    #     norm_stats_from_pretrained=True,
    #     norm_method=NormMethod.NORM_NO_CLIP_2_STD,
    #     probe_lr=0.0001,
    #     eval_interval=Duration.epochs(10),
    #     input_modalities=[Modality.SENTINEL2_L2A.name],
    #     epochs=50,
    #     eval_mode=EvalMode.LINEAR_PROBE,
    #     use_dice_loss=True,
    #     primary_metric=EvalMetric.CLASS_F1,
    #     primary_metric_class=1,
    # ),
    "yemen_crop": DownstreamTaskConfig(
        dataset="yemen_crop",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        eval_interval=Duration.epochs(10),
        probe_lr=0.001,
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
    ),
    "geo_ecosystem_annual_test": DownstreamTaskConfig(
        dataset="geo_ecosystem_annual_test",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.OVERALL_ACC,
    ),
    "forest_loss_driver": DownstreamTaskConfig(
        dataset="forest_loss_driver",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
    ),
    "nigeria_settlement": DownstreamTaskConfig(
        dataset="nigeria_settlement",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
    ),
    "nandi_crop_map": DownstreamTaskConfig(
        dataset="nandi_crop_map",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[
            Modality.SENTINEL2_L2A.name,
        ],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
    ),
    "awf_lulc_map": DownstreamTaskConfig(
        dataset="awf_lulc_map",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[
            Modality.SENTINEL2_L2A.name,
        ],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
    ),
    # AEF-style single-labeled-center-pixel S2 timeseries datasets, cropped to
    # 32x32 and ingested via the registry. Modeled as segmentation over
    # label_raster (nodata=255 elsewhere) -> linear probe, overall accuracy.
    "africa_crop_mask": DownstreamTaskConfig(
        dataset="africa_crop_mask",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.OVERALL_ACC,
    ),
    "canada_crops_coarse": DownstreamTaskConfig(
        dataset="canada_crops_coarse",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.OVERALL_ACC,
    ),
    "canada_crops_fine": DownstreamTaskConfig(
        dataset="canada_crops_fine",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.OVERALL_ACC,
    ),
    "descals": DownstreamTaskConfig(
        dataset="descals",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.OVERALL_ACC,
    ),
    "ethiopia_crops": DownstreamTaskConfig(
        dataset="ethiopia_crops",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.OVERALL_ACC,
    ),
    "glance": DownstreamTaskConfig(
        dataset="glance",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.OVERALL_ACC,
    ),
    "lcmap_lu": DownstreamTaskConfig(
        dataset="lcmap_lu",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.OVERALL_ACC,
    ),
    "us_trees": DownstreamTaskConfig(
        dataset="us_trees",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.OVERALL_ACC,
    ),
    "surface_fuels": DownstreamTaskConfig(
        dataset="surface_fuels",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.OVERALL_ACC,
    ),
    "kenya_intercropping": DownstreamTaskConfig(
        dataset="kenya_intercropping",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.OVERALL_ACC,
    ),
    # Vessel attribute datasets (single-timestep, centered vessel). Length is a
    # regression task (RMSE); type is a 9-class classification task. We enable
    # use_center_token because the crops are centered at the vessel; this way, we
    # use the token at the center spatial patch instead of pooling over all spatial
    # patches.
    "small_landsat_vessel_type": DownstreamTaskConfig(
        dataset="small_landsat_vessel_type",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.LANDSAT.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        use_center_token=True,
    ),
    "small_landsat_vessel_length": DownstreamTaskConfig(
        dataset="small_landsat_vessel_length",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.LANDSAT.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.RMSE,
        use_center_token=True,
    ),
    "small_sentinel1_vessel_type": DownstreamTaskConfig(
        dataset="small_sentinel1_vessel_type",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL1.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        use_center_token=True,
    ),
    "small_sentinel1_vessel_length": DownstreamTaskConfig(
        dataset="small_sentinel1_vessel_length",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL1.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.RMSE,
        use_center_token=True,
    ),
    "small_sentinel2_vessel_type": DownstreamTaskConfig(
        dataset="small_sentinel2_vessel_type",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        use_center_token=True,
    ),
    "small_sentinel2_vessel_length": DownstreamTaskConfig(
        dataset="small_sentinel2_vessel_length",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.RMSE,
        use_center_token=True,
    ),
    # GeoBench v2 (`gb2-*` datasets; keys use underscores for Hydra)
    "gb2_benv2": DownstreamTaskConfig(
        dataset="gb2-benv2",
        embedding_batch_size=16,
        probe_batch_size=16,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
        eval_mode=EvalMode.KNN,
        # Multilabel: GeoBench-2 reports micro-averaged mAP (threshold-free).
        primary_metric=EvalMetric.MICRO_MAP,
        epochs=50,
    ),
    "gb2_biomassters": DownstreamTaskConfig(
        dataset="gb2-biomassters",
        embedding_batch_size=8,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=1e-3,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        # RMSE (on z-scored targets) to match what GeoBench-2 reports/ranks on.
        primary_metric=EvalMetric.RMSE,
    ),
    "gb2_burn_scars": DownstreamTaskConfig(
        dataset="gb2-burn_scars",
        embedding_batch_size=8,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.1,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
        patch_size=4,
    ),
    # Only 1 SAR amplitude band is provided, so we pass it in as a Sentinel1
    # modality but only the "vv" band is used.
    "gb2_caffe": DownstreamTaskConfig(
        dataset="gb2-caffe",
        embedding_batch_size=8,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.1,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL1.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
        patch_size=4,
    ),
    "gb2_cloudsen12": DownstreamTaskConfig(
        dataset="gb2-cloudsen12",
        embedding_batch_size=8,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
        patch_size=4,
    ),
    "gb2_kuro_siwo": DownstreamTaskConfig(
        dataset="gb2-kuro_siwo",
        embedding_batch_size=16,
        probe_batch_size=16,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL1.name, Modality.SRTM.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
        patch_size=4,
    ),
    "gb2_spacenet2": DownstreamTaskConfig(
        dataset="gb2-spacenet2",
        embedding_batch_size=8,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
        patch_size=4,
    ),
    "gb2_spacenet7": DownstreamTaskConfig(
        dataset="gb2-spacenet7",
        embedding_batch_size=8,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.1,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
        patch_size=4,
    ),
    "gb2_flair2": DownstreamTaskConfig(
        dataset="gb2-flair2",
        embedding_batch_size=8,
        probe_batch_size=8,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.1,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
        patch_size=4,
    ),
    "gb2_fotw": DownstreamTaskConfig(
        dataset="gb2-fotw",
        embedding_batch_size=16,
        probe_batch_size=16,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.1,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
        patch_size=4,
    ),
    "gb2_treesatai": DownstreamTaskConfig(
        dataset="gb2-treesatai",
        embedding_batch_size=16,
        probe_batch_size=16,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        eval_interval=Duration.epochs(10),
        input_modalities=[Modality.SENTINEL2_L2A.name],
        eval_mode=EvalMode.KNN,
        # Multilabel: GeoBench-2 reports micro-averaged mAP (threshold-free).
        primary_metric=EvalMetric.MICRO_MAP,
        epochs=50,
    ),
    # this eval is very large and can lead to
    # OOM errors. Skipping for now.
    # "oil_spill_detection": DownstreamTaskConfig(
    #     dataset="oil_spill_detection",
    #     embedding_batch_size=128,
    #     probe_batch_size=8,
    #     num_workers=8,
    #     pooling_type=PoolingType.MEAN,
    #     norm_stats_from_pretrained=True,
    #     norm_method=NormMethod.NORM_NO_CLIP_2_STD,
    #     probe_lr=0.01,
    #     eval_interval=Duration.epochs(10),
    #     input_modalities=[Modality.SENTINEL1.name],
    #     epochs=50,
    #     eval_mode=EvalMode.LINEAR_PROBE,
    # ),
    "lfmc_woody_3k": DownstreamTaskConfig(
        dataset="lfmc_woody_3k",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.00005,
        eval_interval=Duration.epochs(10),
        input_modalities=[
            Modality.SENTINEL2_L2A.name,
        ],
        patch_size=4,
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
    ),
    "lfmc_woody_3k_s1_s2": DownstreamTaskConfig(
        dataset="lfmc_woody_3k",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.00005,
        eval_interval=Duration.epochs(10),
        input_modalities=[
            Modality.SENTINEL1.name,
            Modality.SENTINEL2_L2A.name,
        ],
        patch_size=4,
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
    ),
    "mapbiomas_3k_dense": DownstreamTaskConfig(
        dataset="mapbiomas_3k_dense",
        embedding_batch_size=32,
        probe_batch_size=8,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.001,
        eval_interval=Duration.epochs(10),
        input_modalities=[
            Modality.SENTINEL2_L2A.name,
        ],
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MACRO_F1,
    ),
    # "mapbiomas_3k_sparse": DownstreamTaskConfig(
    #     dataset="mapbiomas_3k_sparse",
    #     embedding_batch_size=32,
    #     probe_batch_size=8,
    #     num_workers=8,
    #     pooling_type=PoolingType.MEAN,
    #     norm_stats_from_pretrained=True,
    #     norm_method=NormMethod.NORM_NO_CLIP_2_STD,
    #     probe_lr=0.0001,
    #     eval_interval=Duration.epochs(10),
    #     input_modalities=[
    #         Modality.SENTINEL2_L2A.name,
    #     ],
    #     epochs=50,
    #     eval_mode=EvalMode.LINEAR_PROBE,
    #     primary_metric=EvalMetric.MACRO_F1,
    # ),
}

# Pretrain-subset evals read from frozen snapshots under presto_eval_sets, NOT
# from the live pretraining datasets: the live datasets are periodically
# cleaned up and are not reproducible to the sample when recreated, which both
# breaks these paths (the trailing dir name must equal the exact sample count)
# and silently changes the seed-derived eval splits. Snapshots are created with
# scripts/tools/20260611_snapshot_pretrain_eval_subset.py; the trailing count
# here must match the --total the snapshot was built with.
PRETRAIN_SUBSET_H5PY_DIR = "/weka/dfive-default/presto_eval_sets/pretrain_subset/osm_sampling/h5py_data_w_missing_timesteps_zstd_3_128_x_4/cdl_gse_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_worldpop_wri_canopy_height_map/98304"

# Auxiliary probe eval set: drawn from the osmbig corpus, which is disjoint
# from the osm_sampling pretraining corpus used in scripts/official/*. Using
# osmbig keeps WorldCover/OSM/SRTM probes out-of-sample. The other map
# modalities (CDL, WORLDCEREAL, WRI canopy) aren't present in osmbig, so their
# probes fall back to PRETRAIN_SUBSET_H5PY_DIR (in-distribution).
PRETRAIN_AUX_EVAL_H5PY_DIR = "/weka/dfive-default/presto_eval_sets/pretrain_subset/osmbig/h5py_data_w_missing_timesteps_zstd_3_128_x_4/landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcover/65536"

MAP_MODALITY_PROBE_INPUTS = [
    Modality.SENTINEL2_L2A.name,
]
MAP_MODALITY_PROBE_INPUT_SUFFIX = "_".join(MAP_MODALITY_PROBE_INPUTS)

# Additional input-modality combinations used only for the SRTM probe so we can
# compare elevation regression quality from S1, S2, and S1+S2 inputs.
SRTM_PROBE_INPUT_VARIANTS: list[list[str]] = [
    [Modality.SENTINEL1.name],
    [Modality.SENTINEL2_L2A.name, Modality.SENTINEL1.name],
]


def _map_modality_probe(
    *,
    dataset: str,
    target_modality: str,
    primary_metric: EvalMetric,
    h5py_dir: str,
    split_strategy: str = "random",
    input_modalities: list[str] | None = None,
) -> DownstreamTaskConfig:
    """Build a uniform DownstreamTaskConfig for a decode-only map modality probe."""
    return DownstreamTaskConfig(
        dataset=dataset,
        embedding_batch_size=16,
        probe_batch_size=4,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=False,
        eval_interval=Duration.epochs(10),
        input_modalities=input_modalities
        if input_modalities is not None
        else MAP_MODALITY_PROBE_INPUTS,
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        probe_lr=0.01,
        primary_metric=primary_metric,
        h5py_dir=h5py_dir,
        pretrain_target_modality=target_modality,
        pretrain_train_samples=6144,
        pretrain_valid_samples=3072,
        pretrain_test_samples=3072,
        pretrain_split_strategy=split_strategy,
    )


EVAL_TASKS.update(
    {
        # Out-of-sample probes (osmbig).
        f"pretrain_worldcover_probe_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_worldcover",
            target_modality=Modality.WORLDCOVER.name,
            primary_metric=EvalMetric.MIOU,
            h5py_dir=PRETRAIN_AUX_EVAL_H5PY_DIR,
        ),
        f"pretrain_osm_probe_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_osm",
            target_modality=Modality.OPENSTREETMAP_RASTER.name,
            primary_metric=EvalMetric.MIOU,
            h5py_dir=PRETRAIN_AUX_EVAL_H5PY_DIR,
        ),
        f"pretrain_srtm_regression_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_srtm",
            target_modality=Modality.SRTM.name,
            primary_metric=EvalMetric.NEG_RMSE,
            h5py_dir=PRETRAIN_AUX_EVAL_H5PY_DIR,
        ),
        # In-distribution probes (osm_sampling) for map modalities absent from osmbig.
        f"pretrain_canopy_regression_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_canopy",
            target_modality=Modality.WRI_CANOPY_HEIGHT_MAP.name,
            primary_metric=EvalMetric.NEG_RMSE,
            h5py_dir=PRETRAIN_SUBSET_H5PY_DIR,
        ),
        f"pretrain_cdl_probe_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_cdl",
            target_modality=Modality.CDL.name,
            primary_metric=EvalMetric.MIOU,
            h5py_dir=PRETRAIN_SUBSET_H5PY_DIR,
        ),
        f"pretrain_worldcereal_probe_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_worldcereal",
            target_modality=Modality.WORLDCEREAL.name,
            primary_metric=EvalMetric.MIOU,
            h5py_dir=PRETRAIN_SUBSET_H5PY_DIR,
        ),
        # Geographic-holdout variants: train/val/test split by spatial bins
        # so the test set is geographically disjoint from train.
        f"pretrain_worldcover_probe_geo_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_worldcover",
            target_modality=Modality.WORLDCOVER.name,
            primary_metric=EvalMetric.MIOU,
            h5py_dir=PRETRAIN_AUX_EVAL_H5PY_DIR,
            split_strategy="geographic",
        ),
        f"pretrain_osm_probe_geo_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_osm",
            target_modality=Modality.OPENSTREETMAP_RASTER.name,
            primary_metric=EvalMetric.MIOU,
            h5py_dir=PRETRAIN_AUX_EVAL_H5PY_DIR,
            split_strategy="geographic",
        ),
        f"pretrain_srtm_regression_geo_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_srtm",
            target_modality=Modality.SRTM.name,
            primary_metric=EvalMetric.NEG_RMSE,
            h5py_dir=PRETRAIN_AUX_EVAL_H5PY_DIR,
            split_strategy="geographic",
        ),
        f"pretrain_canopy_regression_geo_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_canopy",
            target_modality=Modality.WRI_CANOPY_HEIGHT_MAP.name,
            primary_metric=EvalMetric.NEG_RMSE,
            h5py_dir=PRETRAIN_SUBSET_H5PY_DIR,
            split_strategy="geographic",
        ),
        f"pretrain_cdl_probe_geo_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_cdl",
            target_modality=Modality.CDL.name,
            primary_metric=EvalMetric.MIOU,
            h5py_dir=PRETRAIN_SUBSET_H5PY_DIR,
            split_strategy="geographic",
        ),
        f"pretrain_worldcereal_probe_geo_{MAP_MODALITY_PROBE_INPUT_SUFFIX}": _map_modality_probe(
            dataset="pretrain_subset_worldcereal",
            target_modality=Modality.WORLDCEREAL.name,
            primary_metric=EvalMetric.MIOU,
            h5py_dir=PRETRAIN_SUBSET_H5PY_DIR,
            split_strategy="geographic",
        ),
        # SRTM elevation regression from S1-only and S2+S1 inputs, so we can
        # compare elevation signal across modality combinations.
        **{
            f"pretrain_srtm_regression_{'_'.join(inputs)}": _map_modality_probe(
                dataset="pretrain_subset_srtm",
                target_modality=Modality.SRTM.name,
                primary_metric=EvalMetric.NEG_RMSE,
                h5py_dir=PRETRAIN_AUX_EVAL_H5PY_DIR,
                input_modalities=inputs,
            )
            for inputs in SRTM_PROBE_INPUT_VARIANTS
        },
        **{
            f"pretrain_srtm_regression_geo_{'_'.join(inputs)}": _map_modality_probe(
                dataset="pretrain_subset_srtm",
                target_modality=Modality.SRTM.name,
                primary_metric=EvalMetric.NEG_RMSE,
                h5py_dir=PRETRAIN_AUX_EVAL_H5PY_DIR,
                split_strategy="geographic",
                input_modalities=inputs,
            )
            for inputs in SRTM_PROBE_INPUT_VARIANTS
        },
        # Embedding diagnostics on standard downstream datasets, so we can track
        # representation quality (effective rank / norm / cosine stats) on real
        # eval distributions alongside the probe metrics.
        "m_eurosat_embed_diag": DownstreamTaskConfig(
            dataset="m-eurosat",
            embedding_batch_size=128,
            num_workers=0,
            pooling_type=PoolingType.MEAN,
            norm_stats_from_pretrained=True,
            norm_method=NormMethod.NORM_NO_CLIP_2_STD,
            eval_interval=Duration.epochs(5),
            input_modalities=[Modality.SENTINEL2_L2A.name],
            eval_mode=EvalMode.EMBEDDING_DIAGNOSTICS,
        ),
        "pastis_sentinel2_embed_diag": DownstreamTaskConfig(
            dataset="pastis",
            embedding_batch_size=32,
            num_workers=2,
            pooling_type=PoolingType.MEAN,
            norm_stats_from_pretrained=True,
            eval_interval=Duration.epochs(50),
            input_modalities=[Modality.SENTINEL2_L2A.name],
            eval_mode=EvalMode.EMBEDDING_DIAGNOSTICS,
        ),
    }
)

# The AEF supplemental evaluation datasets (arXiv:2507.22291): S2 timeseries
# crops carrying a single labeled center pixel each, ingested via the registry
# (their plain 32x32 segmentation variants are defined above).
AEF_SUPPLEMENTAL_DATASETS = (
    "africa_crop_mask",
    "canada_crops_coarse",
    "canada_crops_fine",
    "descals",
    "ethiopia_crops",
    "glance",
    "lcmap_lu",
    "us_trees",
)

# Year-aligned re-exports (2026-08-04): the same labels and windows, but the
# imagery is twelve ASCENDING 30-day Sentinel-1 + Sentinel-2 layers spanning the
# calendar year of the label, matching what AEF and Tessera are built over. The
# parents feed OlmoEarth a trailing year from the observation date (canada,
# ethiopia, us_trees) or a fixed Sep-Aug year (pastis), so the published
# comparisons were not input-matched. See
# scripts/tools/reanchor_year_aligned_dataset.py.
AEF_SUPPLEMENTAL_YEAR_ALIGNED = (
    "ethiopia_crops_year_aligned",  # 2 530 windows
    "africa_crop_mask_year_aligned",  # 2 556
    "canada_crops_fine_year_aligned",  # 14 566
    "canada_crops_coarse_year_aligned",  # 16 079
    "descals_year_aligned",  # 17 477
    "lcmap_lu_year_aligned",  # 26 513
    "glance_year_aligned",  # 34 885
    "us_trees_year_aligned",  # 45 382
)

# Window size the embedding evals run at: the ws16 embedding-product convention
# (a 16x16 window around the labeled pixel), shared with the precomputed baselines.
EMBEDDING_EVAL_WINDOW_SIZES = (16,)


def _embedding_eval_batch_scale(window_size: int) -> int:
    """Batch-size multiplier keeping tokens per batch constant across ws.

    Each window carries (window_size/patch_size)^2 spatial tokens, so halving
    the window quarters the tokens per window; scaling the batch by
    (16/ws)^2 keeps the token throughput (and for PASTIS the
    one-stored-sample-per-batch tiling property) identical to ws16.
    """
    return (16 // window_size) ** 2


# AEF's per-dataset "Max Trial Size (n)" column (their Table 1, read per class),
# used directly as our per-class draw size. Keyed by dataset-name prefix so the
# _year_aligned re-exports inherit their parent's value.
AEF_MAX_TRIAL_CAPS = {
    "ethiopia_crops": 49,
    "canada_crops_fine": 75,
    "canada_crops_coarse": 68,
    "africa_crop_mask": 200,
    "descals": 200,
    "lcmap_lu": 300,
    "glance": 300,
    "us_trees": 300,
}
DEFAULT_AEF_MAX_TRIAL_CAP = 300


def _aef_max_trial_cap(dataset: str) -> int:
    """AEF's per-class draw cap for a dataset (300 unless Table 1 says otherwise)."""
    for prefix, cap in AEF_MAX_TRIAL_CAPS.items():
        if dataset.startswith(prefix):
            return cap
    return DEFAULT_AEF_MAX_TRIAL_CAP


def _aef_ps1_task(
    name: str,
    eval_mode: EvalMode,
    window_size: int = 16,
    input_modalities: list[str] | None = None,
) -> DownstreamTaskConfig:
    """AEF supplemental task under the per-pixel embedding-product convention.

    Each sample is center-cropped to a window_size x window_size window around
    its labeled pixel, OlmoEarth emits per-pixel (patch_size=1) embeddings
    int8 round-tripped like an embedding product, and only the labeled pixel's
    token is kept — the task runs as center-pixel classification
    (label_at_center_pixel + use_center_token). Balanced accuracy is the AEF
    paper's protocol metric.

    The KNN twin additionally runs AEF's balanced-trial protocol (their S4) on
    the embeddings it already materializes: a class-balanced draw from the
    pooled splits, scored on the remainder, repeated over AEF's k draws. It is
    hosted here rather than on the LP tasks because the KNN twin is the only
    single-instance job (embedding_eval_sweep.py emits one KNN job but eight LP
    jobs, one per swept LR), so the trials compute once instead of eight
    redundant times, and a neighbor lookup is the cheapest job to hang
    millisecond-scale closed-form fits off. The precomputed baselines (AEF,
    Tessera) run these same task objects, so they inherit the trials and stay
    directly comparable.
    """
    scale = _embedding_eval_batch_scale(window_size)
    return DownstreamTaskConfig(
        dataset=name,
        embedding_batch_size=32 * scale,
        probe_batch_size=8 * scale,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        probe_lr=0.01,
        eval_interval=Duration.epochs(10),
        input_modalities=input_modalities or [Modality.SENTINEL2_L2A.name],
        epochs=50,
        eval_mode=eval_mode,
        primary_metric=EvalMetric.BALANCED_ACCURACY,
        window_size=window_size,
        patch_size=1,
        quantize_embeddings=True,
        use_center_token=True,
        label_at_center_pixel=True,
        balanced_trial=(
            BalancedTrialConfig(cap=_aef_max_trial_cap(name))
            if eval_mode == EvalMode.KNN
            else None
        ),
    )


# Embedding-product evals: OlmoEarth scored under the same conventions as the
# precomputed embedding products (AEF/Tessera) — per-pixel (patch_size=1)
# embeddings from fixed windows, int8 round-tripped. OlmoEarth checkpoints
# run every window size in EMBEDDING_EVAL_WINDOW_SIZES by default (ws16 is
# the product-parity convention; ws8/ws4/ws1 ablate the spatial context the
# embeddings are computed from). Kept separate from EVAL_TASKS and swept by
# embedding_eval_sweep.py (EMBEDDING_EVALS=1), which holds normalization
# fixed to pretraining stats and sweeps only the probe LR for olmoearth /
# aef / tessera_v2_precomputed. The precomputed baselines run these same tasks
# with input_modalities overridden to the embedding modality and
# quantize_embeddings=False (they are already int8 at source); they keep one
# task per dataset, so they stay ws16-only.
#
# The AEF supplemental tasks are effectively pixel-wise classification, so each
# gets a KNN twin (`_knn`). The PASTIS tasks stay LP-only: their dense labels
# flatten to millions of train pixels, and KNN keeps every one as a reference
# point (cost scales with train x query pixels), unlike the LP which compresses
# them into a single weight matrix.
#
# The PASTIS tasks run on `pastis_rslearn`, an rslearn export that mirrors the
# pretraining dataset (12 monthly Planetary Computer mosaics per sensor on the
# native PASTIS patch grid; see
# olmoearth_pretrain/evals/datasets/pastis_rslearn_export.py) rather than the
# imagery shipped with the PASTIS benchmark. Each 128x128 patch is tiled into
# 16x16 windows (tile_samples). The gse/tessera layers were converted from the
# embeddings previously fetched by pastis_processor.py --embedding_products.


def _pastis_ps1_task(
    input_modalities: list[str], window_size: int = 16
) -> DownstreamTaskConfig:
    """PASTIS (rslearn export) under the per-pixel embedding-product convention."""
    scale = _embedding_eval_batch_scale(window_size)
    return DownstreamTaskConfig(
        dataset="pastis_rslearn",
        # At ws16, 64 = one full 128x128 stored sample (8x8 tiles of 16x16)
        # per batch, so each DataLoader worker's batch maps to exactly one
        # base-sample load with the tiled-__getitem__ cache; the (16/ws)^2
        # scaling preserves both that mapping and the tokens per batch at
        # smaller window sizes. Peak GPU memory at ws16 batch 32 was ~7.6GB,
        # so 64 stays far from OOM.
        embedding_batch_size=64 * scale,
        probe_batch_size=8 * scale,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        probe_lr=0.1,
        eval_interval=Duration.epochs(50),
        input_modalities=input_modalities,
        epochs=50,
        eval_mode=EvalMode.LINEAR_PROBE,
        primary_metric=EvalMetric.MIOU,
        window_size=window_size,
        patch_size=1,
        tile_samples=True,
        quantize_embeddings=True,
    )


# The _pretrain_export suffix marks that the PASTIS tasks read the
# pastis_rslearn pretraining-mirror export, distinguishing their metrics from
# earlier pastis_ws16_ps1_* runs on the benchmark-shipped imagery. One task
# set per window size in EMBEDDING_EVAL_WINDOW_SIZES, ws16 first.
EMBEDDING_EVAL_TASKS = {}
for _ws in EMBEDDING_EVAL_WINDOW_SIZES:
    EMBEDDING_EVAL_TASKS.update(
        {
            f"pastis_ws{_ws}_ps1_sentinel2_pretrain_export": _pastis_ps1_task(
                [Modality.SENTINEL2_L2A.name], window_size=_ws
            ),
            f"pastis_ws{_ws}_ps1_sentinel1_sentinel2_pretrain_export": (
                _pastis_ps1_task(
                    [Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
                    window_size=_ws,
                )
            ),
            **{
                f"{name}_ws{_ws}_ps1": _aef_ps1_task(
                    name, EvalMode.LINEAR_PROBE, window_size=_ws
                )
                for name in AEF_SUPPLEMENTAL_DATASETS
            },
            **{
                f"{name}_ws{_ws}_ps1_knn": _aef_ps1_task(
                    name, EvalMode.KNN, window_size=_ws
                )
                for name in AEF_SUPPLEMENTAL_DATASETS
            },
        }
    )

# Year-aligned tasks, ws16 only, on the full Sentinel-1 + Sentinel-2 + Landsat
# input (the sensor-fair match to AEF, which fuses Landsat internally). Same
# naming convention as the pastis embedding tasks.
#
# Each gets a linear-probe and a kNN variant, like its parent task above: the
# AEF paper scores every dataset as best-of-{kNN-1, kNN-3, linear}, so dropping
# kNN here would compare our linear-probe number against their best-of-three.
_YEAR_ALIGNED_MODALITIES = {
    "sentinel1_sentinel2_landsat": [
        Modality.SENTINEL1.name,
        Modality.SENTINEL2_L2A.name,
        Modality.LANDSAT.name,
    ],
}
for _suffix, _modalities in _YEAR_ALIGNED_MODALITIES.items():
    EMBEDDING_EVAL_TASKS.update(
        {
            f"{name}_ws16_ps1_{_suffix}": _aef_ps1_task(
                name,
                EvalMode.LINEAR_PROBE,
                window_size=16,
                input_modalities=_modalities,
            )
            for name in AEF_SUPPLEMENTAL_YEAR_ALIGNED
        }
    )
    EMBEDDING_EVAL_TASKS.update(
        {
            f"{name}_ws16_ps1_{_suffix}_knn": _aef_ps1_task(
                name,
                EvalMode.KNN,
                window_size=16,
                input_modalities=_modalities,
            )
            for name in AEF_SUPPLEMENTAL_YEAR_ALIGNED
        }
    )

# pastis_year_aligned keeps the pastis conventions (128x128 stored samples,
# tile_samples, mIoU) rather than the AEF center-pixel ones, so it reuses the
# pastis helper with its dataset name overridden.
EMBEDDING_EVAL_TASKS.update(
    {
        "pastis_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat": replace(
            _pastis_ps1_task(
                [
                    Modality.SENTINEL1.name,
                    Modality.SENTINEL2_L2A.name,
                    Modality.LANDSAT.name,
                ],
                window_size=16,
            ),
            dataset="pastis_year_aligned",
        ),
    }
)

EMBED_DIAG_TASKS = {
    "pretrain_subset": DownstreamTaskConfig(
        dataset="pretrain_subset",
        embedding_batch_size=4,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=False,
        eval_interval=Duration.epochs(1),
        input_modalities=[
            Modality.SENTINEL2_L2A.name,
            Modality.SENTINEL1.name,
            Modality.LANDSAT.name,
        ],
        eval_mode=EvalMode.EMBEDDING_DIAGNOSTICS,
        h5py_dir=PRETRAIN_SUBSET_H5PY_DIR,
        pretrain_max_samples=256,
    ),
}

FT_EVAL_TASKS = {
    "m_eurosat": DownstreamTaskConfig(
        dataset="m-eurosat",
        ft_batch_size=64,
        num_workers=0,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        epochs=50,
        primary_metric=EvalMetric.ACCURACY,
    ),
    "m_bigearthnet": DownstreamTaskConfig(
        dataset="m-bigearthnet",
        ft_batch_size=16,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        epochs=50,
        primary_metric=EvalMetric.MACRO_F1,
    ),
    "m_so2sat": DownstreamTaskConfig(
        dataset="m-so2sat",
        ft_batch_size=16,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        epochs=50,
        primary_metric=EvalMetric.ACCURACY,
    ),
    "m_sa_crop_type": DownstreamTaskConfig(
        dataset="m-sa-crop-type",
        ft_batch_size=8,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=False,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        epochs=50,
        primary_metric=EvalMetric.MIOU,
    ),
    "mados": DownstreamTaskConfig(
        dataset="mados",
        ft_batch_size=16,
        num_workers=8,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=False,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        epochs=50,
        primary_metric=EvalMetric.MICRO_F1,
    ),
    "m_brick_kiln": DownstreamTaskConfig(
        dataset="m-brick-kiln",
        ft_batch_size=64,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        epochs=50,
        primary_metric=EvalMetric.ACCURACY,
    ),
    "sen1floods11": DownstreamTaskConfig(
        dataset="sen1floods11",
        ft_batch_size=32,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        epochs=50,
        primary_metric=EvalMetric.MIOU,
    ),
    "pastis_sentinel2": DownstreamTaskConfig(
        dataset="pastis",
        ft_batch_size=16,
        num_workers=2,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        primary_metric=EvalMetric.MIOU,
    ),
    "m_forestnet": DownstreamTaskConfig(
        dataset="m-forestnet",
        ft_batch_size=4,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=False,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        epochs=50,
        primary_metric=EvalMetric.ACCURACY,
    ),
    # Cashew plant requires a larger patch size; 16 performed best.
    "m_cashew_plant": DownstreamTaskConfig(
        dataset="m-cashew-plant",
        ft_batch_size=4,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=False,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        epochs=50,
        patch_size=16,
        primary_metric=EvalMetric.MIOU,
    ),
    # GeoBench v2 (same ``dataset=`` strings and modalities as EVAL_TASKS gb2_*).
    "gb2_benv2": DownstreamTaskConfig(
        dataset="gb2-benv2",
        ft_batch_size=2,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=[Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
        epochs=50,
        # Multilabel: GeoBench-2 reports micro-averaged mAP (threshold-free),
        # not macro-F1 at a fixed 0.5 threshold.
        primary_metric=EvalMetric.MICRO_MAP,
    ),
    "gb2_biomassters": DownstreamTaskConfig(
        dataset="gb2-biomassters",
        ft_batch_size=2,
        ft_grad_accum_steps=4,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=[Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
        epochs=50,
        # RMSE (on z-scored targets) to match what GeoBench-2 reports/ranks on.
        primary_metric=EvalMetric.RMSE,
    ),
    "gb2_burn_scars": DownstreamTaskConfig(
        dataset="gb2-burn_scars",
        ft_batch_size=2,
        ft_grad_accum_steps=4,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        patch_size=4,
        primary_metric=EvalMetric.MIOU,
    ),
    # Only 1 SAR amplitude band is provided, so we pass it in as a Sentinel1
    # modality but only the "vv" band is used.
    "gb2_caffe": DownstreamTaskConfig(
        dataset="gb2-caffe",
        ft_batch_size=2,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=[Modality.SENTINEL1.name],
        epochs=50,
        patch_size=4,
        primary_metric=EvalMetric.MIOU,
    ),
    "gb2_cloudsen12": DownstreamTaskConfig(
        dataset="gb2-cloudsen12",
        ft_batch_size=2,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        patch_size=4,
        primary_metric=EvalMetric.MIOU,
    ),
    "gb2_kuro_siwo": DownstreamTaskConfig(
        dataset="gb2-kuro_siwo",
        ft_batch_size=2,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=[Modality.SENTINEL1.name, Modality.SRTM.name],
        epochs=50,
        patch_size=4,
        primary_metric=EvalMetric.MIOU,
    ),
    "gb2_spacenet2": DownstreamTaskConfig(
        dataset="gb2-spacenet2",
        ft_batch_size=2,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        patch_size=4,
        primary_metric=EvalMetric.MIOU,
    ),
    "gb2_spacenet7": DownstreamTaskConfig(
        dataset="gb2-spacenet7",
        ft_batch_size=2,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        patch_size=4,
        primary_metric=EvalMetric.MIOU,
    ),
    "gb2_flair2": DownstreamTaskConfig(
        dataset="gb2-flair2",
        ft_batch_size=2,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        patch_size=4,
        primary_metric=EvalMetric.MIOU,
    ),
    "gb2_fotw": DownstreamTaskConfig(
        dataset="gb2-fotw",
        ft_batch_size=4,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        patch_size=4,
        primary_metric=EvalMetric.MIOU,
    ),
    "gb2_treesatai": DownstreamTaskConfig(
        dataset="gb2-treesatai",
        ft_batch_size=2,
        num_workers=4,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=[Modality.SENTINEL2_L2A.name],
        epochs=50,
        # Multilabel: GeoBench-2 reports micro-averaged mAP (threshold-free),
        # not macro-F1 at a fixed 0.5 threshold.
        primary_metric=EvalMetric.MICRO_MAP,
    ),
}

# Fine-tuning on the Strata target suite (favyen, 2026-10-14; allenai/olmoearth_strata).
# AEF year-aligned + PASTIS follow the open-set FT recipe (favyen/20260712-open-set
# scripts/official/v1_3/open_set_aef_clean/ft_eval_tasks.py): S1 + S2 + Landsat
# year-aligned imagery, patch size 4, one location query per pixel, AEF tasks
# center-cropped to 16 px and scored at the labeled pixel. LFMC and MapBiomas mirror
# their EVAL_TASKS probes with the encoder fine-tuned.
_STRATA_FT_MODALITIES = [
    Modality.SENTINEL1.name,
    Modality.SENTINEL2_L2A.name,
    Modality.LANDSAT.name,
]
STRATA_FT_NUM_WORKERS = 24


def _strata_aef_ft_task(dataset: str) -> DownstreamTaskConfig:
    """One AEF supplemental year-aligned dataset as center-pixel fine-tuned classification."""
    return DownstreamTaskConfig(
        dataset=dataset,
        ft_batch_size=32,
        num_workers=STRATA_FT_NUM_WORKERS,
        pooling_type=PoolingType.MEAN,
        norm_stats_from_pretrained=True,
        norm_method=NormMethod.NORM_NO_CLIP_2_STD,
        input_modalities=_STRATA_FT_MODALITIES,
        epochs=50,
        eval_mode=EvalMode.FINETUNE,
        primary_metric=EvalMetric.BALANCED_ACCURACY,
        window_size=16,
        patch_size=4,
        location_query_patch_size=1,
        use_center_token=True,
        label_at_center_pixel=True,
    )


FT_EVAL_TASKS.update(
    {
        **{
            f"{name}_ft": _strata_aef_ft_task(name)
            for name in AEF_SUPPLEMENTAL_YEAR_ALIGNED
        },
        "pastis_year_aligned_ft": DownstreamTaskConfig(
            dataset="pastis_year_aligned",
            ft_batch_size=16,
            num_workers=STRATA_FT_NUM_WORKERS,
            pooling_type=PoolingType.MEAN,
            norm_stats_from_pretrained=True,
            input_modalities=_STRATA_FT_MODALITIES,
            epochs=50,
            eval_mode=EvalMode.FINETUNE,
            primary_metric=EvalMetric.MIOU,
            window_size=32,
            tile_samples=True,
            patch_size=4,
            location_query_patch_size=1,
        ),
        "lfmc_woody_3k_s1_s2_ft": replace(
            EVAL_TASKS["lfmc_woody_3k_s1_s2"],
            eval_mode=EvalMode.FINETUNE,
            ft_batch_size=8,
            location_query_patch_size=1,
        ),
        "mapbiomas_3k_dense_ft": replace(
            EVAL_TASKS["mapbiomas_3k_dense"],
            eval_mode=EvalMode.FINETUNE,
            ft_batch_size=8,
            location_query_patch_size=1,
        ),
        # WorldCover 200 per class (favyen 2026-11-27; rslp
        # data/olmoearth_evals/tasks/worldcover_200_per_class.yaml): 12 monthly S2 of 2016,
        # center-cropped to 32 px around the labeled 10x10 Geo-Wiki block; best epoch by
        # val pixel accuracy as in the rslp recipe (mIoU also logged). Ingest split the
        # source val group into val + test.
        "worldcover_200_per_class_ft": DownstreamTaskConfig(
            dataset="worldcover_200_per_class",
            ft_batch_size=16,
            num_workers=STRATA_FT_NUM_WORKERS,
            pooling_type=PoolingType.MEAN,
            norm_stats_from_pretrained=True,
            input_modalities=[Modality.SENTINEL2_L2A.name],
            epochs=50,
            eval_mode=EvalMode.FINETUNE,
            primary_metric=EvalMetric.OVERALL_ACC,
            window_size=32,
            patch_size=4,
            location_query_patch_size=1,
        ),
    }
)

# Solar farm segmentation (rslp data/olmoearth_evals/tasks/solar_farm_mm.yaml; favyen
# 2026-12-05, efficient-model FT suite): ~430 px windows of 4 Sentinel-2 + 4 Sentinel-1
# ascending images over ~6 months, 2 classes (background / solar farm), split by
# olmoearth_evals_split (train 1776 / val 923 / test 862 windows). The eval dataset's
# model.yaml reads every 64 px crop of each window (rslearn load_all_crops; rslp used
# random 128 px crops for train). Meant to be run from its fast pack (below).
FT_EVAL_TASKS["solar_farm_ft"] = DownstreamTaskConfig(
    dataset="solar_farm",
    ft_batch_size=16,
    num_workers=STRATA_FT_NUM_WORKERS,
    pooling_type=PoolingType.MEAN,
    norm_stats_from_pretrained=True,
    input_modalities=[Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
    epochs=50,
    eval_mode=EvalMode.FINETUNE,
    # ~1% of pixels are solar: select on the solar class's F1 (Dice; IoU = F1 / (2 - F1),
    # reported as iou_class_1), not mIoU/accuracy, which the background class dominates.
    primary_metric=EvalMetric.CLASS_F1,
    primary_metric_class=1,
    patch_size=4,
    location_query_patch_size=1,
)

# Fast FT suite (favyen 2026-12-05, efficient-model FT evals): the same tasks read from
# packs built once by scripts/tools/build_ft_packs.py (evals/datasets/packed.py), copied
# to node-local disk per job, with persistent workers, and the linear segmentation head
# sized to the label grid (ft_linear_head_fix), and no per-pixel auroc/prauc in per-epoch
# validation (ft_epoch_val_score_metrics; final val/test still report them). Samples
# equal the source loader's up to float16 rounding of the normalized imagery.
FAST_FT_PACK_ROOT = "/weka/dfive-default/favyen/ftfast/packs"
FAST_FT_NUM_WORKERS = 8
for _src, _extra in {
    "pastis_year_aligned_ft": {},
    "worldcover_200_per_class_ft": {},
    "lfmc_woody_3k_s1_s2_ft": {},
    # 64,768 train crops: 16384 per epoch (as rslp's random sampler); per-epoch model
    # selection on a fixed 8192-crop val subset, test on every test crop.
    "solar_farm_ft": {
        "fast_train_samples_per_epoch": 16384,
        "fast_val_max_samples": 8192,
    },
}.items():
    FT_EVAL_TASKS[_src.removesuffix("_ft") + "_fast_ft"] = replace(
        FT_EVAL_TASKS[_src],
        fast_pack_dir=f"{FAST_FT_PACK_ROOT}/{FT_EVAL_TASKS[_src].dataset}",
        num_workers=FAST_FT_NUM_WORKERS,
        ft_linear_head_fix=True,
        ft_epoch_val_score_metrics=False,
        **_extra,
    )

# ps4-vs-ps8 task screen (favyen 2026-12-07, efficient-model FT suite): candidate tasks for a
# 5-task suite where finer patches should matter, all from fast packs named screen_<key>
# (scripts/tools/build_ft_packs.py; FLD uses a re-split file, gb2 burn scars --tile 64; see
# agent/favyen/2026-12-05-favyen-ft-efficient-model/task_inventory/screen/README.md).
# Point-labeled segmentation rasters become center-pixel classification at 32 px (so ps8 still
# has a 4x4 token grid) read from the labeled pixel's 1 px location token.
SCREEN_PACK_ROOT = FAST_FT_PACK_ROOT


def _screen_task(
    dataset: str, modalities: list[str], **kw: Any
) -> DownstreamTaskConfig:
    return DownstreamTaskConfig(
        dataset=dataset,
        **{
            "ft_batch_size": 32,
            "num_workers": FAST_FT_NUM_WORKERS,
            "pooling_type": PoolingType.MEAN,
            "norm_stats_from_pretrained": True,
            "norm_method": NormMethod.NORM_NO_CLIP_2_STD,
            "input_modalities": modalities,
            "epochs": 50,
            "eval_mode": EvalMode.FINETUNE,
            "patch_size": 4,
            "location_query_patch_size": 1,
            "ft_linear_head_fix": True,
            "ft_epoch_val_score_metrics": False,
            **kw,
        },
    )


def _screen_point_task(
    dataset: str, modalities: list[str], **kw: Any
) -> DownstreamTaskConfig:
    return _screen_task(
        dataset,
        modalities,
        window_size=32,
        use_center_token=True,
        label_at_center_pixel=True,
        **kw,
    )


_S2 = [Modality.SENTINEL2_L2A.name]
SCREEN_FT_TASKS = {
    # 64 px single-date S2 chips centered on the vessel (classification / regression tasks
    # cannot be center-cropped by the loader, so they stay at 64 px).
    "small_sentinel2_vessel_length": _screen_task(
        "small_sentinel2_vessel_length",
        _S2,
        use_center_token=True,
        primary_metric=EvalMetric.RMSE,
    ),
    "small_sentinel2_vessel_type": _screen_task(
        "small_sentinel2_vessel_type", _S2, use_center_token=True
    ),
    # *_fullwin: the same windows with model.yaml random crops removed (they can drop the
    # single labeled pixel); the loader's crop centers 32 px on it instead.
    "nandi_crop_map": _screen_point_task("nandi_crop_map_fullwin", _S2),
    "kenya_intercropping": _screen_point_task(
        "kenya_intercropping_fullwin", _S2, primary_metric=EvalMetric.ACCURACY
    ),
    **{
        name: _screen_point_task(
            name, _STRATA_FT_MODALITIES, primary_metric=EvalMetric.BALANCED_ACCURACY
        )
        for name in (
            "descals_year_aligned",
            "canada_crops_coarse_year_aligned",
            "africa_crop_mask_year_aligned",
        )
    },
    # Pre/post-loss S2 at 64 px; pack re-split 2500 / 527 / 527 (spatially blocked, class
    # stratified; the registry split has 131 test windows).
    "forest_loss_driver_resplit": _screen_task("forest_loss_driver", _S2),
    # GeoBench-2 HLS burn scars (stand-in for rslp hls_burn_scars): 512 px scenes packed as
    # 64 px tiles (64 per scene); selected on the burn class (IoU = F1 / (2 - F1), logged as
    # iou_class_1). 8192 train tiles per epoch, per-epoch val on a fixed 4096-tile subset.
    "gb2_burn_scars_t64": _screen_task(
        "gb2-burn_scars",
        _S2,
        ft_batch_size=16,
        primary_metric=EvalMetric.CLASS_F1,
        primary_metric_class=1,
        fast_train_samples_per_epoch=8192,
        fast_val_max_samples=4096,
    ),
    "pastis_fine_grained": _screen_task(
        "pastis_fine_grained",
        [Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
        ft_batch_size=16,
        window_size=32,
        tile_samples=True,
        primary_metric=EvalMetric.MIOU,
    ),
    "worldcover_fine_grained": _screen_task(
        "worldcover_fine_grained",
        _S2,
        ft_batch_size=16,
        primary_metric=EvalMetric.MIOU,
    ),
}
for _key, _task in SCREEN_FT_TASKS.items():
    FT_EVAL_TASKS[f"{_key}_fast_ft"] = replace(
        _task, fast_pack_dir=f"{SCREEN_PACK_ROOT}/screen_{_key}"
    )

# Few-label go/no-go on the October open-set checkpoints (2026-12-06): nigeria_settlement as an
# FT task. Point labels (one labeled pixel per 16 px window, S2 time series), and clean w.r.t. the
# open-set label bank (0 windows overlapping a bank window in space and time; 55/3620 train, 16/987
# val, 4/499 test overlap in space only). Packed by build_ft_packs.py into FEWLABEL_PACK_ROOT.
FEWLABEL_PACK_ROOT = "/weka/dfive-default/favyen/fewlabel/packs"
FT_EVAL_TASKS["nigeria_settlement_ft"] = replace(
    EVAL_TASKS["nigeria_settlement"],
    eval_mode=EvalMode.FINETUNE,
    ft_batch_size=32,
    patch_size=4,
    location_query_patch_size=1,
    epochs=50,
)
FT_EVAL_TASKS["nigeria_settlement_fast_ft"] = replace(
    FT_EVAL_TASKS["nigeria_settlement_ft"],
    fast_pack_dir=f"{FEWLABEL_PACK_ROOT}/nigeria_settlement",
    num_workers=FAST_FT_NUM_WORKERS,
    ft_linear_head_fix=True,
    ft_epoch_val_score_metrics=False,
)

# Many-dataset FT evals (card t-98gx9j, 2026-12-24): m-cashew-plant (GEO-Bench, Benin cashew,
# 7 classes, single-date S2, 256 px; out of the pretraining corpus) packed by build_ft_packs.py
# --tile 64 (16 tiles per image) into MD_PACK_ROOT, for few-shot "N labeled pixels" FT
# (fast_train_label_pixels / fast_val_label_pixels). Location tokens at 1 px, as the suite.
MD_PACK_ROOT = "/weka/dfive-default/favyen/ftmodel/md_packs"
FT_EVAL_TASKS["m_cashew_plant_fast_ft"] = replace(
    FT_EVAL_TASKS["m_cashew_plant"],
    eval_mode=EvalMode.FINETUNE,
    fast_pack_dir=f"{MD_PACK_ROOT}/m_cashew_plant_t64",
    num_workers=FAST_FT_NUM_WORKERS,
    ft_batch_size=16,
    patch_size=4,
    location_query_patch_size=1,
    ft_linear_head_fix=True,
    ft_epoch_val_score_metrics=False,
)
# mapbiomas_3k_dense (registry, 48 px S2 monthly, 28 classes; held out of the wave-1 bank with the text-work card),
# packed by build_ft_packs.py --tasks mapbiomas_3k_dense_ft --name mapbiomas_3k_dense. Primary metric macro F1 as the
# registry task.
FT_EVAL_TASKS["mapbiomas_3k_dense_fast_ft"] = replace(
    FT_EVAL_TASKS["mapbiomas_3k_dense_ft"],
    fast_pack_dir=f"{MD_PACK_ROOT}/mapbiomas_3k_dense",
    num_workers=FAST_FT_NUM_WORKERS,
    ft_batch_size=16,
    patch_size=4,
    location_query_patch_size=1,
    ft_linear_head_fix=True,
    ft_epoch_val_score_metrics=False,
)

# PASTIS with every 2019 S2/S1 capture instead of the monthly layers (favyen 2026-12-02,
# Strata dense-dates FT): same windows, tiles and labels as pastis_year_aligned_ft, but
# imagery is read from Strata's packed every-capture shards (~70-146 S2 + up to 200 S1
# per window; S2 cloud/shadow pixels MISSING). Landsat is dropped (not packed). Models
# must cope with ~300 timesteps per sample; Strata draws up to k per pixel per sensor
# (strata_harness.py k_s2 / k_s1).
STRATA_DENSE_PACK_ROOT = "/weka/dfive-default/favyen/strata/eval_pack"
FT_EVAL_TASKS["pastis_year_aligned_dense_ft"] = replace(
    FT_EVAL_TASKS["pastis_year_aligned_ft"],
    input_modalities=[Modality.SENTINEL1.name, Modality.SENTINEL2_L2A.name],
    dense_pack_dir=f"{STRATA_DENSE_PACK_ROOT}/pastis_year_aligned",
)


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """Build the trainer config for an experiment."""
    MAX_DURATION = Duration.epochs(300)
    METRICS_COLLECT_INTERVAL = 10
    CANCEL_CHECK_INTERVAL = 1
    LOAD_STRATEGY = LoadStrategy.if_available
    checkpointer_config = CheckpointerConfig(work_dir=common.save_folder)
    wandb_callback = OlmoEarthWandBCallback(
        name=common.run_name,
        project=EVAL_WANDB_PROJECT,
        entity=WANDB_ENTITY,
        enabled=True,  # set to False to avoid wandb errors
        upload_dataset_distribution_pre_train=False,
        upload_modality_data_band_distribution_pre_train=False,
    )
    # Safe to collect everys tep for now
    garbage_collector_callback = GarbageCollectorCallback(gc_interval=1)
    trainer_config = (
        TrainerConfig(
            work_dir=common.save_folder,
            load_strategy=LOAD_STRATEGY,
            save_folder=common.save_folder,
            cancel_check_interval=CANCEL_CHECK_INTERVAL,
            metrics_collect_interval=METRICS_COLLECT_INTERVAL,
            max_duration=MAX_DURATION,
            checkpointer=checkpointer_config,
        )
        .with_callback("wandb", wandb_callback)
        .with_callback("gpu_memory_monitor", GPUMemoryMonitorCallback())
        .with_callback("config_saver", ConfigSaverCallback())
        .with_callback(
            "downstream_evaluator",
            DownstreamEvaluatorCallbackConfig(
                tasks=(
                    EMBED_DIAG_TASKS
                    if os.environ.get("EMBEDDING_DIAGNOSTICS_ONLY")
                    else FT_EVAL_TASKS
                    if os.environ.get("FINETUNE")
                    else EMBEDDING_EVAL_TASKS
                    if os.environ.get("EMBEDDING_EVALS")
                    else EVAL_TASKS
                ),
                eval_on_startup=True,
                cancel_after_first_eval=True,
                run_on_test=True,
            ),
        )
        .with_callback("garbage_collector", garbage_collector_callback)
        .with_callback("beaker", BeakerCallback())
    )
    return trainer_config


if __name__ == "__main__":
    module_path = os.environ.get("TRAIN_SCRIPT_PATH")
    if module_path is None:
        raise ValueError("TRAIN_SCRIPT_PATH environment variable must be set")
    user_mod = load_user_module(module_path)

    try:
        build_common_components = user_mod.build_common_components
    except AttributeError:
        from olmoearth_pretrain.internal.common import build_common_components

    # if the user module has no train module config builder, because it is an external model, we can just pass None
    # If the model is an olmoearth model, we need to build the train module config to load the checkpoint
    try:
        build_train_module_config = user_mod.build_train_module_config
    except AttributeError:
        build_train_module_config = None

    build_model_config = user_mod.build_model_config
    # Optionally reconstruct the architecture from the checkpoint's saved config.json,
    # so train-time architecture overrides don't need to be re-passed at eval time.
    if os.environ.get("LOAD_ARCH_FROM_CHECKPOINT"):
        build_model_config = build_model_config_from_checkpoint(build_model_config)
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        trainer_config_builder=build_trainer_config,
        train_module_config_builder=build_train_module_config,
    )
