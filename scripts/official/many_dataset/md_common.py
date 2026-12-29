r"""Many-dataset supervision, wave 1 (card t-98gx9j): shared builders for arms R1-R6.

Every arm is run O's recipe (``ft_efficient/rc_pixsup_openset.py``: osm_sampling SSL
data concatenated with the open-set label bank, labels decode-only, per-pixel open-set
head on the location tokens, regression head on) with the shared supervision recipe
"S2" on top:

* Data: the bank-v2 keep-lists over the same 1,448,494-sample open-set H5 (``md_k50``:
  the top-50 slugs plus the train split of every in-corpus eval source; ``md_kall``:
  every slug minus tier D and MapBiomas). Both drop source val/test, footprints touching
  val/test windows of every reported eval, the joint holdouts with the text-work card
  and a 0.5 deg block holdout (``filters/block_holdout.json`` in the TRAIN folder).
* Head: canonical class vectors with a per-dataset softmax scope
  (``softmax_scope="dataset"``), dataset-temperature loss weights (tau 0.5) over the
  keep-list's per-slug counts, loss weight 1.0 (the view weights below scale it).
* Views: the head (and the student head) run on the masked SSL view with weight
  ``masked_weight`` and on a second, UNMASKED online encoder forward with weight
  ``unmasked_weight`` from step ``unmasked_start``. SSL losses are unchanged.
* A second open-set head on the 128-d student prefix (``student_location_tokens``),
  detached from the encoder unless ``student_coupled``.
* Continuations (``init``) start from a converted ``weights.pth`` (new head params keep
  their fresh init), with a fresh optimizer and a re-warm: ``warmup`` steps to
  ``lr`` (0.3x the release peak), cosine to 0.1x of that at ``steps``.
* Trainer: arm A's (no in-loop evals), permanent checkpoints every ``save_interval``
  steps, all kept, W&B project ``2026_12_24_many_dataset``.

GEA-17 arms (``Arm.gea17``, R10): a third sub-dataset, the GEA-17 128 px bank extension
H5 (``GEA17_H5_DIR``; one labeled pixel per sample, global ids 3871-4888), restricted to
``GEA17_KEEP`` (joer's train split, one sample per dup10m group, the bank-v2 block
holdout; built by ``S/train_gea/bin/build_gea17_keep.py``), concatenated with natural
sampling. The head uses the extended label files (``GEA17_LABELS``: bank + GEA-17 classes,
one softmax-scope group per GEA-17 slug, 2967 canonical classes; O's exclusions
unchanged) and the dataset-temperature counts of K50 + the GEA-17 keep-list. The head is
fresh in every continuation (the release checkpoint has none), so growing the class
matrix needs no row copying. ``GEA17_N`` (the H5 sample count, its directory name) is
the one switch between the 2,000-sample pilot and the final H5.

``Arm.point_label_crop`` (R11): the label sub-datasets (bank + GEA-17) crop point-label
samples (exactly one labelled ``open_set`` pixel) so the pixel is inside the crop, the
crop position otherwise uniform; dense-label samples are cropped as before.

Wave 4 (R13-R16, favyen 2026-12-29), each R6 + one change; every new Arm field defaults
to the earlier arms' value, so their configs are unchanged:

* ``Arm.feature_distill`` (R13): location-token feature distillation on the unmasked
  imagery to a frozen copy of an ``INIT_WEIGHTS`` model (the release), weight
  ``feature_distill_weight`` (train module ``feature_distill_*``).
* ``Arm.head_loss_weight`` / ``softmax_scope`` / ``dataset_balance`` (R14): run O's head
  (loss weight 0.1, one canonical softmax with O's curated exclusions, every labeled
  sample equal) instead of the md head (1.0, per-dataset softmax, tau-0.5 dataset
  temperature). Applied to both heads; the 128-d student head is detached from the
  encoder, so only the 768-d head changes the backbone (O had no student head).
* ``Arm.head_projector_hidden`` (R15): a 2-layer MLP projector (768 -> H -> 768, GELU)
  on the location tokens before the 768-d head's per-pixel decode (student head as is).
* ``lineage="e"`` (R16): continue from E (``ft_eff_E_mixtgt`` step 667200; FT-best
  backbone) with E's own architecture and SSL objective: the release model with a
  4-layer AttentionPooler, plus the EMA target encoder and the decoder's aux output
  head (mixed target: frozen-projection + EMA-encoder targets, weight 1.0 each, EMA
  decay 0.999 -> 1.0 over the run), patch-grid MIM targets (no pixel targets), and one
  location query per token (no location-query budget), as E's own config.

Each arm script (``md_r*.py``) calls :func:`run` with its :class:`Arm`.
"""

import dataclasses
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "ft_efficient"))
sys.path.insert(0, str(_HERE.parent / "v1_3"))

import rc_pixsup  # noqa: E402
import rc_pixsup_openset as O  # noqa: E402
from olmo_core.optim.scheduler import CosWithWarmup  # noqa: E402
from olmo_core.train.common import Duration  # noqa: E402
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_dataloader_config as _release_build_dataloader_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_model_config as _release_build_model_config,
)
from rc_ps8 import (  # noqa: E402
    build_train_module_config as _rc_build_train_module_config,
)
from rc_ps8 import build_visualize_config  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import (  # noqa: E402
    CommonComponents,
    main,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.nn.open_set_pixel_head import (  # noqa: E402
    DEFAULT_CLASS_MAPPING,
    OpenSetPixelHeadConfig,
)
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

TRAIN_DIR = "/weka/dfive-default/agent/favyen/2026-12-24-favyen-many-dataset-ft/train"
FILTERS_DIR = "/weka/dfive-default/helios/dataset/open_set_dataset/filters"
# (keep-list .npy, per-slug training counts .json, its sha256).
KEEP_LISTS = {
    "k50": (
        f"{FILTERS_DIR}/md_k50_1448494.npy",
        f"{TRAIN_DIR}/filters/md_k50_slug_counts.json",
    ),
    "kall": (
        f"{FILTERS_DIR}/md_kall_1448494.npy",
        f"{TRAIN_DIR}/filters/md_kall_slug_counts.json",
    ),
}
# make_counts.py over the installed keep-lists (K50 354,517 samples / 55 slugs; KALL
# 1,044,206 / 238 slugs).
COUNTS_SHA256: dict[str, str | None] = {
    "k50": "aae7d45ebcaa6981cb06915c3133d49cd3cb72a91082b6a5eb07a514f3d51e7d",
    "kall": "f486185272c1b7eea115978c21520c91befecbad3706f65bbd655f2009fb1571",
}

# GEA-17 bank extension (arm R10). GEA17_N = sample count of the GEA-17 H5 (its directory
# name): 2000 = the pilot H5 (smoke only). Switch to the final H5 by setting it to the
# final count (after running S/train_gea/bin/build_gea17_keep.py on its per-sample CSV,
# which writes the keep-list and counts named below).
GEA17_N = 529795
TRAIN_GEA_DIR = (
    "/weka/dfive-default/agent/favyen/2026-12-24-favyen-many-dataset-ft/train_gea"
)
GEA17_H5_DIR = (
    "/weka/dfive-default/helios/dataset/md_gea17_128/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_1/"
    "cdl_landsat_open_set_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_"
    f"worldcereal_worldcover_wri_canopy_height_map/{GEA17_N}"
)
GEA17_KEEP = f"{TRAIN_GEA_DIR}/filters/md_gea17_train_{GEA17_N}.npy"
GEA17_COUNTS = f"{TRAIN_GEA_DIR}/filters/md_k50_gea17_{GEA17_N}_slug_counts.json"
# Per-H5 NVMe cache dir: the H5 files of every build are named sample_<idx>.h5.
GEA17_CACHE_DIR = f"{O.H5_CACHE_DIR}/md_gea17_{GEA17_N}"
# Bank class mapping + GEA-17 classes / canonical classes (S/train_gea/bin/build_labels.py),
# fixed for every GEA-17 H5 build.
GEA17_LABELS = {
    "class_mapping": (
        f"{TRAIN_GEA_DIR}/labels/class_mapping_md_gea17.json",
        "4e037fa475a1fbf939de9d7071c6c9e1f79440a9f623baebedf17aee3330334f",
    ),
    "canonical_classes": (
        f"{TRAIN_GEA_DIR}/labels/canonical_classes_md_gea17.json",
        "f346c8b69ce7836372e15bfa10d275c1b25a078fac3f09122f2cd6b39f2fd7a8",
    ),
}
GEA17_FIRST_GLOBAL_ID = 3871

INIT_DIR = "/weka/dfive-default/favyen/ftmodel/md_train_init"
# convert_legacy_checkpoint.py of the raw olmo_core checkpoints (verified to reload
# identically): gabrielt/v1_3_rc_ld1_pixtgt_pix512/step667200 (= HF v1.3 Base) and
# favyen/v1_3_large_rc_ld1_pixtgt_pix512/step667200.
INIT_WEIGHTS = {
    "release": f"{INIT_DIR}/release_v13_step667200/weights.pth",
    "large": f"{INIT_DIR}/large_v13_step667200/weights.pth",
    # favyen/ft_eff_E_mixtgt/step667200 (EMA target encoder included), same converter.
    "e": f"{INIT_DIR}/e_mixtgt_step667200/weights.pth",
}
NEW_HEAD_PREFIXES = ["open_set_head.", "open_set_student_head."]
# Large: the student grows from [128, 64] to [768, 128] (new Linear + LayerNorm and new
# distillation back-projections), so those checkpoint tensors are not loaded.
LARGE_NEW_STUDENT_PREFIXES = [
    "encoder.attention_pooler.student.",
    "location_token_distillation_head.",
]

WANDB_PROJECT = "2026_12_24_many_dataset"
RELEASE_PEAK_LR = 1e-4
BALANCE_TEMPERATURE = 0.5
STUDENT_HEAD_DIM = 128
# Large (1024 x 24): 32 per rank microbatch on H100 (as its pretraining run).
LARGE_RANK_MICROBATCH = 32
LARGE_SIZE = dict(width=1024, encoder_depth=24, num_heads=16, decoder_depth=4)
LARGE_STUDENT_DIMS = [768, 128]
# Run O's head (R14): rc_pixsup_openset.py's SUP_LOSS_WEIGHT and its head defaults.
O_HEAD = dict(
    head_loss_weight=O.SUP_LOSS_WEIGHT,
    softmax_scope="canonical",
    dataset_balance="sample",
)
# R15 projector width.
PROJECTOR_HIDDEN = 2048
# R13 feature-distillation weight. At step 0 the student equals the teacher (1 - cos is
# only the train-mode drop-path / band-dropout gap), so the weight is sized on the drift
# R6 reaches without distillation: 1 - cos(R6, release) of the 768-d location tokens on
# the bank-50 pixels is 0.40 at 25k and 0.43 at 150k (S/train_w4/bin/drift_bank50.py),
# so 10 x 0.4 = 4 is the order of the SSL loss (~5 at step 0). Details: S/train_w4/README.md.
FEATURE_DISTILL_WEIGHT = 10.0
# E (R16): mixed_target.py's settings on top of the release model.
E_POOLER_DEPTH = 4
E_EMA_TARGET_DECAY = (0.999, 1.0)
E_EMA_TARGET_LOSS_WEIGHT = 1.0
E_PEAK_LR = 1e-4


@dataclass
class Arm:
    """One wave-1 arm (see the module docstring)."""

    lineage: str  # "release" (512 location queries), "m" (M/O: 4096) or "e" (E)
    keep_list: str  # "k50" or "kall"
    steps: int
    save_interval: int
    masked_weight: float
    unmasked_weight: float
    unmasked_start: int = 0
    student_coupled: bool = False
    init: str | None = None  # key of INIT_WEIGHTS; None = from scratch
    large: bool = False
    lr: float = RELEASE_PEAK_LR
    warmup: int = 8000
    gea17: bool = False  # add the GEA-17 H5 (see the module docstring)
    point_label_crop: bool = False  # crop point-label samples around their pixel
    # Wave 4 (defaults = the md head and no distillation, as R1-R12).
    head_loss_weight: float = 1.0
    softmax_scope: str = "dataset"
    dataset_balance: str = "dataset_temperature"
    head_projector_hidden: int | None = None  # 768-d head only
    feature_distill: str | None = None  # key of INIT_WEIGHTS: the frozen teacher
    feature_distill_weight: float = FEATURE_DISTILL_WEIGHT
    extra: dict = field(default_factory=dict)


CONTINUATION = dict(
    lineage="release",
    keep_list="k50",
    steps=150_000,
    save_interval=25_000,
    masked_weight=0.0,
    unmasked_weight=1.0,
    init="release",
    lr=0.3 * RELEASE_PEAK_LR,
    warmup=2000,
)

ARMS = {
    "r1": Arm(**CONTINUATION),
    "r2": Arm(
        lineage="m",
        keep_list="k50",
        steps=667_200,
        save_interval=20_000,
        masked_weight=0.5,
        unmasked_weight=1.0,
        unmasked_start=567_000,
    ),
    "r3": Arm(**{**CONTINUATION, "init": "large", "large": True}),
    "r4": Arm(**{**CONTINUATION, "student_coupled": True}),
    "r5": Arm(**{**CONTINUATION, "keep_list": "kall"}),
    "r6": Arm(**{**CONTINUATION, "masked_weight": 1.0, "unmasked_weight": 0.0}),
    # Wave 2: R6 with 3x the head weight on the masked view.
    "r8": Arm(**{**CONTINUATION, "masked_weight": 3.0, "unmasked_weight": 0.0}),
    # Wave 2: both views (R6 masked 1.0 + R1 unmasked 1.0).
    "r9": Arm(**{**CONTINUATION, "masked_weight": 1.0, "unmasked_weight": 1.0}),
    # Wave 3: R6 + the GEA-17 bank extension (K50 U GEA-17 train, head grown to 2967).
    "r10": Arm(
        **{**CONTINUATION, "masked_weight": 1.0, "unmasked_weight": 0.0, "gea17": True}
    ),
    # Wave 3: R10 + point-label crops (the labelled pixel of point samples always in
    # the crop), so the crop effect is measured separately from the data.
    "r11": Arm(
        **{
            **CONTINUATION,
            "masked_weight": 1.0,
            "unmasked_weight": 0.0,
            "gea17": True,
            "point_label_crop": True,
        }
    ),
    # Wave 3: R6 + point-label crops, bank only (no GEA-17): the crop effect alone.
    "r12": Arm(
        **{
            **CONTINUATION,
            "masked_weight": 1.0,
            "unmasked_weight": 0.0,
            "point_label_crop": True,
        }
    ),
    # Wave 4: R6 + feature distillation to the frozen release encoder.
    "r13": Arm(
        **{
            **CONTINUATION,
            "masked_weight": 1.0,
            "unmasked_weight": 0.0,
            "feature_distill": "release",
        }
    ),
    # Wave 4: R6 with run O's head (0.1, one canonical softmax, sample balancing).
    "r14": Arm(
        **{**CONTINUATION, "masked_weight": 1.0, "unmasked_weight": 0.0, **O_HEAD}
    ),
    # Wave 4: R6 with an MLP projector before the 768-d head.
    "r15": Arm(
        **{
            **CONTINUATION,
            "masked_weight": 1.0,
            "unmasked_weight": 0.0,
            "head_projector_hidden": PROJECTOR_HIDDEN,
        }
    ),
    # Wave 4: the R6 recipe continued from E (E's architecture and mixed target).
    "r16": Arm(
        **{
            **CONTINUATION,
            "lineage": "e",
            "masked_weight": 1.0,
            "unmasked_weight": 0.0,
            "init": "e",
            "lr": 0.3 * E_PEAK_LR,
        }
    ),
}

# Imagery the encoder sees (the masked view's encoder inputs): every training modality
# except the decode-only maps and the label layers.
UNMASKED_MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]
# Unmasked-view chunking: it encodes every token (about 2x the masked view's encoder
# tokens) but has no decoder; chunk above half of O's masked-view rules.
MAX_FORWARD_UNMASKED_LOCATION_QUERIES = 64 * 1024
MAX_FORWARD_UNMASKED_SPATIAL_TOKENS = 32 * 12 * 12
# Large (R3): the spatial rules ignore timesteps, so a microbatch of 32 with few spatial
# tokens but 12 timesteps x 3 modalities ran one full Large forward and OOMed (smoke
# 01MAN42S8FJYR5VJ6DRMVDFR43). Also cap the non-missing encoder tokens per chunk
# (~0.8 MB/token of saved bf16 activations at 1024 x 24 -> ~13 GiB per chunk; 16k after the
# 24k smoke peaked at 68.7 of 79 GiB).
LARGE_MAX_FORWARD_UNMASKED_TOKENS = 16 * 1024


def _arm() -> Arm:
    name = os.environ.get("MD_ARM")
    if name is None:
        raise RuntimeError("set MD_ARM (the arm scripts do)")
    return ARMS[name]


def build_common_components(script, cmd, run_name, cluster, overrides):
    """O's common components (label layers loaded).

    The arm scripts set ``MD_ARM`` themselves, also inside the Beaker job (it re-runs
    the same script), so nothing needs propagating.
    """
    return O.build_common_components(script, cmd, run_name, cluster, overrides)


def _head_config(arm: Arm, student: bool = False) -> OpenSetPixelHeadConfig:
    config = _md_head_config(arm)
    if arm.head_loss_weight != 1.0:
        config.loss_weight = arm.head_loss_weight
    if arm.softmax_scope != "dataset" or arm.dataset_balance != "dataset_temperature":
        config.softmax_scope = arm.softmax_scope
        config.dataset_balance = arm.dataset_balance
        if arm.dataset_balance == "sample":
            # As O: no per-slug counts (balance_temperature stays at its default).
            config.dataset_counts_path = None
            config.dataset_counts_sha256 = None
    if arm.head_projector_hidden is not None and not student:
        config.projector_hidden_dim = arm.head_projector_hidden
    return config


def _md_head_config(arm: Arm) -> OpenSetPixelHeadConfig:
    counts_path = KEEP_LISTS[arm.keep_list][1]
    if arm.gea17:
        assert arm.keep_list == "k50", "GEA-17 counts are built on top of K50"
        mapping, mapping_sha = GEA17_LABELS["class_mapping"]
        canonical, canonical_sha = GEA17_LABELS["canonical_classes"]
        return OpenSetPixelHeadConfig(
            pixel_embedding_dim=O.PIXEL_EMBEDDING_DIM,
            max_pixels_per_sample=O.MAX_PIXELS_PER_SAMPLE,
            loss_weight=1.0,
            class_mapping_path=mapping,
            class_mapping_sha256=mapping_sha,
            canonical_classes_path=canonical,
            canonical_classes_sha256=canonical_sha,
            exclusions_path=O.EXCLUSIONS_PATH,
            exclusions_sha256=O.EXCLUSIONS_SHA256,
            softmax_scope="dataset",
            dataset_balance="dataset_temperature",
            balance_temperature=BALANCE_TEMPERATURE,
            dataset_counts_path=GEA17_COUNTS,
            # Written once per GEA-17 H5 build (build_gea17_keep.py refuses to
            # overwrite); pinned to the file as found when the config is built.
            dataset_counts_sha256=O._sha256(GEA17_COUNTS),
            new_class_min_global_id=GEA17_FIRST_GLOBAL_ID,
        )
    return OpenSetPixelHeadConfig(
        pixel_embedding_dim=O.PIXEL_EMBEDDING_DIM,
        max_pixels_per_sample=O.MAX_PIXELS_PER_SAMPLE,
        loss_weight=1.0,
        class_mapping_path=DEFAULT_CLASS_MAPPING,
        class_mapping_sha256=O._sha256(DEFAULT_CLASS_MAPPING),
        canonical_classes_path=O.CANONICAL_CLASSES_PATH,
        canonical_classes_sha256=O.CANONICAL_CLASSES_SHA256,
        exclusions_path=O.EXCLUSIONS_PATH,
        exclusions_sha256=O.EXCLUSIONS_SHA256,
        softmax_scope="dataset",
        dataset_balance="dataset_temperature",
        balance_temperature=BALANCE_TEMPERATURE,
        dataset_counts_path=counts_path,
        dataset_counts_sha256=COUNTS_SHA256[arm.keep_list],
    )


def _resize_large(config: LatentMIMConfig) -> LatentMIMConfig:
    """The release model at Large size (as ``rc_ld1_pixtgt_pix512_large.py``)."""
    enc, dec = config.encoder_config, config.decoder_config
    pooler = enc.attention_pooler_config
    assert pooler is not None and pooler.attn_dim == enc.embedding_size
    w = LARGE_SIZE["width"]
    config.encoder_config = dataclasses.replace(
        enc,
        embedding_size=w,
        depth=LARGE_SIZE["encoder_depth"],
        num_heads=LARGE_SIZE["num_heads"],
        attention_pooler_config=dataclasses.replace(
            pooler, pooler_dim=w, attn_dim=w, student_dims=LARGE_STUDENT_DIMS
        ),
    )
    config.decoder_config = dataclasses.replace(
        dec,
        encoder_embedding_size=w,
        decoder_embedding_size=w,
        depth=LARGE_SIZE["decoder_depth"],
        num_heads=LARGE_SIZE["num_heads"],
        pooler_dim=w,
    )
    return config


def _e_model(config: LatentMIMConfig) -> LatentMIMConfig:
    """The release model as E (``mixed_target.py``): 4-layer pooler, EMA target + aux head."""
    pooler = config.encoder_config.attention_pooler_config
    assert pooler is not None
    pooler.pooler_depth = E_POOLER_DEPTH
    config.ema_target_encoder = True
    config.decoder_config.aux_output_head = True
    return config


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Release model (M's for lineage m; Large-sized for R3) + open-set + student heads."""
    arm = _arm()
    config = _release_build_model_config(O._imagery_common(common))
    if arm.large:
        config = _resize_large(config)
    if arm.lineage == "e":
        config = _e_model(config)
    config.open_set_head_config = _head_config(arm)
    config.open_set_student_head_config = _head_config(arm, student=True)
    config.open_set_student_dim = STUDENT_HEAD_DIM
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """O's train module + the S2 view weights, init weights and the LR re-warm."""
    arm = _arm()
    imagery = O._imagery_common(common)
    config = _rc_build_train_module_config(imagery)
    config.max_forward_location_queries = rc_pixsup.MAX_FORWARD_LOCATION_QUERIES
    config.max_forward_spatial_tokens = O.MAX_FORWARD_SPATIAL_TOKENS
    config.token_exit_cfg = {m: 0 for m in imagery.training_modalities}
    config.masking_config.strategy_config["only_decode_modalities"] = O._only_decode()
    config.open_set_masked_weight = arm.masked_weight
    config.open_set_unmasked_weight = arm.unmasked_weight
    config.open_set_unmasked_start_step = arm.unmasked_start
    config.open_set_unmasked_modalities = list(UNMASKED_MODALITIES)
    config.max_forward_unmasked_location_queries = MAX_FORWARD_UNMASKED_LOCATION_QUERIES
    config.max_forward_unmasked_spatial_tokens = MAX_FORWARD_UNMASKED_SPATIAL_TOKENS
    config.open_set_student_weight = 1.0
    config.open_set_student_coupled = arm.student_coupled
    config.optim_config = dataclasses.replace(config.optim_config, lr=arm.lr)
    config.scheduler = CosWithWarmup(warmup=arm.warmup, alpha_f=0.1)
    if arm.large:
        config.rank_microbatch_size = LARGE_RANK_MICROBATCH
        config.max_forward_unmasked_tokens = LARGE_MAX_FORWARD_UNMASKED_TOKENS
    if arm.init is not None:
        config.init_weights_path = INIT_WEIGHTS[arm.init]
        allow = list(NEW_HEAD_PREFIXES)
        if arm.large:
            allow += LARGE_NEW_STUDENT_PREFIXES
            config.init_weights_ignore = list(LARGE_NEW_STUDENT_PREFIXES)
        config.init_weights_allow_missing = allow
    if arm.lineage == "e":
        # E's SSL objective: patch-grid targets (the EMA target does not support
        # pixel targets) + the EMA-encoder target on the encoder input modalities.
        config.pixel_targets = False
        config.ema_target_decay = E_EMA_TARGET_DECAY
        config.ema_target_loss_weight = E_EMA_TARGET_LOSS_WEIGHT
        config.ema_target_modalities = list(UNMASKED_MODALITIES)
    if arm.feature_distill is not None:
        config.feature_distill_checkpoint = str(
            Path(INIT_WEIGHTS[arm.feature_distill]).parent
        )
        config.feature_distill_weight = arm.feature_distill_weight
    for k, v in arm.extra.items():
        setattr(config, k, v)
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Release (512) or M (4096) location-query budget; labels decode-only."""
    arm = _arm()
    if arm.lineage == "m":
        config = rc_pixsup.build_dataloader_config(common)
    else:
        assert arm.lineage in ("release", "e")
        config = _release_build_dataloader_config(common)
        if arm.lineage == "e":
            # E: one location query per token (no budget, no drawn query size).
            config.max_location_queries = None
    config.masking_config.strategy_config["only_decode_modalities"] = O._only_decode()
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """O's osm_sampling + open-set concat, the open-set half on the arm's keep-list."""
    arm = _arm()
    config = O.build_dataset_config(common)
    open_set = config.dataset_configs[1]
    assert open_set.h5py_dir == O.OPEN_SET_H5_DIR
    open_set.filter_idx_file = KEEP_LISTS[arm.keep_list][0]
    if arm.point_label_crop:
        open_set.point_label_crop = True
    if arm.gea17:
        config.dataset_configs.append(
            dataclasses.replace(
                open_set,
                h5py_dir=GEA17_H5_DIR,
                cache_dir=GEA17_CACHE_DIR,
                filter_idx_file=GEA17_KEEP,
            )
        )
    return config


def build_trainer_config(common: CommonComponents):
    """Arm A's trainer: no in-loop evals, permanent ckpts every save_interval, all kept."""
    arm = _arm()
    trainer_config = O._m_build_trainer_config(common)
    trainer_config.max_duration = Duration.steps(arm.steps)
    trainer_config.callbacks["checkpointer"].save_interval = arm.save_interval
    trainer_config.callbacks["checkpointer"].max_checkpoints = None
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    return trainer_config


def run(arm_name: str) -> None:
    """Run (or launch) arm ``arm_name``."""
    os.environ["MD_ARM"] = arm_name
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )
