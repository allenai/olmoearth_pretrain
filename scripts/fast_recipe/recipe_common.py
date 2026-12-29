"""Shared pieces of the fast-recipe training scripts.

Goal of the fast recipes: the v1.3 eval quality in under 4 h of wall clock on one H100.
Every recipe here is the v1.3 stack (``scripts/official/v1_3/base.py``) with:

* a wall-clock budget (:mod:`olmoearth_pretrain.train.time_budget`): training stops at
  ``FR_JOB_START + FR_BUDGET_S - reserve`` and the cosine LR schedule follows elapsed
  time, so a recipe needs no step count; a watchdog thread saves and exits if the loop
  hangs across that deadline (``FR_BUDGET_WATCHDOG=0``: off). ``FR_JOB_START`` is epoch
  seconds (the job scripts' start), or ``container`` for the container's start (the
  budget then also counts the container setup before the script). The reserve, for the
  final save and the shutdown, is ``FR_RESERVE_S`` (default :data:`RESERVE_S`, 240 s;
  :func:`reserve_s`, the watchdog's timeouts scale with it, :func:`watchdog_timeouts`);
  ``FR_SKIP_STEP0_SAVE=1`` skips the checkpoint of the initial weights,
  ``FR_WANDB_BACKGROUND=1`` runs the W&B init in the background while the train module
  compiles (:func:`apply_background_wandb_init`) and ``FR_FAST_EXIT=1`` ends the process
  right after training (``internal.experiment``), skipping the interpreter's teardown;
* bad-node exits (opt-in, off by default; :func:`progress_watchdog_options`, the
  budget callback's progress watchdog, armed at the end of the first step and off once
  the loop stops, so never during start-up or the final save): ``FR_STALL_EXIT_S=<s>``
  (e.g. 900) exits with code 77 when no step starts or ends for ``s`` seconds (a hung
  node, instead of waiting for the deadline); ``FR_MIN_SPS=<steps/s>`` (e.g. 5) exits
  with code 78 when, from ``FR_MIN_SPS_AFTER_S`` (default 1800) seconds after the first
  step, the steps per second over the last ``FR_MIN_SPS_WINDOW_S`` (default 600),
  checked once a minute, fall below it (a slow node), and (``FR_MIN_SPS_UNTIL_S=<s>``)
  only until ``s`` seconds after the first step. Neither saves a checkpoint;
  the codes (``time_budget.WATCHDOG_EXIT_STALL`` / ``WATCHDOG_EXIT_SLOW``; under
  torchrun, in its failure summary) mark a job to rerun on another node. With
  ``FR_STALL_EXIT_S``, a GIL-free hard exit (faulthandler) also ends the process with
  code 1 and every thread's stack (``Timeout (h:mm:ss)!`` in the log) at
  ``FR_STALL_HARD_EXIT_S`` (default ``FR_STALL_EXIT_S`` + :data:`STALL_HARD_EXIT_MARGIN_S`;
  ``0``: off) without a step boundary, for a hang that stops the Python watchdogs too
  (it also covers the final save; see ``time_budget``);
* chained training segments (opt-in, off by default; :func:`chain_options`): one long
  run as consecutive jobs that each resume the last checkpoint, with one LR schedule
  over the whole run. ``FR_CHAIN_TOTAL_S=<s>``: the run's total training seconds
  (summed over its segments, each counted from the end of its first step, so start-ups
  and compiles are left out); ``FR_CHAIN_SEGMENT_S=<s>``: this job's share, the most
  training seconds it trains (the job then lasts about its start-up + ``s`` + the
  final save); ``FR_BUDGET_S`` stays the job's wall-clock cap from ``FR_JOB_START``
  (default with a share: the share + the reserve (:func:`reserve_s`) +
  :data:`CHAIN_STARTUP_ALLOWANCE_S`; set it to guarantee a job length, e.g. under 8 h);
  ``FR_CHAIN_RESUME=1``: a later segment, which must load the save folder's latest
  checkpoint (model, optimizer with Muon's state, step, data position, the training
  seconds done); ``FR_CHAIN_SAVE_EVERY_S=<s>``: also a safety checkpoint every ``s``
  seconds of training; ``FR_CHAIN_RUN=<name>``: the chain's checkpoint folder is
  ``<name>``'s (default: this run's), so a segment relaunched under another name (e.g.
  a requeue as ``<name>r``) resumes the same chain. Every segment saves a full
  checkpoint at its end; ``<save_folder>/chain.json`` holds the latest checkpoint's
  chain state and ``<save_folder>/chain_finished`` appears when the total is done (see
  ``olmoearth_pretrain.train.time_budget``). The data order continues where the
  previous segment stopped (the lean loader resumes at its saved epoch and batch, so
  each step reads the rows it would have in one job; the random draws inside a step,
  such as the masks, differ). Each segment logs its own W&B run of the run's name, with
  ``time_budget/chain_train_s`` to put the segments on one axis;
* in-loop evals off (the final checkpoint is evaluated by separate jobs);
* no intermediate permanent checkpoints (one final save at the deadline);
* the chunked #705 H5 set with ``read_crop_only``.

The architecture of each recipe is baked into its own module (eval jobs rebuild the
model from ``MODULE_PATH``), so each module calls :func:`set_module_evals` with its path.

Opt-in training options (all off by default; see
``/weka/dfive-default/josiah/fast_recipe/research/optim_options.md``), set by a recipe
module through the builders' arguments, or for any recipe by environment variables read
when the config is built (they override the module's choice):

* ``FR_OPTIM=muon`` (:func:`optim_config`): Muon for the attention blocks' weight
  matrices, the recipe's AdamW for the rest; ``FR_MUON_LR`` sets the Muon peak LR
  (default: the AdamW LR, Moonlight's update-RMS matching);
* ``FR_SCHEDULE=wsd`` (:func:`time_budget_scheduler`): warmup-stable-decay over the wall
  clock; ``FR_WSD_DECAY_FRACTION`` (default 0.2), ``FR_WSD_SHAPE`` (``1-sqrt`` or
  ``linear``), ``FR_WSD_ALPHA_F`` (default 0);
* ``FR_EMA`` (:func:`weight_ema_callback`): an EMA of the weights becomes the final
  checkpoint's model, the raw weights go to ``<save_folder>/raw/step<N>``; ``0.999`` is
  a per-step decay, ``600s`` a wall-clock half-life;
* ``FR_STUDENT_LR_MULT=<m>`` (:func:`optim_config`): the detached student (the pooler's
  student Linear + LayerNorm and the distillation back-projections) gets its own AdamW
  group at ``m`` x the AdamW LR, same schedule shape (``MuonAdamWConfig.student_lr_mult``;
  with the AdamW optimizer, a ``MuonAdamWConfig`` without Muon parameters);
* ``FR_STUDENT_TAIL_S=<s>`` (:func:`student_tail_s`, :func:`apply_fast_trainer`): the
  last ``s`` seconds before the deadline train only the student, at a constant LR of
  its peak (``FR_STUDENT_LR_MULT`` x the AdamW peak, default 1 x); the main schedule
  ends (reaches its final LR) at the tail's start. Logs ``time_budget/student_tail``.

Opt-in model options (all off by default; :func:`apply_model_options`, applied by
:func:`build_v13_sized_model_config`): ``FR_QK_NORM=1``, ``FR_ZERO_INIT_PROJ=1`` (or
``all``), ``FR_MLP_ACT=relu2``, ``FR_PATCH_WHITEN=1`` (or ``both``, ``target``),
``FR_PATCH_EMBED_INIT=pca[:<npz>][:k=..][:eps=..][:rest=..]``, ``FR_MIMETIC_INIT=1`` (or
``<a1>,<b1>,<a2>,<b2>``; + ``FR_MIMETIC_INIT_SCOPE``), ``FR_POOLER_CONTENT_Q=1`` (+
``FR_POOLER_CONTENT_Q_HIDDEN``, ``FR_POOLER_CONTENT_Q_DROP``),
``FR_SUP_CLASS_BALANCE=<power>``
(class-balanced CDL supervision loss, :func:`apply_sup_class_balance`), ``FR_PHENO_TARGET=1`` (+
``FR_PHENO_HIDDEN``; the head for the lean path's phenology target, ``lean_common`` reads
the rest of ``FR_PHENO_*``), ``FR_OSM_LANDUSE=1`` (+ ``FR_OSM_LANDUSE_CLASSES``,
``FR_OSM_LANDUSE_HIDDEN``; the head for the lean path's OSM land-use term,
``lean_common`` reads the rest of ``FR_OSM_LANDUSE_*``), ``FR_ENVCTX=1`` (+
``FR_ENVCTX_KOPPEN_W``, ``FR_ENVCTX_HIDDEN``; the head for the lean path's
climate-context term, ``lean_common`` reads the rest of ``FR_ENVCTX_*``),
``FR_LABELHEADS=<layer>[:<key>=<value>...][,...]`` (the legend-driven label heads of
the lean path, :func:`labelhead_configs`), ``FR_STUDENT_INPUT_DIMS`` / ``FR_LOCATION_CORE_DIMS`` /
``FR_LOCATION_CORE_DROPOUT`` / ``FR_DISTILL_TEACHER_DIMS`` (a protected location-token
core, :func:`apply_location_core`; ``lean_v13_small_p768core.py`` sets them in its
builder).
QK-norm, the activation, the content queries and the student's input width change the
model, so final-eval jobs need them too (see :func:`apply_model_options`).
"""

import dataclasses
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

# The official recipes live in scripts/official.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "official"))

from olmo_core.train.common import Duration  # noqa: E402
from v1_3 import base as v13  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.data.normalize import normalize_class_codes  # noqa: E402
from olmoearth_pretrain.data.row_weights import RARE_STATS_NAME  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.attention import MIMETIC_DEFAULTS  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import (  # noqa: E402
    MIMETIC_SCOPES,
    LatentMIMConfig,
)
from olmoearth_pretrain.nn.location_token_distillation_head import (  # noqa: E402
    LocationTokenDistillationHeadConfig,
)
from olmoearth_pretrain.nn.supervision_head import class_balance_weights  # noqa: E402
from olmoearth_pretrain.train.callbacks.wandb import (  # noqa: E402
    DeferredBeakerCallback,
    OlmoEarthWandBCallback,
)
from olmoearth_pretrain.train.muon import MuonAdamWConfig  # noqa: E402
from olmoearth_pretrain.train.time_budget import (  # noqa: E402
    TimeBudgetCallback,
    TimeBudgetCosWithWarmup,
    TimeBudgetWSD,
)
from olmoearth_pretrain.train.weight_ema import (  # noqa: E402
    WeightEMACallback,
)

logger = logging.getLogger(__name__)

H5_705 = (
    "/weka/dfive-default/helios/dataset/osm_sampling_h5_20261219/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_gse_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_"
    "worldcover_worldpop_wri_canopy_height_map/1139100"
)

# Compact 32x32-crop set (olmoearth_pretrain.data.compact_dataset): 650k rows in a seeded
# random order, so the first N rows are a uniform random subset.
COMPACT_C32 = "/weka/dfive-default/josiah/fast_recipe/datasets/fr_c32"
COMPACT_CROP_PX = 32
# Patch-whitening statistics of the lean training data (FR_PATCH_WHITEN; built by
# patch_whiten_stats.py with the v13_like_wide buckets).
PATCH_WHITEN_STATS = f"{COMPACT_C32}/stats/patch_whiten.npz"
# The same without the online encoder's band dropout (patch_whiten_stats.py
# --no-band-dropout): the inputs as the frozen target sees them, for FR_PATCH_WHITEN=target
# (FR_PATCH_WHITEN_STATS=<this>). Not the default, so earlier runs keep their targets.
PATCH_WHITEN_STATS_NODROP = f"{COMPACT_C32}/stats/patch_whiten_nodrop.npz"
# The online encoder's inputs as the final recipe trains them (FR_PATCH_EMBED_INIT=pca;
# patch_whiten_stats.py --preset v13_like_wide2 --steps 400 with the recipe's
# FR_LEAN_EXTRA_ROWS, band dropout on).
PATCH_EMBED_INIT_STATS = (
    "/weka/dfive-default/josiah/fast_short/datasets/fr_c32/stats/"
    "patch_whiten_wide2_extra.npz"
)
# Per-feature statistics of the phenology targets on the lean training data
# (FR_PHENO_TARGET; built by pheno_stats.py).
PHENO_STATS = f"{COMPACT_C32}/stats/pheno_stats.npz"

# FR_LEAN_EXTRA_ROWS names: the sets of a bare name (first: 32 px, then 64 px).
EXTRA_ROW_SETS = {
    "eucrop": (
        "/weka/dfive-default/josiah/fast_recipe/datasets/fr_ec32",
        "/weka/dfive-default/josiah/fast_recipe/datasets/fr_ec64",
    ),
}

# Total wall-clock budget measured from the job script's start (FR_JOB_START), leaving
# ~7 min of the 4 h for Beaker/gantry setup before the script starts.
DEFAULT_BUDGET_S = 4 * 3600 - 420
# Kept back at the end for the final (synchronous) checkpoint save and shutdown
# (FR_RESERVE_S overrides it; see reserve_s).
RESERVE_S = 240
# The budget watchdog (TimeBudgetCallback.watchdog_*; FR_BUDGET_WATCHDOG=0 turns it
# off): if the loop is still running WATCHDOG_GRACE_S after the deadline (a step or a
# batch read hung across it), it waits up to WATCHDOG_LOCK_TIMEOUT_S for a step
# boundary, saves the last finished step there and exits; the save may take the rest
# of the reserve, so the process ends by the budget's end (FR_JOB_START + FR_BUDGET_S).
# With a smaller reserve both shrink in proportion (watchdog_timeouts).
WATCHDOG_GRACE_S = 60.0
WATCHDOG_LOCK_TIMEOUT_S = 30.0
# The progress watchdog's defaults (TimeBudgetCallback.min_steps_per_s_*; off unless
# FR_MIN_SPS is set, see progress_watchdog_options): the slow-node check starts this
# long after the first step and measures the steps/s over this window.
MIN_SPS_AFTER_S = 1800.0
MIN_SPS_WINDOW_S = 600.0
# The hard exit's default (TimeBudgetCallback.stall_hard_exit_s, with FR_STALL_EXIT_S):
# this long past the stall exit, so the progress watchdog's exit 77 goes first whenever
# its thread can run (it polls every stall_exit_s / 10, at most 10 s).
STALL_HARD_EXIT_MARGIN_S = 120.0


# The values of a boolean environment variable (case-insensitive, stripped). An empty
# value is off, as unset is for the opt-in options.
ENV_OFF = ("", "0", "false", "off", "no", "none")
ENV_ON = ("1", "true", "on", "yes")


def env_is_off(raw: str) -> bool:
    """Whether a raw environment value is one of :data:`ENV_OFF` (case-insensitive).

    For the options that take other values when on (``FR_PATCH_WHITEN=both``, ...).
    """
    return raw.strip().lower() in ENV_OFF


def env_bool(name: str, default: bool = False) -> bool:
    """A boolean environment variable: :data:`ENV_ON` on, :data:`ENV_OFF` off.

    Unset: ``default``. Anything else raises (a typo or ``2`` must not turn an option
    on or off silently).
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in ENV_OFF:
        return False
    if value in ENV_ON:
        return True
    raise ValueError(
        f"{name} must be one of {', '.join(ENV_ON)} (on) or "
        f"{', '.join(ENV_OFF[1:])} (off; or empty), got {raw!r}"
    )


def _env_on(name: str) -> bool:
    return env_bool(name, False)


def apply_model_options(config: LatentMIMConfig) -> LatentMIMConfig:
    """The opt-in architecture / init options from the environment (all off by default).

    ``FR_QK_NORM=1``: QK-norm (LayerNorm over each head's q and k) in every attention
    block (encoder, AttentionPooler, decoder).
    ``FR_ZERO_INIT_PROJ=1``: zero-init the MLP fc2 of every block (encoder,
    AttentionPooler, decoder) and the attention output projection of the self-attention
    blocks (encoder, the pooler's self-attention), so those start as the identity; the
    cross-attentions (the pooler's read, the decoder) keep theirs, or the location
    tokens would start identical (the sub-patch offset loss divides by their variance:
    ~1e15 gradient norms) with no gradient into the encoder on the first step.
    ``FR_ZERO_INIT_PROJ=all``: those projections too (every block the identity).
    ``FR_MLP_ACT=relu2``: squared-ReLU MLPs in every block (``gelu``: the default).
    ``FR_PATCH_WHITEN=1``: PCA patch-whitening init of the online encoder's S2/S1/Landsat
    patch embeddings from ``FR_PATCH_WHITEN_STATS`` (default :data:`PATCH_WHITEN_STATS`,
    built by ``patch_whiten_stats.py``), ``FR_PATCH_WHITEN_K`` (128) directions per band
    set, ``FR_PATCH_WHITEN_EPS`` (0.1 x the mean eigenvalue); ``FR_PATCH_WHITEN=both``
    also whitens the frozen target projection (which changes the latent-MIM targets),
    ``FR_PATCH_WHITEN=target`` whitens only the target projection (whitened targets,
    the online encoder at its default init). The default statistics were built with the
    online encoder's band dropout, which the frozen target never sees: they leave the
    target's S2/Landsat spectrum far from white (effective rank ~3 of 12 at ps=1) and
    make ``FR_PATCH_WHITEN_EPS`` a no-op. For target whitening give
    ``FR_PATCH_WHITEN_STATS`` :data:`PATCH_WHITEN_STATS_NODROP` (eps then matters; 0.1
    whitens best), and check a new stats/eps pair with ``patch_whiten_spectrum.py``.
    ``FR_PATCH_WHITEN_MODE=pixel`` (with ``both`` or ``target``): the target's patch
    embeddings output the mean channel-whitened pixel of each patch instead of the
    patch-space map (``patch``, the default): a whiter channel spectrum, no spatial
    whitening; its eps is relative to the C pixel eigenvalues (use ~0.001-0.003, not
    0.1). ``FR_PATCH_WHITEN_REST`` (0.1): the scale of the default init kept on top of
    the whitening map.
    ``FR_PATCH_EMBED_INIT=pca[:<npz>][:k=<n>][:eps=<x>][:rest=<x>]``
    (:func:`patch_embed_init_options`): PCA patch-whitening init of the online
    encoder's S2/S1/Landsat patch embeddings with settings of its own
    (``LatentMIMConfig.patch_embed_init_*``), so it stacks on ``FR_PATCH_WHITEN=target``
    (whose ``FR_PATCH_WHITEN_*`` settings stay the target's): statistics ``<npz>``
    (default :data:`PATCH_EMBED_INIT_STATS`, the online encoder's inputs, band dropout
    included), ``k`` (128) patch directions per band set, ``eps`` (0.1 x the mean
    eigenvalue), ``rest`` (0.1) the scale of the default init kept on top. Refused with
    ``FR_PATCH_WHITEN=1`` or ``both`` (which whiten the online encoder already).
    ``FR_MIMETIC_INIT=1`` (or ``<alpha1>,<beta1>,<alpha2>,<beta2>``; ``1`` = the paper's
    0.7,0.7,0.4,0.4; :func:`mimetic_init_options`): mimetic attention init
    (``LatentMIMConfig.mimetic_init``, ``nn.attention.mimetic_init_attention``): per
    head ``Wq^T Wk ~ alpha1 Z + beta1 I`` and, in self-attention,
    ``Wo Wv ~ alpha2 Z - beta2 I``. ``FR_MIMETIC_INIT_SCOPE``: comma-separated
    ``encoder`` (default), ``pooler``, ``decoder``, or ``all``. Refused with
    ``FR_ZERO_INIT_PROJ`` when the scope includes the encoder or the pooler.
    ``FR_POOLER_CONTENT_Q=1``: content-conditioned AttentionPooler location queries
    (``AttentionPoolerConfig.content_query``): a zero-initialized MLP of each query
    cell's encoder-visible S2/S1/Landsat values in 12 calendar-month slots is added to
    its query; ``FR_POOLER_CONTENT_Q_HIDDEN`` (256) is the MLP's hidden width,
    ``FR_POOLER_CONTENT_Q_DROP`` (0.25) the per-sample probability, in training, of
    dropping the content term.

    QK-norm, the activation and the content queries change the model: a job that
    rebuilds it (final evals) needs the same settings. The in-job eval
    (``train_eval_job.sh``) inherits the environment; ``launch_final_evals.sh`` does
    not, so give it e.g. ``EXTRA_OVERRIDES="--model.encoder_config.qk_norm=true
    --model.decoder_config.qk_norm=true --model.encoder_config.mlp_activation=relu2
    --model.decoder_config.mlp_activation=relu2"``; for the content queries
    ``EXTRA_OVERRIDES="--model.encoder_config.attention_pooler_config.content_query=true"``
    (plus ``...attention_pooler_config.content_query_hidden=<n>`` if
    ``FR_POOLER_CONTENT_Q_HIDDEN`` was set; the dropout is training-only). The
    checkpoint load would ignore the content-query weights of a model rebuilt without
    them, so ``checkpoint_sweep_evals`` refuses that mismatch (from the step's
    ``config.json``). The init options (``FR_ZERO_INIT_PROJ``, ``FR_PATCH_WHITEN``,
    ``FR_PATCH_EMBED_INIT``, ``FR_MIMETIC_INIT``) add no parameter or buffer and need
    nothing.
    ``FR_SUP_CLASS_BALANCE=<power>`` (:func:`apply_sup_class_balance`): class-balanced
    weights in the CDL supervision head's cross-entropy. Training only (a loss
    weighting; no parameter or checkpoint key changes).
    ``FR_PHENO_TARGET=1`` (:func:`pheno_target_on`): the model gets the zero-initialized
    head on the location tokens that the lean path's phenology target trains
    (``LatentMIMConfig.pheno_head_dim``; ``FR_PHENO_HIDDEN``, default 256, its hidden
    width, 0 a linear head; built from a forked RNG). Training only, as the self-target
    head.
    ``FR_OSM_LANDUSE=1`` (:func:`osm_landuse_on`): the model gets the zero-initialized
    head on the location tokens that the lean path's OSM land-use term trains
    (``LatentMIMConfig.landuse_head_dim`` = the number of :func:`osm_landuse_classes`;
    ``FR_OSM_LANDUSE_HIDDEN``, default 0, a linear head; built from a forked RNG).
    Training only, as the phenology head: final evals rebuild the model without it and
    load the checkpoint.
    ``FR_ENVCTX=1`` (:func:`envctx_on`): the model gets the zero-initialized window-level
    head on the mean of the location tokens that the lean path's climate-context term
    trains (``LatentMIMConfig.envctx_head_dim`` = the 48 values, plus 30 Koppen logits
    when :func:`envctx_koppen_weight` > 0; ``FR_ENVCTX_HIDDEN``, default 0, a linear
    head; built from a forked RNG). Training only, as the land-use head.
    ``FR_EUCROP=1`` (:func:`eucrop_on`): the model gets the zero-initialized head on the
    location tokens that the lean path's EuroCrops crop-type term trains
    (``LatentMIMConfig.eucrop_head_dim`` = fine + coarse classes,
    ``olmoearth_pretrain.train.lean.eucrop.head_dim``; ``FR_EUCROP_HIDDEN``, default 0,
    a linear head; built from a forked RNG). Training only, as the land-use head.
    ``FR_LABELHEADS`` (:func:`labelhead_configs`): the model gets one zero-initialized
    head on the location tokens per named side layer (``LatentMIMConfig.label_heads``:
    the scored channels' classes from the layer's ``meta.json`` legend; the entry's
    ``hidden=``, default 0, a linear head; built from a forked RNG). Training only, as
    the land-use head: final evals rebuild the model without them (FR_LABELHEADS unset)
    and load the checkpoint.
    """
    encoder, decoder = config.encoder_config, config.decoder_config
    if _env_on("FR_QK_NORM"):
        encoder.qk_norm = decoder.qk_norm = True
    zero_init = os.environ.get("FR_ZERO_INIT_PROJ", "")
    # Off: the boolean off words; on: exactly 1 or all (yes/true are refused).
    if not env_is_off(zero_init):
        zero_init = zero_init.strip()
        if zero_init not in ("1", "all"):
            raise ValueError(f"FR_ZERO_INIT_PROJ must be 1 or all, got {zero_init!r}")
        mode = "all" if zero_init == "all" else "self_attn"
        encoder.zero_init_proj = decoder.zero_init_proj = mode
    activation = os.environ.get("FR_MLP_ACT")
    if activation:
        encoder.mlp_activation = decoder.mlp_activation = activation
    whiten = os.environ.get("FR_PATCH_WHITEN", "")
    # Off: the boolean off words; on: exactly 1, both or target.
    if not env_is_off(whiten):
        whiten = whiten.strip()
        if whiten not in ("1", "both", "target"):
            raise ValueError(
                f"FR_PATCH_WHITEN must be 1, both or target, got {whiten!r}"
            )
        config.patch_whiten_stats = os.environ.get(
            "FR_PATCH_WHITEN_STATS", PATCH_WHITEN_STATS
        )
        config.patch_whiten_online = whiten != "target"
        config.patch_whiten_target = whiten in ("both", "target")
        if os.environ.get("FR_PATCH_WHITEN_K"):
            config.patch_whiten_k = int(os.environ["FR_PATCH_WHITEN_K"])
        if os.environ.get("FR_PATCH_WHITEN_EPS"):
            config.patch_whiten_eps = float(os.environ["FR_PATCH_WHITEN_EPS"])
        if os.environ.get("FR_PATCH_WHITEN_REST"):
            config.patch_whiten_rest_scale = float(os.environ["FR_PATCH_WHITEN_REST"])
    mode = os.environ.get("FR_PATCH_WHITEN_MODE", "")
    if mode not in ("", "patch"):
        if mode != "pixel":
            raise ValueError(
                f"FR_PATCH_WHITEN_MODE must be patch or pixel, got {mode!r}"
            )
        if not config.patch_whiten_target:
            raise ValueError(
                "FR_PATCH_WHITEN_MODE=pixel whitens the target: set FR_PATCH_WHITEN to "
                "target or both"
            )
        config.patch_whiten_target_mode = mode
    embed_init = patch_embed_init_options()
    if embed_init is not None:
        # LatentMIMConfig.validate refuses it with FR_PATCH_WHITEN=1 or both.
        config.patch_embed_init_stats = embed_init["stats"]
        config.patch_embed_init_k = embed_init["k"]
        config.patch_embed_init_eps = embed_init["eps"]
        config.patch_embed_init_rest_scale = embed_init["rest"]
    mimetic = mimetic_init_options()
    if mimetic is not None:
        config.mimetic_init, config.mimetic_init_scope = mimetic
    warn_removed_options()
    if pheno_target_on():
        from olmoearth_pretrain.train.lean.phenology import PHENO_DIM

        config.pheno_head_dim = PHENO_DIM
        hidden = os.environ.get("FR_PHENO_HIDDEN", "").strip()
        if hidden:
            config.pheno_head_hidden = int(hidden)
    if osm_landuse_on():
        config.landuse_head_dim = len(osm_landuse_classes())
        hidden = os.environ.get("FR_OSM_LANDUSE_HIDDEN", "").strip()
        if hidden:
            config.landuse_head_hidden = int(hidden)
    if envctx_on():
        from olmoearth_pretrain.train.lean.envctx import head_dim

        config.envctx_head_dim = head_dim(envctx_koppen_weight() > 0)
        hidden = os.environ.get("FR_ENVCTX_HIDDEN", "").strip()
        if hidden:
            config.envctx_head_hidden = int(hidden)
    if eucrop_on():
        from olmoearth_pretrain.train.lean.eucrop import head_dim as eucrop_head_dim

        config.eucrop_head_dim = eucrop_head_dim()
        hidden = os.environ.get("FR_EUCROP_HIDDEN", "").strip()
        if hidden:
            config.eucrop_head_hidden = int(hidden)
    options = labelhead_options()
    if options:
        from olmoearth_pretrain.train.lean.labelhead import LabelHead, head_dims

        heads = [LabelHead.from_config(c) for c in labelhead_configs(options)]
        config.label_heads = head_dims(heads, {o.layer: o.hidden for o in options})
    if _env_on("FR_POOLER_CONTENT_Q"):
        pooler = encoder.attention_pooler_config
        if pooler is None:
            raise ValueError(
                "FR_POOLER_CONTENT_Q needs a model with an AttentionPooler"
            )
        pooler.content_query = True
        if os.environ.get("FR_POOLER_CONTENT_Q_HIDDEN"):
            pooler.content_query_hidden = int(os.environ["FR_POOLER_CONTENT_Q_HIDDEN"])
        if os.environ.get("FR_POOLER_CONTENT_Q_DROP"):
            pooler.content_query_dropout = float(os.environ["FR_POOLER_CONTENT_Q_DROP"])
    apply_sup_class_balance(config)
    apply_location_core(config)
    for path, value in _model_set_overrides():
        _set_dotted(config, path, value)
    return config


def patch_embed_init_options() -> dict[str, Any] | None:
    """``FR_PATCH_EMBED_INIT=pca[:<npz>][:k=<n>][:eps=<x>][:rest=<x>]`` (off: None).

    ``{"stats", "k", "eps", "rest"}`` for ``LatentMIMConfig.patch_embed_init_*``; the
    statistics default to :data:`PATCH_EMBED_INIT_STATS`.
    """
    raw = os.environ.get("FR_PATCH_EMBED_INIT", "")
    if env_is_off(raw):
        return None
    method, *items = raw.strip().split(":")
    if method != "pca":
        raise ValueError(f"FR_PATCH_EMBED_INIT must start with pca, got {raw!r}")
    out: dict[str, Any] = {
        "stats": PATCH_EMBED_INIT_STATS,
        "k": 128,
        "eps": 0.1,
        "rest": 0.1,
    }
    if items and "=" not in items[0]:
        out["stats"] = items.pop(0)
    for item in items:
        key, sep, value = item.partition("=")
        try:
            if not sep or key not in ("k", "eps", "rest"):
                raise ValueError
            out[key] = int(value) if key == "k" else float(value)
        except ValueError:
            raise ValueError(
                f"FR_PATCH_EMBED_INIT item {item!r}: expected k=<int>, eps=<float> or "
                "rest=<float>"
            ) from None
    if not os.path.isfile(out["stats"]):
        raise ValueError(f"FR_PATCH_EMBED_INIT: no statistics file {out['stats']!r}")
    return out


def mimetic_init_options() -> tuple[list[float], list[str]] | None:
    """``FR_MIMETIC_INIT`` and ``FR_MIMETIC_INIT_SCOPE``: ``(params, scope)`` (off: None).

    ``FR_MIMETIC_INIT=1``: the paper's (alpha1, beta1, alpha2, beta2)
    (``nn.attention.MIMETIC_DEFAULTS``), or four comma-separated values.
    ``FR_MIMETIC_INIT_SCOPE``: comma-separated ``encoder`` (default), ``pooler``,
    ``decoder`` (``nn.latent_mim.MIMETIC_SCOPES``), or ``all``.
    """
    raw = os.environ.get("FR_MIMETIC_INIT", "")
    scope_raw = os.environ.get("FR_MIMETIC_INIT_SCOPE", "").strip()
    if env_is_off(raw):
        if scope_raw:
            raise ValueError("FR_MIMETIC_INIT_SCOPE is set without FR_MIMETIC_INIT")
        return None
    raw = raw.strip()
    try:
        params = (
            list(MIMETIC_DEFAULTS) if raw == "1" else [float(v) for v in raw.split(",")]
        )
    except ValueError:
        params = []
    if len(params) != 4:
        raise ValueError(
            f"FR_MIMETIC_INIT must be 1 or <alpha1>,<beta1>,<alpha2>,<beta2>, got {raw!r}"
        )
    if scope_raw == "all":
        return params, list(MIMETIC_SCOPES)
    # LatentMIMConfig.validate refuses unknown scopes.
    return params, [v.strip() for v in (scope_raw or "encoder").split(",")]


def _env_dims(name: str) -> tuple[bool, int | None]:
    """``(set, value)`` of a width variable: an int, or 0 / none / off for None."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return False, None
    if env_is_off(raw):
        return True, None
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be a positive int or 0/none/off, got {raw!r}")
    return True, value


def set_location_core(
    config: LatentMIMConfig,
    core_dims: int | None,
    core_dropout: float = 0.5,
    distill_teacher_dims: int | None = None,
) -> LatentMIMConfig:
    """A protected ``core_dims``-wide core of the location tokens (a recipe's choice).

    The detached student reads only the core
    (``AttentionPoolerConfig.student_input_dims``), and per sample with probability
    ``core_dropout`` the decoder sees only the core (``LatentMIMConfig.
    location_core_dims`` / ``location_core_dropout``: the other dims multiplied by 0).
    The supervision heads read every dim. ``distill_teacher_dims``: the student's
    distillation target (``LocationTokenDistillationHeadConfig.teacher_dims``; None:
    the full teacher, as without a core). ``core_dims=None``: all off.
    """
    pooler = config.encoder_config.attention_pooler_config
    assert pooler is not None, "a location-token core needs an AttentionPooler"
    pooler.student_input_dims = core_dims
    config.location_core_dims = core_dims
    config.location_core_dropout = core_dropout
    if config.location_token_distillation_head_config is not None:
        config.location_token_distillation_head_config.teacher_dims = (
            distill_teacher_dims
        )
    return config


def apply_location_core(config: LatentMIMConfig) -> LatentMIMConfig:
    """The location-token core options from the environment (override the module's).

    ``FR_STUDENT_INPUT_DIMS=<n>``: the detached student reads the first ``n`` dims of
    the location tokens (``AttentionPoolerConfig.student_input_dims``; changes the
    student's Linear, so final evals need it too).
    ``FR_LOCATION_CORE_DIMS=<n>``: the decoder's nested dropout keeps the first ``n``
    dims (``LatentMIMConfig.location_core_dims``); ``FR_LOCATION_CORE_DROPOUT=<p>``: its
    per-sample probability (``location_core_dropout``, default 0.5). Training only (no
    parameters).
    ``FR_DISTILL_TEACHER_DIMS=<n>``: distil the student onto the teacher's first ``n``
    dims (``LocationTokenDistillationHeadConfig.teacher_dims``; the back-projections
    map to ``n``).
    Each width also takes 0 / none / off (None: all dims, i.e. that part off). Unset:
    the module's choice.

    The student's input width and the distillation target width change parameter
    shapes (the eval jobs load the whole model, heads included, and the checkpoint load
    fails on a size mismatch). The in-job eval inherits the environment, but
    ``launch_final_evals.sh`` rebuilds from the module alone, so a run that changed them
    by environment needs ``EXTRA_OVERRIDES="--model.encoder_config.
    attention_pooler_config.student_input_dims=<n>
    --model.location_token_distillation_head_config.teacher_dims=<n>"`` (``null`` for
    none) there. The core dropout has no parameters.
    """
    pooler = config.encoder_config.attention_pooler_config
    given, dims = _env_dims("FR_STUDENT_INPUT_DIMS")
    if given:
        if pooler is None:
            raise ValueError(
                "FR_STUDENT_INPUT_DIMS needs a model with an AttentionPooler"
            )
        pooler.student_input_dims = dims
    given, dims = _env_dims("FR_LOCATION_CORE_DIMS")
    if given:
        config.location_core_dims = dims
    dropout = os.environ.get("FR_LOCATION_CORE_DROPOUT", "").strip()
    if dropout:
        config.location_core_dropout = float(dropout)
        if config.location_core_dims is None and config.location_core_dropout > 0:
            raise ValueError(
                "FR_LOCATION_CORE_DROPOUT needs a core: FR_LOCATION_CORE_DIMS or a "
                "module that sets one"
            )
    given, dims = _env_dims("FR_DISTILL_TEACHER_DIMS")
    if given:
        head = config.location_token_distillation_head_config
        if head is None:
            raise ValueError("FR_DISTILL_TEACHER_DIMS needs the distillation head")
        head.teacher_dims = dims
    return config


# The supervised CDL head the class balance applies to.
SUP_CLASS_BALANCE_MODALITY = Modality.CDL.name
DEFAULT_SUP_CLASS_BALANCE_CAP = 10.0


def sup_class_counts(class_values: list[float], code_px: np.ndarray) -> np.ndarray:
    """Training pixels per head class from per-code pixel counts (``[256]``, raw CDL).

    Each raw code goes to the class the loss assigns it: the nearest normalized class
    value (the first on a tie), as ``supervision_head._classification_loss`` does.
    """
    codes = np.arange(len(code_px))
    normalized = np.asarray(
        normalize_class_codes(Modality.CDL, codes.tolist()), dtype=np.float32
    )
    values = np.asarray(class_values, dtype=np.float32)
    nearest = np.abs(normalized[:, None] - values[None, :]).argmin(axis=1)
    return np.bincount(
        nearest, weights=np.asarray(code_px, dtype=np.float64), minlength=len(values)
    )


def apply_sup_class_balance(config: LatentMIMConfig) -> LatentMIMConfig:
    """``FR_SUP_CLASS_BALANCE=<power>``: class-balanced CDL supervision loss (default off).

    Each valid pixel of the CDL head's cross-entropy is weighted by its class's inverse
    training-pixel frequency to ``power`` (e.g. 0.5: inverse square root; 1: fully
    balanced), with mean weight 1 over the training pixels, capped at
    ``FR_SUP_CLASS_BALANCE_CAP`` (default 10) times that mean
    (``supervision_head.class_balance_weights``). The frequencies are the per-code pixel
    counts ``cdl_code_px`` of the training set, ``FR_SUP_CLASS_COUNTS`` (default
    ``<FR_LEAN_COMPACT_DIR or fr_c32>/stats/rarecrop_stats.npz``, from
    ``compact_rarecrop_stats.py``). The step then logs ``supervision/cdl`` (weighted)
    and ``supervision/cdl_unweighted``. Unset, empty or 0: unchanged.
    """
    value = os.environ.get("FR_SUP_CLASS_BALANCE", "").strip()
    if env_is_off(value):
        return config
    power = float(value)
    if power <= 0:
        raise ValueError(f"FR_SUP_CLASS_BALANCE must be > 0, got {value!r}")
    sup = config.supervision_head_config
    if sup is None or SUP_CLASS_BALANCE_MODALITY not in sup.modality_configs:
        raise ValueError("FR_SUP_CLASS_BALANCE needs the CDL supervision head")
    head = sup.modality_configs[SUP_CLASS_BALANCE_MODALITY]
    assert head.class_values is not None
    path = os.environ.get("FR_SUP_CLASS_COUNTS") or os.path.join(
        os.environ.get("FR_LEAN_COMPACT_DIR", COMPACT_C32), "stats", RARE_STATS_NAME
    )
    with np.load(path) as stats:
        code_px = np.asarray(stats["cdl_code_px"])
    cap = float(
        os.environ.get("FR_SUP_CLASS_BALANCE_CAP") or DEFAULT_SUP_CLASS_BALANCE_CAP
    )
    counts = sup_class_counts(head.class_values, code_px)
    head.class_weights = class_balance_weights(counts, power, cap)
    weights = np.asarray(head.class_weights)
    logger.info(
        f"FR_SUP_CLASS_BALANCE={power:g} (cap {cap:g}, counts {path}): CDL class "
        f"weights {weights.min():.2f}..{weights.max():.2f}, "
        f"{int((weights >= cap * (1 - 1e-9)).sum())} of {len(weights)} classes capped"
    )
    return config


# Options of features removed in the code-review cleanup (recorded as no gain; git tag
# fr-pre-cleanup has their code): setting one only logs a warning, so that evals of old
# runs, whose environment may still name them, rebuild the same model (each was
# training-only: the old checkpoints load without it).
REMOVED_OPTIONS = {"FR_SELF_TARGET_AT": "the self-snapshot deep target"}


def warn_removed_options() -> None:
    """Log a warning for each :data:`REMOVED_OPTIONS` variable set (to anything on)."""
    for name, what in REMOVED_OPTIONS.items():
        raw = os.environ.get(name)
        if raw is not None and not env_is_off(raw):
            logger.warning(
                f"{name}={raw!r} is ignored: {what} was removed (code review S3; git "
                "tag fr-pre-cleanup has it)"
            )


def pheno_target_on() -> bool:
    """``FR_PHENO_TARGET``: the lean path's nonlinear-phenology target (unset/0: off)."""
    return _env_on("FR_PHENO_TARGET")


def osm_landuse_on() -> bool:
    """``FR_OSM_LANDUSE``: the lean path's OSM land-use term (unset/0: off)."""
    return _env_on("FR_OSM_LANDUSE")


def eucrop_on() -> bool:
    """``FR_EUCROP``: the lean path's EuroCrops crop-type term (unset/0: off)."""
    return _env_on("FR_EUCROP")


def extra_rows_spec() -> list[tuple[str, list[str], float]]:
    """``FR_LEAN_EXTRA_ROWS``: ``[(name, [dir, ...], share)]`` (unset: empty)."""
    raw = os.environ.get("FR_LEAN_EXTRA_ROWS", "").strip()
    out = []
    for item in filter(None, (x.strip() for x in raw.split(","))):
        head, sep, share = item.rpartition(":")
        if not sep:
            raise ValueError(f"FR_LEAN_EXTRA_ROWS item {item!r}: no ':<share>'")
        name, eq, dirs = head.partition("=")
        name = name.strip()
        if eq:
            paths = [d.strip() for d in dirs.split("+") if d.strip()]
        elif name in EXTRA_ROW_SETS:
            paths = list(EXTRA_ROW_SETS[name])
        else:
            raise ValueError(
                f"FR_LEAN_EXTRA_ROWS: {name!r} has no directories and is not one of "
                f"{sorted(EXTRA_ROW_SETS)}"
            )
        if not name or not paths or len(paths) > 2:
            raise ValueError(f"FR_LEAN_EXTRA_ROWS item {item!r}: one or two dirs")
        out.append((name, paths, float(share)))
    return out


def labelhead_options() -> list[Any]:
    """``FR_LABELHEADS`` entries (``labelhead.HeadOptions``; unset/off: empty)."""
    raw = os.environ.get("FR_LABELHEADS", "")
    if env_is_off(raw):
        return []
    from olmoearth_pretrain.train.lean.labelhead import parse_spec

    return parse_spec(raw)


def labelhead_extra_dir(compact_dir: str, layer: str) -> str | None:
    """An extra-rows set's side directory of a label-head layer, if built.

    ``<compact_dir>_<layer>`` when it has a ``meta.json``, else None (the set's rows
    are invalid for that head).
    """
    side_dir = os.path.normpath(compact_dir) + f"_{layer}"
    return side_dir if os.path.exists(os.path.join(side_dir, "meta.json")) else None


def labelhead_side_dirs(options: Any) -> list[str]:
    """Every side directory of a label-head layer: main, wide, then extra-rows sets'."""
    dirs = [d for d in (options.main_dir, options.wide_dir) if d]
    for _, paths, _ in extra_rows_spec():
        for path in paths:
            side_dir = labelhead_extra_dir(path, options.layer)
            if side_dir is not None:
                dirs.append(side_dir)
    return dirs


def labelhead_configs(options: list[Any] | None = None) -> list[dict[str, Any]]:
    """The train module's ``label_heads`` from ``FR_LABELHEADS`` (empty: off).

    Each layer's legend comes from its first side directory (:func:`labelhead_side_dirs`;
    the train module checks every other against it); the class counts for class balance
    from ``stats=``, default ``<that directory>/stats/<layer>_px.npz``.
    """
    from olmoearth_pretrain.train.lean.labelhead import head_config

    out = []
    for opt in labelhead_options() if options is None else options:
        dirs = labelhead_side_dirs(opt)
        if not dirs:
            raise ValueError(
                f"FR_LABELHEADS {opt.layer!r}: no side layer (give dir= / dirwide=, "
                f"or an FR_LEAN_EXTRA_ROWS set <set> with <set>_{opt.layer}/meta.json)"
            )
        with open(os.path.join(dirs[0], "meta.json")) as f:
            meta = json.load(f)
        stats = opt.stats
        if stats is None and opt.class_balance > 0:
            stats = os.path.join(dirs[0], "stats", f"{opt.layer}_px.npz")
        out.append(head_config(opt, meta, stats))
    return out


def osm_landuse_classes() -> list[str]:
    """``FR_OSM_LANDUSE_CLASSES`` (comma-separated; unset: the default classes)."""
    from olmoearth_pretrain.train.lean.osm_landuse import parse_classes

    raw = os.environ.get("FR_OSM_LANDUSE_CLASSES", "").strip()
    names = [c.strip() for c in raw.split(",") if c.strip()] if raw else None
    return list(parse_classes(names))


def envctx_on() -> bool:
    """``FR_ENVCTX``: the lean path's climate-context term (unset/0: off)."""
    return _env_on("FR_ENVCTX")


# FR_ENVCTX_KOPPEN_W's default when the main set's envctx directory has the Koppen layer.
ENVCTX_KOPPEN_WEIGHT = 0.02


def envctx_dir(compact_dir: str, env: str) -> str | None:
    """A set's climate-context row-layer directory (``FR_ENVCTX_DIR`` / ``_DIR_WIDE``).

    ``env`` unset: ``<compact_dir>_envctx``; ``none``: no row layer for this set.
    """
    value = os.environ.get(env, "").strip()
    if value.lower() == "none":
        return None
    return value or os.path.normpath(compact_dir) + "_envctx"


def envctx_koppen_weight() -> float:
    """``FR_ENVCTX_KOPPEN_W``: the Koppen-Geiger term's weight (0: no Koppen term).

    Unset: :data:`ENVCTX_KOPPEN_WEIGHT` if the main set's envctx directory
    (``FR_ENVCTX_DIR``, default ``<FR_LEAN_COMPACT_DIR or fr_c32>_envctx``) has
    ``koppen.npy``, else 0.
    """
    raw = os.environ.get("FR_ENVCTX_KOPPEN_W", "").strip()
    if raw:
        weight = float(raw)
        if weight < 0:
            raise ValueError(f"FR_ENVCTX_KOPPEN_W must be >= 0, got {weight}")
        return weight
    main = envctx_dir(
        os.environ.get("FR_LEAN_COMPACT_DIR", COMPACT_C32), "FR_ENVCTX_DIR"
    )
    if main is not None and os.path.exists(os.path.join(main, "koppen.npy")):
        return ENVCTX_KOPPEN_WEIGHT
    return 0.0


def _model_set_overrides() -> list[tuple[str, object]]:
    """``FR_MODEL_SET="encoder_config.depth=16;encoder_config.rope_mixed_base=10"``.

    Generic model-config overrides from the environment, applied after the other
    options. Unlike training CLI overrides (``FR_ARGS``), the in-job eval inherits the
    environment, so an architecture change made this way rebuilds the same model there.
    Values are parsed as int, float, true/false, or kept as strings.
    """
    spec = os.environ.get("FR_MODEL_SET", "").strip()
    out: list[tuple[str, object]] = []
    for item in filter(None, (x.strip() for x in spec.split(";"))):
        path, _, raw = item.partition("=")
        if not raw:
            raise ValueError(f"FR_MODEL_SET item needs path=value, got {item!r}")
        value: object
        if raw.lower() in ("true", "false"):
            value = raw.lower() == "true"
        else:
            try:
                value = int(raw)
            except ValueError:
                try:
                    value = float(raw)
                except ValueError:
                    value = raw
        out.append((path.strip(), value))
    return out


def _set_dotted(obj: object, path: str, value: object) -> None:
    """Set ``obj.a.b.c = value`` for ``path="a.b.c"``; every attribute must exist."""
    *parents, leaf = path.split(".")
    for name in parents:
        obj = getattr(obj, name)
    if not hasattr(obj, leaf):
        raise AttributeError(
            f"FR_MODEL_SET: {type(obj).__name__} has no field {leaf!r}"
        )
    setattr(obj, leaf, value)


def build_v13_sized_model_config(
    common: CommonComponents,
    size_name: str,
    pooler_dim: int,
    location_core_dims: int | None = None,
    location_core_dropout: float = 0.5,
    distill_teacher_dims: int | None = None,
) -> LatentMIMConfig:
    """The v1.3 model (pooler + supervision heads + [128, 64] student) at another size.

    ``location_core_dims`` (+ ``location_core_dropout``, ``distill_teacher_dims``): a
    protected location-token core (:func:`set_location_core`; None: off). With the
    environment's opt-in model options (:func:`apply_model_options`), which may override
    those.
    """
    config = v13.build_attention_pooler_model_config(
        common, pooler_dim=pooler_dim, size_name=size_name
    )
    config.supervision_head_config = v13.build_supervision_head_config()
    pooler_config = config.encoder_config.attention_pooler_config
    assert pooler_config is not None
    pooler_config.student_dims = list(v13.PROJECTION_DIMS)
    pooler_config.student_output_norm = True
    config.location_token_distillation_head_config = (
        LocationTokenDistillationHeadConfig(
            back_projection_hidden=v13.BACK_PROJECTION_HIDDEN
        )
    )
    if location_core_dims is not None:
        set_location_core(
            config, location_core_dims, location_core_dropout, distill_teacher_dims
        )
    return apply_model_options(config)


def time_budget_scheduler(
    warmup: int,
    alpha_f: float = 0.1,
    schedule: str = "cos",
    wsd_decay_fraction: float = 0.2,
    wsd_shape: str = "1-sqrt",
) -> TimeBudgetCosWithWarmup | TimeBudgetWSD:
    """Wall-clock LR schedule after ``warmup`` steps of linear warmup.

    ``schedule="cos"`` (default): cosine to ``alpha_f * lr`` over the budget.
    ``schedule="wsd"``: constant, then a ``wsd_shape`` decay to ``FR_WSD_ALPHA_F * lr``
    (default 0) over the last ``wsd_decay_fraction`` of the budget. The environment
    variables FR_SCHEDULE, FR_WSD_DECAY_FRACTION and FR_WSD_SHAPE override the arguments.
    """
    schedule = os.environ.get("FR_SCHEDULE", schedule)
    if schedule == "cos":
        return TimeBudgetCosWithWarmup(warmup=warmup, alpha_f=alpha_f)
    if schedule == "wsd":
        return TimeBudgetWSD(
            warmup=warmup,
            decay_fraction=float(
                os.environ.get("FR_WSD_DECAY_FRACTION", wsd_decay_fraction)
            ),
            decay_shape=os.environ.get("FR_WSD_SHAPE", wsd_shape),
            alpha_f=float(os.environ.get("FR_WSD_ALPHA_F", 0.0)),
        )
    raise ValueError(f"unknown schedule {schedule!r} (cos or wsd)")


def student_tail_s() -> float:
    """``FR_STUDENT_TAIL_S``: seconds at the end of the budget that train only the student."""
    value = float(os.environ.get("FR_STUDENT_TAIL_S") or 0.0)
    if value < 0:
        raise ValueError(f"FR_STUDENT_TAIL_S must be >= 0, got {value}")
    return value


def _env_float(name: str, default: float, minimum: float, strict: bool) -> float:
    """``name`` as a float (unset or empty: ``default``), above (or at) ``minimum``."""
    raw = os.environ.get(name, "").strip()
    value = float(raw) if raw else default
    if not (value > minimum if strict else value >= minimum):
        raise ValueError(
            f"{name} must be {'>' if strict else '>='} {minimum:g}, got {raw!r}"
        )
    return value


def reserve_s() -> float:
    """The seconds kept back before the budget's end: ``FR_RESERVE_S``, else RESERVE_S.

    Training stops this long before ``FR_JOB_START + FR_BUDGET_S``; the final checkpoint
    save and the shutdown (W&B finish, process exit) must fit in it. For a ViT-S run
    they take ~30 s (``research/startup.md`` of fast_short), so short budgets can set less
    than the default 240.
    """
    return _env_float("FR_RESERVE_S", float(RESERVE_S), 0.0, strict=True)


def watchdog_timeouts(reserve: float) -> dict[str, float]:
    """The budget watchdog's grace, lock and save timeouts for a reserve of ``reserve`` s.

    :data:`WATCHDOG_GRACE_S` and :data:`WATCHDOG_LOCK_TIMEOUT_S` at the default reserve
    (scaled down in proportion below it: 1/4 and 1/8 of the reserve), and the save gets
    the rest, so the three add up to the reserve.
    """
    grace = min(WATCHDOG_GRACE_S, reserve / 4)
    lock = min(WATCHDOG_LOCK_TIMEOUT_S, reserve / 8)
    return {
        "watchdog_grace_s": grace,
        "watchdog_lock_timeout_s": lock,
        "watchdog_save_timeout_s": reserve - grace - lock,
    }


def progress_watchdog_options() -> dict[str, float | None]:
    """The progress watchdog's ``TimeBudgetCallback`` fields from the environment.

    Off by default (``stall_exit_s`` and ``min_steps_per_s`` None; unset, empty or an
    :data:`ENV_OFF` value such as ``0``: off).
    ``FR_STALL_EXIT_S=<s>``: exit with code 77 (``WATCHDOG_EXIT_STALL``) after ``s``
    seconds without a step boundary, from the end of the first step; and the GIL-free
    hard exit (``stall_hard_exit_s``: code 1, every thread's stack) after
    ``FR_STALL_HARD_EXIT_S`` (unset or empty: ``s`` + :data:`STALL_HARD_EXIT_MARGIN_S`;
    another :data:`ENV_OFF` value such as ``0``: off) without one, or after the loop's
    stop.
    ``FR_MIN_SPS=<steps/s>``: exit with code 78 (``WATCHDOG_EXIT_SLOW``) when the steps
    per second over the last ``FR_MIN_SPS_WINDOW_S`` (default 600) fall below it,
    checked once a minute from ``FR_MIN_SPS_AFTER_S`` (default 1800) seconds after the
    first step, and (``FR_MIN_SPS_UNTIL_S``, default off) only until that many seconds
    after the first step.
    """
    options: dict[str, float | None] = {}
    for name, field in (
        ("FR_STALL_EXIT_S", "stall_exit_s"),
        ("FR_MIN_SPS", "min_steps_per_s"),
    ):
        raw = os.environ.get(name, "")
        options[field] = (
            None if env_is_off(raw) else _env_float(name, 0.0, 0.0, strict=True)
        )
    stall_s = options["stall_exit_s"]
    if stall_s is not None:
        # A hang that also stops the progress watchdog's thread (the GIL held in a C call).
        raw_hard = os.environ.get("FR_STALL_HARD_EXIT_S", "").strip()
        if not raw_hard:  # unset or empty: the default
            options["stall_hard_exit_s"] = stall_s + STALL_HARD_EXIT_MARGIN_S
        elif not env_is_off(raw_hard):
            options["stall_hard_exit_s"] = _env_float(
                "FR_STALL_HARD_EXIT_S", 0.0, 0.0, strict=True
            )
    if options["min_steps_per_s"] is not None:
        options["min_steps_per_s_after_s"] = _env_float(
            "FR_MIN_SPS_AFTER_S", MIN_SPS_AFTER_S, 0.0, strict=False
        )
        options["min_steps_per_s_window_s"] = _env_float(
            "FR_MIN_SPS_WINDOW_S", MIN_SPS_WINDOW_S, 0.0, strict=True
        )
        # FR_MIN_SPS_UNTIL_S: stop the slow-node check this long after the first step, so a
        # slow window late in a run (no checkpoint yet) does not throw the run away.
        raw_until = os.environ.get("FR_MIN_SPS_UNTIL_S", "")
        if not env_is_off(raw_until):
            options["min_steps_per_s_until_s"] = _env_float(
                "FR_MIN_SPS_UNTIL_S", 0.0, 0.0, strict=True
            )
    return options


# The chained-segment variables that only mean something with FR_CHAIN_TOTAL_S.
CHAIN_ENV = (
    "FR_CHAIN_SEGMENT_S",
    "FR_CHAIN_RESUME",
    "FR_CHAIN_SAVE_EVERY_S",
    "FR_CHAIN_RUN",
)


# A chained segment's wall-clock budget without FR_BUDGET_S: its training share, the
# reserve, and this much for the start-up (a slower start-up only shortens its training).
CHAIN_STARTUP_ALLOWANCE_S = 1800


def chain_options() -> dict[str, Any]:
    """The chained-segment settings from the environment (empty: off, the default).

    ``FR_CHAIN_TOTAL_S`` unset, empty or an :data:`ENV_OFF` value: off (setting one of
    :data:`CHAIN_ENV` to anything on then raises). On: ``total_s`` (the run's training
    seconds); ``segment_s`` (``FR_CHAIN_SEGMENT_S``: this job's training seconds at
    most, None: no share, until the wall-clock budget); ``budget_s`` (the job's
    wall-clock budget from ``FR_JOB_START``: ``FR_BUDGET_S``, else ``segment_s`` +
    the reserve (:func:`reserve_s`) + :data:`CHAIN_STARTUP_ALLOWANCE_S`, else
    :data:`DEFAULT_BUDGET_S`); ``resume`` (``FR_CHAIN_RESUME``), ``save_every_s``
    (``FR_CHAIN_SAVE_EVERY_S``, None: off) and ``run`` (``FR_CHAIN_RUN``, None: this
    run's checkpoint folder).
    """
    raw = os.environ.get("FR_CHAIN_TOTAL_S", "")
    if env_is_off(raw):
        stray = [n for n in CHAIN_ENV if not env_is_off(os.environ.get(n, ""))]
        if stray:
            raise ValueError(f"{', '.join(stray)} need FR_CHAIN_TOTAL_S")
        return {}

    def optional(name: str) -> float | None:
        """``name`` as a float > 0, or None when unset or off."""
        if env_is_off(os.environ.get(name, "")):
            return None
        return _env_float(name, 0.0, 0.0, strict=True)

    segment = optional("FR_CHAIN_SEGMENT_S")
    if os.environ.get("FR_BUDGET_S", "").strip():
        budget = _env_float("FR_BUDGET_S", 0.0, reserve_s(), strict=True)
    elif segment is not None:
        budget = segment + reserve_s() + CHAIN_STARTUP_ALLOWANCE_S
    else:
        budget = float(DEFAULT_BUDGET_S)
    run = os.environ.get("FR_CHAIN_RUN", "").strip()
    if "/" in run:
        raise ValueError(f"FR_CHAIN_RUN must be a run name, got {run!r}")
    return {
        "total_s": _env_float("FR_CHAIN_TOTAL_S", 0.0, 0.0, strict=True),
        "segment_s": segment,
        "budget_s": budget,
        "resume": env_bool("FR_CHAIN_RESUME"),
        "save_every_s": optional("FR_CHAIN_SAVE_EVERY_S"),
        "run": run or None,
    }


def apply_chain(trainer_config, chain: dict[str, Any]):
    """Point a chained run's trainer at the chain's checkpoints (no-op when off).

    ``resume``: the trainer must load a checkpoint (``LoadStrategy.always``; it loads the
    save folder's latest before training, as it does for any run whose folder has one).
    ``run``: the save folder becomes that run's (a sibling of this run's). The W&B
    callback starts a new W&B run per segment (``restart_on_same_run`` off).
    """
    if not chain:
        return trainer_config
    from olmo_core.train.config import LoadStrategy

    if chain["resume"]:
        trainer_config.load_strategy = LoadStrategy.always
    if chain["run"]:
        trainer_config.save_folder = str(
            Path(trainer_config.save_folder).parent / chain["run"]
        )
    wandb = trainer_config.callbacks.get("wandb")
    if wandb is not None and getattr(wandb, "restart_on_same_run", False):
        # Each segment logs its own W&B run (same name): resuming the first one's fails
        # when the Beaker callback changes its beaker_experiment_url (W&B refuses to
        # change a config value), as every segment is a new Beaker job.
        wandb.restart_on_same_run = False
    share = chain["segment_s"]
    logger.info(
        f"chained run: {chain['total_s']:.0f} training s in all, this segment "
        + ("until its budget" if share is None else f"{share:.0f} s at most")
        + f" ({chain['budget_s']:.0f} s from job start), checkpoints in "
        f"{trainer_config.save_folder}" + (" (resume)" if chain["resume"] else "")
    )
    return trainer_config


def student_lr_mult() -> float | None:
    """``FR_STUDENT_LR_MULT``; 1.0 if only ``FR_STUDENT_TAIL_S`` is set; else None (off)."""
    value = os.environ.get("FR_STUDENT_LR_MULT")
    if value:
        mult = float(value)
        if mult <= 0:
            raise ValueError(f"FR_STUDENT_LR_MULT must be > 0, got {mult}")
        return mult
    # The tail steps the student's param group alone, so it needs one.
    return 1.0 if student_tail_s() > 0 else None


def optim_config(base, optimizer: str = "adamw"):
    """The recipe's AdamW config ``base``, or Muon + ``base`` for the other parameters.

    ``optimizer="muon"`` (or FR_OPTIM=muon, which overrides the argument): Muon for the
    2-D weights of every attention block (encoder, decoder, pooler), ``base``'s AdamW
    for every other parameter. The Muon peak LR is FR_MUON_LR, by default ``base``'s LR
    (Moonlight's update-RMS matching makes the AdamW LR and weight decay carry over).

    FR_STUDENT_LR_MULT / FR_STUDENT_TAIL_S (:func:`student_lr_mult`): the student in its
    own AdamW group; with ``optimizer="adamw"`` that is a ``MuonAdamWConfig`` with no
    Muon parameters (``muon_params=[]``), whose AdamW groups step as torch's AdamW.
    """
    optimizer = os.environ.get("FR_OPTIM", optimizer)
    mult = student_lr_mult()
    if optimizer == "adamw":
        if mult is None:
            return base
        return MuonAdamWConfig.from_adamw(base, muon_params=[], student_lr_mult=mult)
    if optimizer != "muon":
        raise ValueError(f"unknown optimizer {optimizer!r} (adamw or muon)")
    muon_lr = os.environ.get("FR_MUON_LR")
    extra: dict[str, Any] = {}
    if env_bool("FR_MUON_COMPILED"):
        # Throughput option: compiled per-bucket Muon update (research/throughput_v2.md).
        extra["muon_compiled"] = True
    return MuonAdamWConfig.from_adamw(
        base,
        muon_lr=float(muon_lr) if muon_lr else None,
        student_lr_mult=mult,
        **extra,
    )


def weight_ema_callback(spec: str | None = None) -> WeightEMACallback | None:
    """The weight-EMA callback for ``spec`` (FR_EMA overrides it), or None.

    ``""``/``"off"``: no EMA. ``"0.999"``: per-step decay. ``"600s"``: wall-clock
    half-life in seconds. The final checkpoint's model is the EMA; the raw weights are
    saved to ``<save_folder>/raw/step<N>`` (evaluable like any step dir).
    """
    spec = os.environ.get("FR_EMA", spec or "").strip()
    if env_is_off(spec):
        return None
    if spec.endswith("s"):
        return WeightEMACallback(half_life_s=float(spec[:-1]), save_raw_weights=True)
    return WeightEMACallback(decay=float(spec), save_raw_weights=True)


def apply_fast_trainer(trainer_config, module_path: str, ema: str | None = None):
    """Budget callback, evals off, one final checkpoint; evals pointed at module_path.

    ``ema``: see :func:`weight_ema_callback` (default: FR_EMA, else no EMA).
    Chained segments (:func:`chain_options`): the segment's budget, the chain fields of
    the budget callback and the chain's checkpoint folder (:func:`apply_chain`).
    """
    # All 32 final-eval tasks, so final-eval jobs that rebuild this module find them.
    from fast_recipe_evals import set_final_eval_tasks

    trainer_config = set_final_eval_tasks(trainer_config, module_path)
    trainer_config.callbacks["downstream_evaluator"].enabled = False
    budget = float(os.environ.get("FR_BUDGET_S", DEFAULT_BUDGET_S))
    watchdog = env_bool("FR_BUDGET_WATCHDOG", True)
    chain = chain_options()
    chain_fields: dict[str, Any] = {}
    if chain:
        budget = chain["budget_s"]
        chain_fields = {
            "chain_total_s": chain["total_s"],
            "chain_segment_s": chain["segment_s"],
            "chain_resume": chain["resume"],
            "chain_save_every_s": chain["save_every_s"],
        }
    reserve = reserve_s()
    timeouts: dict[str, Any] = watchdog_timeouts(reserve)
    if not watchdog:
        timeouts["watchdog_grace_s"] = None  # off
    trainer_config.callbacks["time_budget"] = TimeBudgetCallback(
        budget_s=budget,
        reserve_s=reserve,
        student_tail_s=student_tail_s(),
        **timeouts,
        **progress_watchdog_options(),
        **chain_fields,
    )
    # The budget callback ends training; max_duration only has to be out of reach.
    trainer_config.max_duration = Duration.steps(100_000_000)
    ckpt = trainer_config.callbacks["checkpointer"]
    ckpt.save_interval = 100_000_000
    ckpt.ephemeral_save_interval = None
    if env_bool("FR_SKIP_STEP0_SAVE") and not chain:
        # No checkpoint of the initial weights (nothing reads it): one Weka write less
        # at the start. A chained run keeps it (a segment rerun may resume from it).
        ckpt.pre_train_checkpoint = False
    if env_bool("FR_WANDB_BACKGROUND"):
        apply_background_wandb_init(trainer_config)
    ema_callback = weight_ema_callback(ema)
    if ema_callback is not None:
        if chain:
            # Its final swap puts the EMA weights into the segment's checkpoint, which
            # the next segment would resume from (and its average restarts).
            raise ValueError("FR_EMA does not work with chained segments")
        trainer_config.callbacks["weight_ema"] = ema_callback
    return apply_chain(trainer_config, chain)


def apply_background_wandb_init(trainer_config):
    """``FR_WANDB_BACKGROUND=1``: W&B init in the background, overlapping the warm-ups.

    The W&B callback's ``background_init`` (``OlmoEarthWandBCallback``), and the Beaker
    callback, whose pre_train reads the W&B run, as a ``DeferredBeakerCallback``.
    """
    wandb = trainer_config.callbacks.get("wandb")
    if not isinstance(wandb, OlmoEarthWandBCallback):
        raise ValueError(
            f"FR_WANDB_BACKGROUND needs an OlmoEarthWandBCallback, got {type(wandb)}"
        )
    wandb.background_init = True
    beaker = trainer_config.callbacks.get("beaker")
    if beaker is not None and not isinstance(beaker, DeferredBeakerCallback):
        trainer_config.callbacks["beaker"] = DeferredBeakerCallback(
            **{f.name: getattr(beaker, f.name) for f in dataclasses.fields(beaker)}
        )
    return trainer_config


def build_dataset_config(common: CommonComponents):
    """The v1.3 dataset on the chunked #705 set with crop-only reads."""
    config = v13.build_dataset_config(common)
    config.h5py_dir = H5_705
    config.read_crop_only = True
    return config


class V13Recipe:
    """The v1.3 stack with fast-recipe defaults, parameterized; a module binds one.

    A recipe module does ``R = V13Recipe(MODULE_PATH, ...)`` and ``R.run()`` under
    ``__main__``. Everything that changes the model's structure must be a constructor
    argument (eval jobs rebuild the model from the module), not a CLI override.
    """

    def __init__(
        self,
        module_path: str,
        *,
        size_name: str = "base_shallow_decoder",
        pooler_dim: int = 768,
        batch: int = 64,
        microbatch: int | None = None,
        lr: float = 1e-4,
        warmup: int = 2000,
        alpha_f: float = 0.0,
        supervision_base_weight: float = v13.SUPERVISION_BASE_WEIGHT,
        num_workers: int = 18,
        compile_model_forward: bool = True,
        compact_samples: int | None = None,
        optimizer: str = "adamw",
        schedule: str = "cos",
        wsd_decay_fraction: float = 0.2,
        wsd_shape: str = "1-sqrt",
        ema: str | None = None,
    ) -> None:
        """Bind the recipe's settings; see the class docstring.

        ``optimizer``, ``schedule`` (+ ``wsd_*``) and ``ema`` are the opt-in training
        options of :func:`optim_config`, :func:`time_budget_scheduler` and
        :func:`weight_ema_callback` (their FR_* environment variables override them).
        """
        self.module_path = module_path
        self.size_name = size_name
        self.pooler_dim = pooler_dim
        self.batch = batch
        self.microbatch = microbatch or batch
        self.lr = lr
        self.warmup = warmup
        self.alpha_f = alpha_f
        self.supervision_base_weight = supervision_base_weight
        self.num_workers = num_workers
        self.compile_model_forward = compile_model_forward
        # None: the #705 H5 set with crop reads. N: the first N rows of the compact
        # 32x32-crop set (a uniform random subset), read into RAM at start.
        self.compact_samples = compact_samples
        self.optimizer = optimizer
        self.schedule = schedule
        self.wsd_decay_fraction = wsd_decay_fraction
        self.wsd_shape = wsd_shape
        self.ema = ema

    def build_model_config(self, common: CommonComponents) -> LatentMIMConfig:
        """v1.3 model at this size and supervision weight."""
        config = build_v13_sized_model_config(common, self.size_name, self.pooler_dim)
        config.supervision_head_config = v13.build_supervision_head_config(
            base_weight=self.supervision_base_weight
        )
        return config

    def build_train_module_config(self, common: CommonComponents):
        """v1.3 train module with this batch, LR, optimizer and wall-clock schedule."""
        config = v13.build_train_module_config(common)
        config.rank_microbatch_size = self.microbatch
        config.optim_config.lr = self.lr
        config.optim_config = optim_config(config.optim_config, self.optimizer)
        config.scheduler = time_budget_scheduler(
            self.warmup,
            self.alpha_f,
            self.schedule,
            self.wsd_decay_fraction,
            self.wsd_shape,
        )
        config.compile_model_forward = self.compile_model_forward
        return config

    def build_dataloader_config(self, common: CommonComponents):
        """v1.3 sampler with this batch."""
        config = v13.build_dataloader_config(common)
        config.global_batch_size = self.batch
        config.num_workers = self.num_workers
        config.shared_batch_shapes = True
        if self.compact_samples is not None:
            config.tile_size = COMPACT_CROP_PX
        return config

    def build_dataset_config(self, common: CommonComponents):
        """H5 crop reads, or the compact crop set when compact_samples is set."""
        config = build_dataset_config(common)
        if self.compact_samples is not None:
            config.compact_crop_dir = COMPACT_C32
            config.compact_num_samples = self.compact_samples
            config.compact_prewarm = True
        return config

    def build_trainer_config(self, common: CommonComponents):
        """Wall-clock budget, evals off, evals (when run) rebuild this module."""
        return apply_fast_trainer(
            v13.build_trainer_config(common), self.module_path, self.ema
        )

    def run(self) -> None:
        """Run the experiment."""
        from olmoearth_pretrain.internal.experiment import main

        main(
            common_components_builder=v13.build_common_components,
            model_config_builder=self.build_model_config,
            train_module_config_builder=self.build_train_module_config,
            dataset_config_builder=self.build_dataset_config,
            dataloader_config_builder=self.build_dataloader_config,
            trainer_config_builder=self.build_trainer_config,
            visualize_config_builder=v13.build_visualize_config,
        )
