"""Shared builders for recipes on the lean 1-GPU training path.

A recipe opts in by building its data, data loader and train module with the functions
here (see ``lean_v13_base.py``); the model, losses, optimizer and trainer (wall-clock
budget, single final checkpoint, evals off) are the v1.3 fast-recipe ones from
``recipe_common``. What changes:

* data: the compact 32x32 crop set (``COMPACT_DIR``) read raw by
  :class:`~olmoearth_pretrain.data.lean_loader.LeanDataLoader`, in RAM
  (``FR_LEAN_RAM_ROWS`` rows, default 200k) or by ``pread`` of all rows (``FR_LEAN_RAM_ROWS=0``);
* shapes: a fixed list of buckets (``FR_LEAN_BUCKETS``: a preset name, default
  ``v13_like``) instead of the continuous v1.3 shape sampler;
* step: :class:`~olmoearth_pretrain.train.train_module.lean_latent_mim.LeanLatentMIMTrainModule`
  (GPU batch assembly and masking, one CUDA graph per bucket).

Environment overrides (read when the config is built):
``FR_LEAN_BUCKETS`` (preset), ``FR_LEAN_RAM_ROWS`` (0 = pread from Weka),
``FR_LEAN_BG_LOAD`` / ``FR_LEAN_DIRECT_IO`` / ``FR_LEAN_LOAD_THREADS`` /
``FR_LEAN_LOAD_CHUNK_MIB`` (how the RAM rows load, :func:`ram_load_settings`; by
default in the background, so training starts before the load ends),
``FR_LEAN_IO_THREADS``, ``FR_LEAN_STATIC=1`` (also compile the whole forward per
bucket: ~20-25% faster steps, ~90-120 s of cold compile per bucket, so use it with a
warm ``TORCHINDUCTOR_CACHE_DIR`` such as ``FR_INDUCTOR_CACHE`` in train_job.sh), and the
opt-in training options of ``recipe_common`` (``FR_OPTIM=muon``, ``FR_SCHEDULE=wsd``,
``FR_EMA``, ``FR_STUDENT_LR_MULT``, ``FR_STUDENT_TAIL_S``), the first three also
settable from a module through the builders' arguments, and its opt-in model options
(``FR_QK_NORM``, ``FR_ZERO_INIT_PROJ``, ``FR_MLP_ACT``, ``FR_PATCH_WHITEN``,
``FR_POOLER_CONTENT_Q``; applied by ``recipe_common.build_v13_sized_model_config``, see
``apply_model_options``).

Bad-node exits (default off; ``recipe_common.progress_watchdog_options``, the
``TimeBudgetCallback`` progress watchdog of :mod:`olmoearth_pretrain.train.time_budget`):
``FR_STALL_EXIT_S=<s>`` (e.g. 900) ends the process with exit code 77 when no step
starts or ends for ``s`` seconds; ``FR_MIN_SPS=<steps/s>`` (e.g. 5.0) with exit code 78
when the steps per second over the last ``FR_MIN_SPS_WINDOW_S`` (default 600) are below
it, checked once a minute from ``FR_MIN_SPS_AFTER_S`` (default 1800) seconds after the
first step (and, with ``FR_MIN_SPS_UNTIL_S=<s>``, only until ``s`` seconds after it).
Both arm at the end of the first step (after the start-up compile and the
bucket captures) and stand down once the loop stops (the deadline's final save); neither
saves a checkpoint. The budget watchdog's codes are 75 and 76 (``FR_BUDGET_WATCHDOG``).
With ``FR_STALL_EXIT_S``, a GIL-free hard exit (code 1, ``Timeout (h:mm:ss)!`` and every
thread's stack in the log) also ends a hang the Python watchdogs cannot, after
``FR_STALL_HARD_EXIT_S`` (default ``FR_STALL_EXIT_S`` + 120 s; ``0``: off).

Gradient accumulation (default off): ``FR_LEAN_ACCUM=<k>`` makes each optimizer step
``k`` microbatches of the recipe's batch size (one CUDA-graph replay each, same bucket):
``global_batch_size = k x batch``, ``rank_microbatch_size = batch``. With ``FR_ARGS``
batch overrides, set both: e.g. ``FR_LEAN_ACCUM=2 FR_ARGS="--data_loader.global_batch_size=512
--train_module.rank_microbatch_size=256"`` is 2 x 256 (the module refuses a mismatch).
Warmup and other step counts stay in optimizer steps.

Speed-ups (default off; ``research/factorized_encoder.md``, Part F):
``FR_LEAN_SKIP_UNUSED=1`` (exact: embed only visible tokens, project targets only for
decoded tokens, compact pooler read, decoder output only for decoded tokens),
``FR_LEAN_SUP_DIRECT=1`` (exact: supervision heads predict at the target resolution
directly), ``FR_LEAN_MAX_QUERIES=<n>`` (changes training: buckets with more than ``n``
location queries per sample get coarser query patch sizes).

More exact speed-ups (default off; ``LeanLatentMIMTrainModuleConfig``): ``FR_LEAN_FLASH_VARLEN=1``
(the encoder's padded self-attention and the pooler's compact read as flash-attn varlen
segments instead of masked SDPA), ``FR_LEAN_GRAPH_GRADS=1`` (each step's backward writes
fresh gradients, owned by the bucket's CUDA graph: no zero fill, no accumulate),
``FR_LEAN_ASYNC_H2D=1`` (the batch's host-to-device copy on a side stream, overlapping the
previous step), ``FR_LEAN_GLUE=1`` (with ``FR_LEAN_SKIP_UNUSED``: the encoder and the target
projection share their input resize; the decoder's outputs placed with a pad),
``FR_LEAN_FAST_MOCK=1`` (start-up: tile the warm-up batches' random values instead of
drawing each; they train nothing), ``FR_LEAN_COMPILE_GLUE=1`` (compile the glue around
the block stacks with static shapes per bucket, the blocks kept as opaque per-block
compiled calls and every random draw eager: the default path's random numbers and math,
with most of ``FR_LEAN_STATIC``'s gain; it compiles per bucket too, so point
``FR_INDUCTOR_CACHE`` at a persistent dir to reuse it).

Throughput options (default off; ``research/throughput_v2.md``): ``FR_LEAN_FA3=1``
(FlashAttention-3 for every attention call; needs the ``flash_attn_3`` wheel),
``FR_BLOCK_COMPILE=max-autotune|cdt`` (Inductor options for the per-block compile),
``FR_LEAN_FAST_RESIZE=1`` (the patch embeddings' resize as fused separable tap sums),
``FR_LEAN_COMPILE_POOLER=1`` (per-block compile of the AttentionPooler's blocks, which ran
eagerly, and the direct supervision heads traced into the compiled glue);
``FR_BF16_RESIDUAL=1`` changes the numerics (bf16 residual streams in the block stacks).

Start-up options (default off; ``research/startup.md`` of fast_short;
:mod:`olmoearth_pretrain.train.lean.compile_cache`), each reusing compile work a
previous run cached, none changing the compiled code: ``FR_AOT_CACHE_CUSTOM_AUTOGRAD=1``
(graphs with custom autograd functions, i.e. flash-attention, use the AOTAutograd cache
instead of re-tracing their joint graph at every start), ``FR_AOT_CACHE_SYMBOLIC_VIEWS=1``
(graphs returning a view built with a symbolic size are saved there too, without the
view-replay record that does not pickle), ``FR_CDT_CACHE=1`` (with
``FR_BLOCK_COMPILE=cdt``: kernels run the cached coordinate-descent config instead of
being tuned again at every start), ``FR_MEGA_CACHE=<dir>`` (the compiled code one run
configuration needs in ONE file, ``<dir>/<key>.tar``, unpacked to local disk at start
instead of reading ``FR_INDUCTOR_CACHE`` file by file; the first run of a key writes it;
:func:`mega_cache_path`; implies ``FR_CDT_CACHE``), ``FR_MEGA_CACHE_LOCAL=<dir>`` (its
local directory, default ``$TMPDIR/lean_mega_cache``).

Shape mixture (default: the preset's fixed weights; ``research/buckets.md``):
``FR_LEAN_CURRICULUM=<name>`` (``coarse_to_fine`` | ``fine_late`` | ``eval_late``; see
:mod:`olmoearth_pretrain.train.lean.curriculum`) makes the bucket probabilities a function
of the wall-clock training progress (host-side draw; the same buckets and CUDA graphs);
``FR_LEAN_CURRICULUM_STEPS=<n>`` drives it by step / n instead. ``FR_LEAN_BUCKETS=
v13_like_eval`` adds the 16x16 px eval geometries at patch sizes 1 and 2 (per-pixel
queries) at reduced per-bucket batch sizes.

Larger spatial extent (set ``fr_c64`` in ``datasets/README.md``): ``FR_LEAN_BUCKETS=
v13_like_wide`` adds 48-64 px buckets (ps4 12x12 and 16x16 grids, ps8 8x8; ~12% of the
steps, at reduced per-bucket batch fractions) read from a second compact set of 64x64
crops, ``FR_LEAN_COMPACT_DIR_WIDE`` (default ``.../datasets/fr_c64``), by ``pread`` from
its files (``FR_LEAN_WIDE_RAM_ROWS=<k>``: its first k rows in RAM instead, ~2.6 MB
each). The main set stays as above; a preset without wide buckets never opens it.

Full-sensor encode buckets (``LeanBucket.all_sensors``): ``FR_LEAN_BUCKETS=
v13_like_wide2_all3`` is ``v13_like_wide2`` plus copies of ``v13_like``'s six full-year
ps1 / ps2 / ps4 buckets (4x4 tokens, 12 months) on ~20% of the steps at 0.6 of the batch
(~15% of the samples), whose samples encode S2, S1 and Landsat together at half the
months and decode all three at the other half (the default masking encodes 2 of the
3); ``v13_like_wide2_all3l`` has them on ~9% of the steps. The step logs
``lean/all_sensors``.

Local-disk copy of the sets (default off; ``CompactSourceConfig.local_cache_dir``):
``FR_LEAN_LOCAL_CACHE=<dir>`` (e.g. ``/tmp/fr_cache``, on the container's local disk)
copies the files of every set read by ``pread`` (the main set with
``FR_LEAN_RAM_ROWS=0``, the wide set unless ``FR_LEAN_WIDE_RAM_ROWS``) to ``<dir>`` in
background threads from the start of the job (``O_DIRECT`` both ways, unnamed files that
vanish with the process), and reads each chunk from the copy once it is there; the
batches are bitwise the same. ``FR_LEAN_LOCAL_CACHE_THREADS`` (32 concurrent copies),
``FR_LEAN_LOCAL_CACHE_CHUNK_MIB`` (16), ``FR_LEAN_LOCAL_CACHE_RESERVE_GIB`` (space left
free on the disk; default 10% of it: files that do not fit stay on Weka),
``FR_LEAN_LOCAL_IO_THREADS`` (crop-reading threads once every read is local, default
32; 0 keeps ``FR_LEAN_IO_THREADS``). The step logs ``lean/local_cache_frac``.

Cropland row reweighting (default off; :mod:`olmoearth_pretrain.data.row_weights`):
``FR_LEAN_ROW_WEIGHTS=<scheme>`` samples the main set's rows by their precomputed
cropland pixel fraction (``<set>/stats/row_stats.npz``, from
``compact_row_stats.py``; ``FR_LEAN_ROW_STATS`` overrides the path): ``crop2`` /
``crop3`` (rows with ``crop_frac >= FR_LEAN_CROP_THRESHOLD``, default 0.1, drawn 2x / 3x
as often), ``cropmix`` (half of every step from those rows, half uniform),
``uniform`` (the default order, but log ``lean/crop_frac``). Unset: the original
uniform order. ``FR_LEAN_ROW_WEIGHTS=rarecrop[<k>]`` (default k 4) instead draws rows
holding rare fine crop classes (CDL orchards, grapes, fruits/vegetables, berries,
sorghum, sunflower, barley, triticale, small grains, pulses, other crops) up to k times
per epoch by their inverse-square-root-frequency rarity score
(``<set>/stats/rarecrop_stats.npz`` from ``compact_rarecrop_stats.py``;
``FR_LEAN_RARE_STATS`` overrides the path, ``FR_LEAN_RARE_SAT``, default 0.1, is the
score that earns the full k); steps log ``lean/rare_frac`` and ``lean/rare_rows``.

CDL class balance (default off; ``SupervisionModalityConfig.class_weights``):
``FR_SUP_CLASS_BALANCE=<power>`` (e.g. 0.5) weights each pixel of the CDL supervision
head's cross-entropy by its class's inverse training frequency to that power
(``recipe_common.apply_sup_class_balance``; capped at ``FR_SUP_CLASS_BALANCE_CAP``,
default 10, times the mean; mean weight 1 over the training pixels).

S2-only encoder dropout (default off; ``LeanLatentMIMTrainModuleConfig.s2_only_prob``):
``FR_LEAN_S2ONLY_P=<p>`` (e.g. 0.25) gives the online encoder only Sentinel-2 in a
fraction ``p`` of the samples (those with Sentinel-2 data), as the S2-only evals
(``pastis``, ``m-eurosat``) feed it; Sentinel-1 and Landsat are not encoded there but
still decoded when they draw the decode role, the maps and supervision as usual. Same
buckets, bounds and graphs; the step logs ``lean/encoder_s2_only``.

Season-block time masking (default off; ``LeanLatentMIMTrainModuleConfig.time_block``):
``FR_LEAN_TIME_BLOCK=<k>`` (e.g. 3) decodes, in the samples masked by whole timesteps,
alternating blocks of ``k`` consecutive months (random phase, clipped at the window's
ends) instead of a random half of the months; same numbers of encoded and decoded
months, so the same buckets, bounds and graphs.

Denoised Sentinel-1 targets (default off; ``LeanLatentMIMTrainModuleConfig.target_s1_multilook``):
``FR_TARGET_S1_MULTILOOK=<k>`` (odd, e.g. 3) gives the frozen target projection
Sentinel-1 after a ``k x k`` spatial mean of its linear power (multilook); the online
encoder sees the raw values. Target-only patch whitening is ``FR_PATCH_WHITEN=target``
(a model option, above).

Valid-observation targets (default off; ``LeanLatentMIMTrainModuleConfig.drop_cloudy_targets``):
``FR_LEAN_DROP_CLOUDY_TARGETS=1`` (or ``cloud_snow``) turns Sentinel-2 and Landsat decode
tokens whose target pixel is cloud or snow (a temporal-outlier blue test and an NDSI snow
test; ``research/innovation_round1.md`` #4) TARGET_ENCODER_ONLY: no loss, not a negative;
``FR_LEAN_DROP_CLOUDY_TARGETS=cloud`` flags cloud only. Same buckets, bounds and graphs;
the step logs ``lean/cloudy_targets/<modality>`` (share of decode tokens dropped).

Decode the unused tokens, "encode once, decode more" (default off;
``LeanLatentMIMTrainModuleConfig.decode_unused``): ``FR_LEAN_DECODE_UNUSED=<f>`` (in
``(0, 1]``) turns a fraction ``f`` of each S2 / S1 / Landsat band set's valid
target-only tokens (neither encoded nor decoded) into decoder targets of the same encoder
pass; ``FR_LEAN_DECODE_UNUSED_KIND`` picks which: ``temporal`` (the encoded sensors at
the hidden months), ``cross`` (the decoded sensor at the visible months) or ``both``
(default). Larger decoder bounds (new graphs; ~1.5-2.5x the decoded tokens at ``f = 1``);
the cloudy-target drop applies to the added tokens too. The step logs
``pd_kind/loss_<orig|temporal|cross>`` and ``pd_kind/tokens_<...>``.
``FR_LEAN_MAP_DECODE_FRAC=<g>`` (in ``(0, 1]``, default 1) decodes a random
``ceil(g * n)`` of each decode-only map's ``n`` tokens instead of all (a cost offset; the
supervision heads are unchanged).

Same-month false-negative masking (default off; the patch-discrimination loss's
``same_month_threshold``, ``research/innovation_round1.md`` #6): ``FR_PD_SAME_MONTH_FN=<c>``
(e.g. 0.98) leaves out of each S2/S1/Landsat decode token's softmax the negatives of the
same sample and month whose target cosine with its target exceeds ``c``; a token left with
no negative is skipped (not its sample). The step logs
``pd_same_month/masked_negatives/<modality>`` and ``pd_same_month/skipped_rows/<modality>``.

The self-snapshot deep target (``FR_SELF_TARGET_*``), recorded as no gain, was removed in
the code-review cleanup (git tag ``fr-pre-cleanup`` has it); setting ``FR_SELF_TARGET_AT``
now only logs a warning (``recipe_common.warn_removed_options``).

Nonlinear-phenology target (default off; ``LeanLatentMIMTrainModuleConfig.pheno_*``,
:mod:`olmoearth_pretrain.train.lean.phenology`, ``research/crop_gap_diagnosis.md`` H1):
``FR_PHENO_TARGET=1`` gives the loader every stored slot's validity and month
(``timeline_inputs``), the model a zero-initialized head on the location tokens
(``recipe_common.apply_model_options``; ``FR_PHENO_HIDDEN``, default 256, 0 = linear),
and adds the head's masked MSE against 100 standardized phenology descriptors of each
location cell's pixels over their whole stored timeline (monthly NDVI / red-edge / NDMI /
SWIR ratio / S1 curves, green-up / peak / harvest timing, amplitude, ...).
``FR_PHENO_W`` (weight, 0.3), ``FR_PHENO_STATS`` (the statistics, default
``recipe_common.PHENO_STATS``), ``FR_PHENO_CLOUD`` (``cloud_snow``, the default, ``cloud``
or ``off``: optical observations treated as missing), ``FR_PHENO_MIN_MONTHS`` (6: valid
calendar months a pixel's phenology scalars need). The step logs ``pheno/loss``
(unweighted), ``pheno/loss_<group>`` and ``pheno/valid_frac``.

OSM land-use supervision (default off; ``LeanLatentMIMTrainModuleConfig.osm_landuse*``,
:mod:`olmoearth_pretrain.train.lean.osm_landuse`, ``research/eurolu_feasibility.md``):
``FR_OSM_LANDUSE=1`` reads the ``osm_landuse`` side layer with the sets
(``CompactSourceConfig.side_layers``; ``build_osm_landuse.py``: OSM vineyard / orchard /
olive / greenhouse / nursery / allotment / farmland / meadow polygons per pixel, rows
within 5 km of France or over the PASTIS tiles invalid), gives the model a
zero-initialized head on the location tokens (``recipe_common.apply_model_options``;
``FR_OSM_LANDUSE_HIDDEN``, default 0 = linear) and adds its cell-weighted BCE (per-class
batch ``pos_weight``) against each location cell's class shares.
``FR_OSM_LANDUSE_DIR`` (the main set's side directory, default ``<main set>_osmlu``,
e.g. ``datasets/fr_c32_osmlu``), ``FR_OSM_LANDUSE_DIR_WIDE`` (the 64 px set's, default
``<wide set>_osmlu``; ``none``: the wide buckets' steps carry no labels),
``FR_OSM_LANDUSE_W`` (weight, 0.1: the OSM raster head's), ``FR_OSM_LANDUSE_CLASSES``
(comma-separated, default ``vineyard,orchard,olive,greenhouse,plant_nursery,allotments,
farmland,meadow``; also ``plantation``, ``farmland_crop``), ``FR_OSM_LANDUSE_NEG``
(``all``, the default: every unlabeled pixel of a valid row is a negative; ``mapped``:
only pixels inside some OSM land-use / natural / leisure area count). The step logs
``osmlu/loss`` (unweighted), ``osmlu/loss_<class>``, ``osmlu/pos_frac_<class>``,
``osmlu/skill``, ``osmlu/valid_rows`` and ``osmlu/valid_frac``.

Climate-context supervision (default off; ``LeanLatentMIMTrainModuleConfig.envctx*``,
:mod:`olmoearth_pretrain.train.lean.envctx`, lever #6 of ``research/big_levers.md``):
``FR_ENVCTX=1`` reads the ``envctx`` row layer (and ``koppen``) with the sets
(``CompactSourceConfig.row_layers``; ``build_envctx.py``: each row's window's 48-value
z-scored ERA5-Land climate vector and Koppen-Geiger class; rows without ERA5-Land data
invalid), gives the model a zero-initialized window-level head on the mean of the
location tokens (``recipe_common.apply_model_options``; ``FR_ENVCTX_HIDDEN``, default 0
= linear) and adds its smooth-L1 on the vector and the Koppen cross-entropy.
``FR_ENVCTX_DIR`` (the main set's directory, default ``<main set>_envctx``, e.g.
``datasets/fr_c32_envctx``), ``FR_ENVCTX_DIR_WIDE`` (the 64 px set's, default ``<wide
set>_envctx``; ``none``: the wide buckets' steps carry no targets), ``FR_ENVCTX_W``
(weight of the smooth-L1 term, 0.1), ``FR_ENVCTX_KOPPEN_W`` (weight of the Koppen term;
default 0.02 if the main directory has ``koppen.npy``, else 0; 0: no Koppen term),
``FR_ENVCTX_BETA`` (smooth-L1 transition, 1.0). The step logs ``envctx/loss``
(unweighted), ``envctx/r2``, ``envctx/r2_<group>``, ``envctx/valid_frac`` and with the
Koppen term ``envctx/koppen_loss``, ``envctx/koppen_acc``, ``envctx/koppen_valid_frac``.

Extra rows (default off; ``LeanDataLoaderConfig.extra_rows``, :func:`extra_rows_spec`):
``FR_LEAN_EXTRA_ROWS="<name>[=<dir>[+<dir>]]:<f>[,...]"`` adds compact sets as extra
sources (``<name>`` for the first directory, ``<name>_wide`` for the second; read by
``pread``, with the local copy if ``FR_LEAN_LOCAL_CACHE``) and gives each step whose
bucket reads a set of the same crop width probability ``f`` of reading its rows from
it instead (same bucket and CUDA graph, so no extra warm-up or capture). A bare name
uses :data:`EXTRA_ROW_SETS` (``eucrop``: ``datasets/fr_ec32`` + ``datasets/fr_ec64``,
the EuroCrops rows of ``build_eucrop.py``). Steps log ``lean/extra_rows``. Extra-rows
sets carry only the ``eucrop`` side layer and label-head layers (below): no OSM land-use
side layer or climate-context row layer, so their rows are invalid for those terms.

EuroCrops crop-type supervision (default off; ``LeanLatentMIMTrainModuleConfig.eucrop*``,
:mod:`olmoearth_pretrain.train.lean.eucrop`, ``research/big_levers.md`` lever #1):
``FR_EUCROP=1`` reads the ``eucrop`` side layer (``<set>_eucrop``) with every extra-rows
set, gives the model a zero-initialized head on the location tokens
(``recipe_common.apply_model_options``; ``FR_EUCROP_HIDDEN``, default 0 = linear) and
adds its class-balanced soft-target cross-entropies against each location cell's fine
crop-class and coarse-group shares. ``FR_EUCROP_W`` (fine weight, 0.1),
``FR_EUCROP_COARSE_W`` (0.05), ``FR_EUCROP_CB`` (class-balance power, 0.5; 0: off),
``FR_EUCROP_CB_CAP`` (10), ``FR_EUCROP_STATS`` (class counts; default the first
extra-rows set's ``<set>_eucrop/stats/eucrop_px.npz``), ``FR_EUCROP_DIR`` /
``FR_EUCROP_DIR_WIDE`` (side layers for the main / wide sets; default none: their rows
carry no labels). Steps log ``eucrop/loss_fine``, ``eucrop/loss_coarse`` (unweighted by
the term weights), ``eucrop/loss_fine_unweighted``, ``eucrop/acc_fine``,
``eucrop/acc_coarse``, ``eucrop/valid_rows`` and ``eucrop/valid_frac``. Without
extra-rows sets (or ``FR_EUCROP_DIR``) the run is refused.

Legend-driven label heads (default off; ``LeanLatentMIMTrainModuleConfig.label_heads``,
:mod:`olmoearth_pretrain.train.lean.labelhead`, "A1-lite" of ``research/v2_levers.md``):
``FR_LABELHEADS="<layer>[:w=<w>][:hidden=<h>][:cb=<p>][:cbcap=<c>][:dir=<main side
dir>][:dirwide=<wide side dir>][:stats=<npz>][:chw=<ch>=<x>[+<ch>=<x>...]][,...]"`` gives
the model one zero-initialized head per named side layer (``recipe_common.
apply_model_options``) and adds each scored channel's class-balanced soft-target
cross-entropy against the location cells' class shares, weighted ``w`` (default 0.1)
x the channel's weight (``chw``; default the legend's ``weight``, else 1; 0 leaves the
channel out). The layer is read with the main set from ``dir=``, with the wide set from
``dirwide=`` (default none: their rows carry no labels), and with every
``FR_LEAN_EXTRA_ROWS`` set ``<set>`` that has ``<set>_<layer>/meta.json``; a set without
it has invalid rows for that head. With ``FR_LABELHEADS`` on, ``FR_EUCROP`` also reads
``<set>_eucrop`` only for the extra-rows sets that have it (so EuroCrops and other
labelled sets can mix). ``cb`` (class-balance power, default 0: off) uses ``stats=``
(default ``<first side dir>/stats/<layer>_px.npz``), capped at ``cbcap`` (10). Steps log
``<layer>/loss_<channel>``, ``<layer>/acc_<channel>``, ``<layer>/valid_rows`` and
``<layer>/valid_frac`` (plus the window sums ``<layer>/labelled``, ``nll_*``,
``hit_*``, ``px_*``). Without any side directory of a layer the run is refused.

Supervision targets treated as missing near eval windows (default off;
``LeanLatentMIMTrainModuleConfig.sup_mask_near_eval``,
:mod:`olmoearth_pretrain.train.lean.eval_mask`, "WCm" of the tropics report):
``FR_SUP_MASK_NEAR_EVAL="<modality>:<km>[@<eval>[+<eval>...]][,...]"`` (e.g.
``worldcereal:5``; evals default ``africa_crop_mask+ethiopia_crops``) reads the
``eval_dist_km`` row layer with every set (``<set>_evaldist``, from
``build_eval_distance.py distances``: km from each row's 128 px sample footprint to the
nearest window of each eval, all splits; the main, wide and extra-rows sets alike) and
makes the modality's supervision target missing in the rows within ``km`` of any of the
evals' windows. ``FR_SUP_MASK_NEAR_EVAL_SCOPE``: ``head`` (default: only the supervision
head's target) or ``all`` (the modality is missing in those rows for the whole step, its
decode-only map target too). The step logs ``sup_mask/<modality>_rows``.

Two masked views per sample (default off; see :func:`view_settings` and
``research/two_view.md``): ``FR_LEAN_VIEWS`` (1 or 2), ``FR_LEAN_CONTRAST``
(``instance`` | ``dense`` | ``none``; with 2 views the default is ``instance``, and
setting it alone turns 2 views on), ``FR_LEAN_CONTRAST_WEIGHT`` (0.05),
``FR_LEAN_CONTRAST_TAU`` (0.1), and for ``dense``: ``FR_LEAN_DENSE_LOCS`` (16),
``FR_LEAN_DENSE_TOKENS`` (``teacher`` | ``student``), ``FR_LEAN_DENSE_PROJECTOR``
(1 for teacher, 0 for student), ``FR_LEAN_DENSE_SAME_SAMPLE_NEG`` (1).
"""

import hashlib
import importlib.metadata
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import recipe_common as rc  # noqa: E402
from recipe_common import (  # noqa: E402
    EXTRA_ROW_SETS,  # noqa: F401  (re-exported: FR_LEAN_EXTRA_ROWS names)
    extra_rows_spec,
    v13,
)

from olmoearth_pretrain.data.lean_loader import (  # noqa: E402
    CompactSourceConfig,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.data.row_weights import (  # noqa: E402
    DEFAULT_CROP_THRESHOLD,
    DEFAULT_RARE_SATURATION,
)
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.train.lean.buckets import (  # noqa: E402
    BUCKET_PRESETS,
    WIDE_SOURCE,
    LeanBucket,
)
from olmoearth_pretrain.train.lean.compile_cache import source_digest  # noqa: E402
from olmoearth_pretrain.train.lean.envctx import ENVCTX, KOPPEN  # noqa: E402
from olmoearth_pretrain.train.lean.eucrop import EUCROP  # noqa: E402
from olmoearth_pretrain.train.lean.eval_mask import (  # noqa: E402
    EVAL_DIST,
    parse_spec,
)
from olmoearth_pretrain.train.lean.osm_landuse import OSM_LANDUSE  # noqa: E402
from olmoearth_pretrain.train.loss import LossConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)
from olmoearth_pretrain.train.train_module.lean_latent_mim import (  # noqa: E402
    LeanLatentMIMTrainModuleConfig,
)

# FR_LEAN_COMPACT_DIR picks another set in the same format, e.g. .../datasets/fr_c32x2
# (all 1.139M samples x 2 windows).
COMPACT_DIR = os.environ.get(
    "FR_LEAN_COMPACT_DIR", "/weka/dfive-default/josiah/fast_recipe/datasets/fr_c32"
)
# Rows kept in RAM by default: ~655 KB each, so 200k rows is ~131 GB of the job's 230 GB.
DEFAULT_RAM_ROWS = 200_000
# The 64x64 crop set for buckets larger than 32 px (source "wide"): 2.6 MB per row,
# read by pread unless FR_LEAN_WIDE_RAM_ROWS > 0.
COMPACT_DIR_WIDE = os.environ.get(
    "FR_LEAN_COMPACT_DIR_WIDE", "/weka/dfive-default/josiah/fast_recipe/datasets/fr_c64"
)


# FR_OSM_LANDUSE_W's default: the v1.3 binary supervision heads' weight (the OSM raster
# head's), SUPERVISION_BASE_WEIGHT x TASK_TYPE_WEIGHTS[BINARY_CLASSIFICATION].
OSM_LANDUSE_WEIGHT = (
    v13.SUPERVISION_BASE_WEIGHT
    * v13.TASK_TYPE_WEIGHTS[v13.SupervisionTaskType.BINARY_CLASSIFICATION]
)


def ram_load_settings() -> dict[str, Any]:
    """How rows are loaded into RAM (``CompactSourceConfig`` fields), from the env.

    Default: in background threads while the model is built and compiled (a row not
    loaded yet is loaded when a batch first needs it), with ``O_DIRECT`` (no second
    copy in the page cache), 64 concurrent 16 MiB reads. Every batch is the same as
    with the original load-before-training, which ``FR_LEAN_BG_LOAD=0
    FR_LEAN_DIRECT_IO=0 FR_LEAN_LOAD_THREADS=32 FR_LEAN_LOAD_CHUNK_MIB=0`` restores.
    """
    chunk_mib = float(os.environ.get("FR_LEAN_LOAD_CHUNK_MIB", 16))
    return dict(
        background_load=_env_flag("FR_LEAN_BG_LOAD", True),
        direct_io=_env_flag("FR_LEAN_DIRECT_IO", True),
        load_threads=int(os.environ.get("FR_LEAN_LOAD_THREADS", 64)),
        load_chunk_mib=chunk_mib if chunk_mib > 0 else None,
    )


def local_cache_settings() -> dict[str, Any]:
    """The local-disk copy of ``pread`` sets (``CompactSourceConfig`` fields), from the env.

    ``FR_LEAN_LOCAL_CACHE=<dir>`` turns it on; unset (default): no copy, every read from
    the set on Weka. A set held in RAM ignores it.
    """
    reserve = os.environ.get("FR_LEAN_LOCAL_CACHE_RESERVE_GIB")
    return dict(
        local_cache_dir=os.environ.get("FR_LEAN_LOCAL_CACHE") or None,
        local_cache_threads=int(os.environ.get("FR_LEAN_LOCAL_CACHE_THREADS", 32)),
        local_cache_chunk_mib=float(
            os.environ.get("FR_LEAN_LOCAL_CACHE_CHUNK_MIB", 16)
        ),
        local_cache_reserve_gib=float(reserve) if reserve else None,
    )


def local_io_threads() -> int | None:
    """``FR_LEAN_LOCAL_IO_THREADS`` (default 32) with a local copy, else None."""
    if not os.environ.get("FR_LEAN_LOCAL_CACHE"):
        return None
    threads = int(os.environ.get("FR_LEAN_LOCAL_IO_THREADS", 32))
    return threads if threads > 0 else None


def osm_landuse_side_layers(compact_dir: str, env: str) -> dict[str, str] | None:
    """``{"osm_landuse": <side dir>}`` for a set with ``FR_OSM_LANDUSE`` on, else None.

    ``env`` (``FR_OSM_LANDUSE_DIR`` / ``FR_OSM_LANDUSE_DIR_WIDE``) names the side
    directory; unset: ``<compact_dir>_osmlu``; ``none``: no side layer for this set.
    """
    if not rc.osm_landuse_on():
        return None
    side_dir = os.environ.get(env, "").strip()
    if side_dir.lower() == "none":
        return None
    return {OSM_LANDUSE: side_dir or os.path.normpath(compact_dir) + "_osmlu"}


def envctx_row_layers(compact_dir: str, env: str) -> dict[str, str] | None:
    """The climate-context row layers of a set with ``FR_ENVCTX`` on, else None.

    ``{"envctx": <dir>}``, plus ``"koppen"`` when the Koppen term is on
    (``recipe_common.envctx_koppen_weight``) and the directory has ``koppen.npy`` (a
    set without it gets invalid Koppen rows). ``env`` (``FR_ENVCTX_DIR`` /
    ``FR_ENVCTX_DIR_WIDE``) names the directory; unset: ``<compact_dir>_envctx``;
    ``none``: no row layer for this set.
    """
    if not rc.envctx_on():
        return None
    row_dir = rc.envctx_dir(compact_dir, env)
    if row_dir is None:
        return None
    layers = {ENVCTX: row_dir}
    if rc.envctx_koppen_weight() > 0 and (
        env == "FR_ENVCTX_DIR" or os.path.exists(os.path.join(row_dir, "koppen.npy"))
    ):
        layers[KOPPEN] = row_dir
    return layers


def sup_mask_on() -> bool:
    """Whether ``FR_SUP_MASK_NEAR_EVAL`` is on (set and not an off value)."""
    return not rc.env_is_off(os.environ.get("FR_SUP_MASK_NEAR_EVAL", ""))


def sup_mask_spec() -> dict[str, dict[str, Any]] | None:
    """``FR_SUP_MASK_NEAR_EVAL`` (with ``FR_SUP_MASK_NEAR_EVAL_SCOPE``), None if off."""
    if not sup_mask_on():
        return None
    raw = os.environ["FR_SUP_MASK_NEAR_EVAL"]
    scope = os.environ.get("FR_SUP_MASK_NEAR_EVAL_SCOPE", "").strip() or "head"
    spec = parse_spec(raw, scope)
    if not spec:
        raise ValueError(f"FR_SUP_MASK_NEAR_EVAL={raw!r}: no <modality>:<km> entry")
    return spec


def eval_dist_row_layers(compact_dir: str) -> dict[str, str] | None:
    """``{"eval_dist_km": <compact_dir>_evaldist}`` with ``FR_SUP_MASK_NEAR_EVAL``, else None."""
    if not sup_mask_on():
        return None
    return {EVAL_DIST: os.path.normpath(compact_dir) + "_evaldist"}


def set_row_layers(compact_dir: str, envctx_env: str) -> dict[str, str] | None:
    """The set's row layers (climate context, eval distances), None without any."""
    layers = {
        **(envctx_row_layers(compact_dir, envctx_env) or {}),
        **(eval_dist_row_layers(compact_dir) or {}),
    }
    return layers or None


def eucrop_side_layers(compact_dir: str, env: str | None) -> dict[str, str] | None:
    """``{"eucrop": <side dir>}`` for a set with ``FR_EUCROP`` on, else None.

    ``env`` (``FR_EUCROP_DIR`` / ``FR_EUCROP_DIR_WIDE``: the main / wide set) names the
    side directory, default none (those sets carry no labels); ``env`` None (an
    extra-rows set): ``<compact_dir>_eucrop``.
    """
    if not rc.eucrop_on():
        return None
    if env is None:
        return {EUCROP: os.path.normpath(compact_dir) + "_eucrop"}
    side_dir = os.environ.get(env, "").strip()
    if side_dir.lower() in ("", "none"):
        return None
    return {EUCROP: side_dir}


def labelhead_side_layers(role: str) -> dict[str, str]:
    """The label-head layers of the main or wide set (``role``): ``dir=`` / ``dirwide=``."""
    out = {}
    for opt in rc.labelhead_options():
        side_dir = opt.main_dir if role == "main" else opt.wide_dir
        if side_dir:
            out[opt.layer] = side_dir
    return out


def side_layers(
    compact_dir: str, osm_env: str, eucrop_env: str | None, role: str = "main"
) -> dict[str, str] | None:
    """The set's side layers (OSM land use, EuroCrops, label heads), None without any.

    ``role``: ``"main"`` or ``"wide"``, the set's label-head directories.
    """
    layers = {
        **(osm_landuse_side_layers(compact_dir, osm_env) or {}),
        **(eucrop_side_layers(compact_dir, eucrop_env) or {}),
        **labelhead_side_layers(role),
    }
    return layers or None


def extra_row_side_layers(compact_dir: str) -> dict[str, str] | None:
    """An extra-rows set's side layers (EuroCrops, label heads), None without any.

    Without ``FR_LABELHEADS``: ``<set>_eucrop`` with ``FR_EUCROP`` (as before the label
    heads). With it: each label-head layer, and with ``FR_EUCROP`` the ``eucrop`` layer,
    where ``<set>_<layer>`` exists (a set lacking one has invalid rows for that head).
    """
    options = rc.labelhead_options()
    if not options:
        return eucrop_side_layers(compact_dir, None)
    layers = {}
    for layer in [EUCROP] if rc.eucrop_on() else []:
        side_dir = rc.labelhead_extra_dir(compact_dir, layer)
        if side_dir is not None:
            layers[layer] = side_dir
    for opt in options:
        side_dir = rc.labelhead_extra_dir(compact_dir, opt.layer)
        if side_dir is not None:
            layers[opt.layer] = side_dir
    return layers or None


def build_extra_row_sources(
    common: CommonComponents,
) -> tuple[dict[str, CompactSourceConfig], dict[str, float]]:
    """The ``FR_LEAN_EXTRA_ROWS`` sets as extra sources, and their step shares."""
    sources: dict[str, CompactSourceConfig] = {}
    shares: dict[str, float] = {}
    for name, paths, share in extra_rows_spec():
        for k, path in enumerate(paths):
            key = name if k == 0 else f"{name}_wide"
            if key in sources or key == WIDE_SOURCE:
                raise ValueError(f"FR_LEAN_EXTRA_ROWS: source name {key!r} twice")
            sources[key] = CompactSourceConfig(
                compact_dir=path,
                training_modalities=common.training_modalities,
                **ram_load_settings(),
                **local_cache_settings(),
                side_layers=extra_row_side_layers(path),
                row_layers=eval_dist_row_layers(path),
            )
            shares[key] = share
    return sources, shares


def build_dataset_config(common: CommonComponents) -> CompactSourceConfig:
    """The compact crop set, first FR_LEAN_RAM_ROWS rows in RAM (0: pread all rows)."""
    ram_rows = int(os.environ.get("FR_LEAN_RAM_ROWS", DEFAULT_RAM_ROWS))
    return CompactSourceConfig(
        compact_dir=COMPACT_DIR,
        training_modalities=common.training_modalities,
        num_samples=ram_rows if ram_rows > 0 else None,
        in_memory=ram_rows > 0,
        **ram_load_settings(),
        **local_cache_settings(),
        side_layers=side_layers(COMPACT_DIR, "FR_OSM_LANDUSE_DIR", "FR_EUCROP_DIR"),
        row_layers=set_row_layers(COMPACT_DIR, "FR_ENVCTX_DIR"),
    )


def build_extra_sources(
    common: CommonComponents, buckets: list[LeanBucket]
) -> dict[str, CompactSourceConfig] | None:
    """The extra compact sets the buckets read (None if they read only the main set)."""
    names = {b.source for b in buckets if b.source is not None}
    unknown = names - {WIDE_SOURCE}
    if unknown:
        raise ValueError(f"no compact set configured for bucket sources {unknown}")
    if not names:
        return None
    ram_rows = int(os.environ.get("FR_LEAN_WIDE_RAM_ROWS", 0))
    return {
        WIDE_SOURCE: CompactSourceConfig(
            compact_dir=COMPACT_DIR_WIDE,
            training_modalities=common.training_modalities,
            num_samples=ram_rows if ram_rows > 0 else None,
            in_memory=ram_rows > 0,
            **ram_load_settings(),
            **local_cache_settings(),
            side_layers=side_layers(
                COMPACT_DIR_WIDE,
                "FR_OSM_LANDUSE_DIR_WIDE",
                "FR_EUCROP_DIR_WIDE",
                role="wide",
            ),
            row_layers=set_row_layers(COMPACT_DIR_WIDE, "FR_ENVCTX_DIR_WIDE"),
        )
    }


def grad_accum_steps() -> int:
    """``FR_LEAN_ACCUM``: microbatches per optimizer step (default 1)."""
    k = int(os.environ.get("FR_LEAN_ACCUM", 1))
    if k < 1:
        raise ValueError(f"FR_LEAN_ACCUM must be >= 1, got {k}")
    return k


def kept_buckets(preset: str) -> list[LeanBucket] | None:
    """The preset's buckets whose name matches ``FR_LEAN_BUCKET_KEEP`` (a regex), None if unset.

    E.g. ``FR_LEAN_BUCKET_KEEP='^ps(1|2|4|8)_|@wide'`` keeps the ps1/2/4/8 and wide buckets
    (fewer shapes to compile: a shorter start-up). The kept buckets keep their relative
    weights. Names are ``LeanBucket.__str__`` (``ps2_g8_t12_q1``, ``..._f0.25@wide``).
    """
    pattern = os.environ.get("FR_LEAN_BUCKET_KEEP", "").strip()
    if not pattern:
        return None
    kept = [b for b in BUCKET_PRESETS[preset] if re.search(pattern, str(b))]
    if not kept:
        raise ValueError(
            f"FR_LEAN_BUCKET_KEEP={pattern!r} keeps no bucket of {preset!r}"
        )
    return kept


def build_dataloader_config(
    common: CommonComponents, batch_size: int
) -> LeanDataLoaderConfig:
    """v1.3's loader settings (masking, seed, patch sizes) on the lean loader.

    ``batch_size`` samples per microbatch; ``FR_LEAN_ACCUM`` microbatches per step.
    """
    base = v13.build_dataloader_config(common)
    preset = os.environ.get("FR_LEAN_BUCKETS", "v13_like")
    accum = grad_accum_steps()
    kept = kept_buckets(preset)
    extra_sources = build_extra_sources(common, kept or BUCKET_PRESETS[preset])
    row_sources, extra_rows = build_extra_row_sources(common)
    if row_sources:
        extra_sources = {**(extra_sources or {}), **row_sources}
    return LeanDataLoaderConfig(
        work_dir=base.work_dir,
        global_batch_size=batch_size * accum,
        grad_accum_steps=accum,
        min_patch_size=base.min_patch_size,
        max_patch_size=base.max_patch_size,
        sampled_hw_p_list=base.sampled_hw_p_list,
        seed=base.seed,
        token_budget=base.token_budget,
        masking_config=base.masking_config,
        tokenization_config=base.tokenization_config,
        bucket_preset=preset,
        buckets=kept,
        num_io_threads=int(os.environ.get("FR_LEAN_IO_THREADS", 16)),
        bucket_max_location_queries=(
            int(os.environ["FR_LEAN_MAX_QUERIES"])
            if os.environ.get("FR_LEAN_MAX_QUERIES")
            else None
        ),
        curriculum=os.environ.get("FR_LEAN_CURRICULUM") or None,
        curriculum_steps=(
            int(os.environ["FR_LEAN_CURRICULUM_STEPS"])
            if os.environ.get("FR_LEAN_CURRICULUM_STEPS")
            else None
        ),
        extra_sources=extra_sources,
        extra_rows=extra_rows or None,
        row_weights=os.environ.get("FR_LEAN_ROW_WEIGHTS") or None,
        row_stats_path=os.environ.get("FR_LEAN_ROW_STATS") or None,
        crop_threshold=float(
            os.environ.get("FR_LEAN_CROP_THRESHOLD", DEFAULT_CROP_THRESHOLD)
        ),
        rare_stats_path=os.environ.get("FR_LEAN_RARE_STATS") or None,
        rare_saturation=float(
            os.environ.get("FR_LEAN_RARE_SAT", DEFAULT_RARE_SATURATION)
        ),
        fast_mock_batches=_env_flag("FR_LEAN_FAST_MOCK", False),
        local_io_threads=local_io_threads(),
        timeline_inputs=rc.pheno_target_on(),
    )


def cloudy_targets_setting() -> str:
    """``FR_LEAN_DROP_CLOUDY_TARGETS``: ``off`` (unset/0), ``cloud_snow`` (1) or ``cloud``."""
    raw = os.environ.get("FR_LEAN_DROP_CLOUDY_TARGETS", "")
    value = raw.strip().lower()
    if rc.env_is_off(value):
        return "off"
    if value in (*rc.ENV_ON, "cloud_snow"):
        return "cloud_snow"
    if value == "cloud":
        return "cloud"
    raise ValueError(
        f"FR_LEAN_DROP_CLOUDY_TARGETS must be 0, 1, cloud_snow or cloud, got {raw!r}"
    )


def decode_unused_settings() -> dict[str, Any]:
    """The train module's decode-unused and map-fraction fields from the env.

    ``FR_LEAN_DECODE_UNUSED`` (unset / 0: off), ``FR_LEAN_DECODE_UNUSED_KIND`` (default
    ``both``), ``FR_LEAN_MAP_DECODE_FRAC`` (unset / 1: off).
    """
    fraction = os.environ.get("FR_LEAN_DECODE_UNUSED", "").strip()
    kind = os.environ.get("FR_LEAN_DECODE_UNUSED_KIND", "").strip() or "both"
    map_frac = os.environ.get("FR_LEAN_MAP_DECODE_FRAC", "").strip()
    settings = dict(
        decode_unused=float(fraction) if fraction else 0.0,
        decode_unused_kind=kind,
        map_decode_frac=float(map_frac) if map_frac else 1.0,
    )
    if not 0.0 <= settings["decode_unused"] <= 1.0:
        raise ValueError(f"FR_LEAN_DECODE_UNUSED must be in [0, 1], got {fraction!r}")
    if kind not in ("temporal", "cross", "both"):
        raise ValueError(
            f"FR_LEAN_DECODE_UNUSED_KIND must be temporal, cross or both, got {kind!r}"
        )
    if not 0.0 < settings["map_decode_frac"] <= 1.0:
        raise ValueError(f"FR_LEAN_MAP_DECODE_FRAC must be in (0, 1], got {map_frac!r}")
    return settings


def _env_flag(name: str, default: bool) -> bool:
    """A boolean ``FR_*`` flag (``recipe_common.env_bool``: strict; unset: ``default``)."""
    return rc.env_bool(name, default)


def view_settings(
    num_views: int = 1, view_contrast: str = "instance"
) -> dict[str, Any]:
    """The train module's two-view fields: a recipe's defaults, then the environment.

    ``view_contrast`` is the recipe's contrast when it runs two views. ``FR_LEAN_VIEWS``
    overrides ``num_views``; ``FR_LEAN_CONTRAST`` overrides the contrast and, when
    ``FR_LEAN_VIEWS`` is unset, a contrast other than ``none`` turns on two views. With
    one view there is no contrast.
    """
    env_views = os.environ.get("FR_LEAN_VIEWS")
    env_contrast = os.environ.get("FR_LEAN_CONTRAST")
    if env_views is not None:
        num_views = int(env_views)
    elif env_contrast not in (None, "none"):
        num_views = 2
    contrast = env_contrast if env_contrast is not None else view_contrast
    if num_views == 1:
        if env_contrast not in (None, "none"):
            raise ValueError(f"FR_LEAN_CONTRAST={env_contrast} needs FR_LEAN_VIEWS=2")
        contrast = "none"
    dense_tokens = os.environ.get("FR_LEAN_DENSE_TOKENS", "teacher")
    return dict(
        num_views=num_views,
        view_contrast=contrast,
        contrast_weight=float(os.environ.get("FR_LEAN_CONTRAST_WEIGHT", 0.05)),
        contrast_tau=float(os.environ.get("FR_LEAN_CONTRAST_TAU", 0.1)),
        dense_max_locations=int(os.environ.get("FR_LEAN_DENSE_LOCS", 16)),
        dense_tokens=dense_tokens,
        dense_projector=_env_flag("FR_LEAN_DENSE_PROJECTOR", dense_tokens == "teacher"),
        dense_same_sample_negatives=_env_flag("FR_LEAN_DENSE_SAME_SAMPLE_NEG", True),
    )


# FR_* variables that change no compiled graph and no cache key, left out of the
# mega-cache key: run identity, clocks, watchdogs, chained segments, cache and I/O
# locations, the start-up options (not FR_AOT_CACHE_CUSTOM_AUTOGRAD, which is in every
# AOTAutograd cache key), and:
# * the init options (FR_MIMETIC_INIT*, FR_PATCH_EMBED_INIT): they only write weight
#   values when the model is built (nn.attention.mimetic_init_attention,
#   nn.patch_whitening.whiten_patch_embeddings: in-place copies, no module, parameter
#   or buffer added);
# * FR_LEAN_CURRICULUM*: host-side bucket probabilities only (LeanDataLoader.draw_bucket);
#   the train module warms up and captures every bucket whatever the mixture;
# * FR_MUON_LR: a Python float in the optimizer's param groups, as FR_ARGS's LR below.
# A key that is too coarse costs compile time only (torch's own content keys decide
# every cache hit), never correctness.
MEGA_CACHE_KEY_IGNORED = re.compile(
    r"FR_(RUN_NAME|BUDGET_S|BUDGET_WATCHDOG|JOB_START|POST_EVAL|RESERVE_S|"
    r"SKIP_STEP0_SAVE|STALL_.*|MIN_SPS.*|CHAIN_.*|INDUCTOR_CACHE|MEGA_CACHE.*|"
    r"AOT_CACHE_SYMBOLIC_VIEWS|CDT_CACHE|LEAN_LOCAL_.*|LEAN_IO_THREADS|NGPU|"
    r"NO_TORCHRUN|WANDB_.*|FAST_EXIT|MIMETIC_INIT.*|PATCH_EMBED_INIT|"
    r"LEAN_CURRICULUM.*|MUON_LR)"
)
# FR_ARGS flags that change no compiled graph: the seeds, the peak LR and the warmup.
# The LR reaches compiled code only as a tensor (the compiled Muon update's 0-dim
# device LR; the AdamW groups step eagerly, outside the CUDA graphs, which hold only
# forward and backward), and the warmup only the host-side scheduler.
MEGA_CACHE_KEY_IGNORED_ARGS = re.compile(
    r"--(init_seed|data_loader\.seed|train_module\.optim_config\.lr|"
    r"train_module\.scheduler\.warmup)=\S+"
)


def _extra_rows_without_shares(value: str) -> str:
    """``FR_LEAN_EXTRA_ROWS`` for the mega-cache key: its sources, not their shares.

    A share is the probability that a step reads that source's rows instead of its
    bucket's (``LeanDataLoader.step_source``, host side): the bucket, its shapes and
    its graph are the same; which sources exist (their side layers) stays in the key.
    """
    items = (item.strip() for item in value.split(","))
    return ",".join(item.rpartition(":")[0] or item for item in items if item)


def mega_cache_path() -> str | None:
    """``FR_MEGA_CACHE``'s file for this run's configuration, or None (off).

    ``<FR_MEGA_CACHE>/<key>.tar``, the key a digest of what the compiled graphs depend
    on: the torch, Triton and FlashAttention-3 versions, the GPU, the source of
    ``olmoearth_pretrain`` and of these recipe scripts, and the ``FR_*`` environment
    (without :data:`MEGA_CACHE_KEY_IGNORED`; ``FR_ARGS`` without the seeds, the LR and
    the warmup; ``FR_LEAN_EXTRA_ROWS`` without its shares). The parts are written next
    to it as ``<key>.json`` (once).
    """
    import torch

    import olmoearth_pretrain

    directory = os.environ.get("FR_MEGA_CACHE", "").strip()
    if rc.env_is_off(directory):
        return None

    def version(dist: str) -> str | None:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            return None

    env = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith("FR_") and not MEGA_CACHE_KEY_IGNORED.fullmatch(k)
    }
    if "FR_ARGS" in env:
        env["FR_ARGS"] = " ".join(
            MEGA_CACHE_KEY_IGNORED_ARGS.sub("", env["FR_ARGS"]).split()
        )
    if "FR_LEAN_EXTRA_ROWS" in env:
        env["FR_LEAN_EXTRA_ROWS"] = _extra_rows_without_shares(
            env["FR_LEAN_EXTRA_ROWS"]
        )
    parts = {
        "torch": torch.__version__,
        "triton": version("triton"),
        "flash_attn_3": version("flash_attn_3"),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "code": source_digest(
            [Path(olmoearth_pretrain.__file__).parent, Path(__file__).resolve().parent]
        ),
        "env": env,
    }
    blob = json.dumps(parts, sort_keys=True)
    key = hashlib.sha256(blob.encode()).hexdigest()[:24]
    sidecar = Path(directory) / f"{key}.json"
    if not sidecar.exists():
        try:
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_text(json.dumps(parts, indent=1, sort_keys=True))
        except OSError:
            pass  # only a description of the key
    return str(Path(directory) / f"{key}.tar")


def build_train_module_config(
    common: CommonComponents,
    batch_size: int,
    lr: float,
    warmup: int,
    optimizer: str = "adamw",
    schedule: str = "cos",
    num_views: int = 1,
    view_contrast: str = "instance",
) -> LeanLatentMIMTrainModuleConfig:
    """v1.3's train module (losses, AdamW, clipping, bf16) as the lean module.

    ``batch_size`` samples per microbatch (one per step unless ``FR_LEAN_ACCUM``; see
    :func:`build_dataloader_config`), per-block compile, wall-clock cosine to 0; no cast-once
    (the autocast casts run inside the CUDA graph). ``optimizer="muon"`` and
    ``schedule="wsd"`` select the opt-in options (``recipe_common.optim_config``,
    ``recipe_common.time_budget_scheduler``; FR_OPTIM / FR_SCHEDULE override them).
    ``num_views`` / ``view_contrast``: the recipe's two-view defaults (see
    :func:`view_settings`; environment overrides).
    """
    rc.warn_removed_options()
    base = v13.build_train_module_config(common)
    fields = {
        name: getattr(base, name)
        for name in LatentMIMTrainModuleConfig.__dataclass_fields__
        if not name.startswith("_")
    }
    fields.update(
        rank_microbatch_size=batch_size,
        cast_linear_weights_once=False,
        compile_model=True,
        compile_model_forward=False,
        scheduler=rc.time_budget_scheduler(warmup, alpha_f=0.0, schedule=schedule),
    )
    config = LeanLatentMIMTrainModuleConfig(
        **fields,
        compile_static_forward=_env_flag("FR_LEAN_STATIC", False),
        skip_unused_tokens=_env_flag("FR_LEAN_SKIP_UNUSED", False),
        supervision_direct=_env_flag("FR_LEAN_SUP_DIRECT", False),
        flash_varlen_attention=_env_flag("FR_LEAN_FLASH_VARLEN", False),
        graph_owned_grads=_env_flag("FR_LEAN_GRAPH_GRADS", False),
        async_input_copy=_env_flag("FR_LEAN_ASYNC_H2D", False),
        glue_rewrites=_env_flag("FR_LEAN_GLUE", False),
        compile_glue=_env_flag("FR_LEAN_COMPILE_GLUE", False),
        fa3_attention=_env_flag("FR_LEAN_FA3", False),
        block_compile_mode=os.environ.get("FR_BLOCK_COMPILE") or None,
        compile_pooler=_env_flag("FR_LEAN_COMPILE_POOLER", False),
        fast_resize=_env_flag("FR_LEAN_FAST_RESIZE", False),
        aot_cache_custom_autograd=_env_flag("FR_AOT_CACHE_CUSTOM_AUTOGRAD", False),
        aot_cache_symbolic_views=_env_flag("FR_AOT_CACHE_SYMBOLIC_VIEWS", False),
        reuse_coordesc_configs=_env_flag("FR_CDT_CACHE", False),
        mega_cache=mega_cache_path(),
        mega_cache_local_dir=os.environ.get("FR_MEGA_CACHE_LOCAL") or None,
        residual_bf16=_env_flag("FR_BF16_RESIDUAL", False),
        s2_only_prob=float(os.environ.get("FR_LEAN_S2ONLY_P") or 0.0),
        time_block=int(os.environ.get("FR_LEAN_TIME_BLOCK") or 0),
        target_s1_multilook=int(os.environ.get("FR_TARGET_S1_MULTILOOK") or 1),
        drop_cloudy_targets=cloudy_targets_setting(),
        **decode_unused_settings(),
        **view_settings(num_views, view_contrast),
        **pheno_settings(),
        **osm_landuse_settings(),
        **envctx_settings(),
        **eucrop_settings(),
        sup_mask_near_eval=sup_mask_spec(),
        label_heads=rc.labelhead_configs() or None,
    )
    config.optim_config.lr = lr
    config.optim_config = rc.optim_config(config.optim_config, optimizer)
    threshold = same_month_fn_threshold()
    if threshold is not None:
        loss = dict(config.loss_config.loss_config)
        if loss.get("type") != "modality_patch_discrimination_masked_negatives_vec":
            raise ValueError(
                f"FR_PD_SAME_MONTH_FN needs the vectorized masked-negatives patch "
                f"discrimination loss, not {loss.get('type')!r}"
            )
        loss["same_month_threshold"] = threshold
        config.loss_config = LossConfig(loss_config=loss)
    return config


def pheno_settings() -> dict[str, Any]:
    """The train module's phenology-target fields from ``FR_PHENO_*``."""
    on = rc.pheno_target_on()
    return dict(
        pheno_target=on,
        pheno_weight=float(os.environ.get("FR_PHENO_W") or 0.3),
        pheno_stats=(os.environ.get("FR_PHENO_STATS") or rc.PHENO_STATS)
        if on
        else None,
        pheno_cloud=os.environ.get("FR_PHENO_CLOUD") or "cloud_snow",
        pheno_min_months=int(os.environ.get("FR_PHENO_MIN_MONTHS") or 6),
    )


def osm_landuse_settings() -> dict[str, Any]:
    """The train module's OSM land-use fields from ``FR_OSM_LANDUSE*``."""
    on = rc.osm_landuse_on()
    weight = os.environ.get("FR_OSM_LANDUSE_W", "").strip()
    return dict(
        osm_landuse=on,
        osm_landuse_weight=float(weight) if weight else OSM_LANDUSE_WEIGHT,
        osm_landuse_classes=rc.osm_landuse_classes() if on else None,
        osm_landuse_neg=os.environ.get("FR_OSM_LANDUSE_NEG", "").strip() or "all",
    )


def envctx_settings() -> dict[str, Any]:
    """The train module's climate-context fields from ``FR_ENVCTX*``."""
    on = rc.envctx_on()
    weight = os.environ.get("FR_ENVCTX_W", "").strip()
    beta = os.environ.get("FR_ENVCTX_BETA", "").strip()
    return dict(
        envctx=on,
        envctx_weight=float(weight) if weight else 0.1,
        envctx_koppen_weight=rc.envctx_koppen_weight() if on else 0.0,
        envctx_beta=float(beta) if beta else 1.0,
    )


def eucrop_settings() -> dict[str, Any]:
    """The train module's EuroCrops fields from ``FR_EUCROP*``."""
    on = rc.eucrop_on()
    stats = os.environ.get("FR_EUCROP_STATS", "").strip() or None
    if on and stats is None:
        spec = extra_rows_spec()
        if spec:
            # The first extra-rows set with the layer (FR_LABELHEADS mixes sets that
            # lack it), else the first set.
            firsts = [os.path.normpath(paths[0]) + "_eucrop" for _, paths, _ in spec]
            first = next((d for d in firsts if os.path.isdir(d)), firsts[0])
            stats = os.path.join(first, "stats", "eucrop_px.npz")
    cap = os.environ.get("FR_EUCROP_CB_CAP", "").strip()
    return dict(
        eucrop=on,
        eucrop_weight=float(os.environ.get("FR_EUCROP_W") or 0.1),
        eucrop_coarse_weight=float(os.environ.get("FR_EUCROP_COARSE_W") or 0.05),
        eucrop_stats=stats if on else None,
        eucrop_class_balance=float(os.environ.get("FR_EUCROP_CB") or 0.5),
        eucrop_class_balance_cap=(
            None if cap.lower() in ("none", "off") else float(cap or 10.0)
        ),
    )


def same_month_fn_threshold() -> float | None:
    """``FR_PD_SAME_MONTH_FN``: the same-month false-negative cosine (unset/0/off: None)."""
    value = os.environ.get("FR_PD_SAME_MONTH_FN", "").strip()
    if rc.env_is_off(value):
        return None
    threshold = float(value)
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"FR_PD_SAME_MONTH_FN must be in (0, 1], got {value!r}")
    return threshold


def build_trainer_config(
    common: CommonComponents, module_path: str, ema: str | None = None
):
    """The fast-recipe trainer (budget, evals off, final checkpoint) for the lean path.

    The W&B callback's dataset lat/lon plot reads the v1.3 loader's dataset; the lean
    source has no lat/lon index loaded, so the upload is off. ``ema``: the weight EMA
    (``recipe_common.weight_ema_callback``; FR_EMA overrides it).
    """
    config = rc.apply_fast_trainer(v13.build_trainer_config(common), module_path, ema)
    config.callbacks["wandb"].upload_dataset_distribution_pre_train = False
    return config
