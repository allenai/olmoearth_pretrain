r"""Prepare and materialize layers on the *_year_aligned eval datasets.

One driver for every rslearn prepare/materialize pass the year-aligned datasets
need, selected with ``--layer_set``:

- ``monthly``    -- the 24 ``sentinel2_l2a_moNN`` / ``sentinel1_moNN`` layers
  that ``reanchor_year_aligned_dataset.py apply`` writes into config.json. No
  apply step here; a dataset that has not been re-anchored reads BLOCKED.
- ``landsat``    -- twelve ``landsat_moNN`` layers (input parity with AEF,
  which ingests Landsat). ``apply`` copies them from the pretraining config
  (config_landsat.json, the exact config pretraining materialized Landsat
  with), offsets rewritten to tile the calendar year (0d..330d, the same
  rewrite reanchor applies to S2/S1).
- ``tessera_v2`` -- the year-of-scenes fetch layers our own TESSERA v2
  inference reads (olmoearth_pretrain/evals/datasets/tessera_v2_export.py).
  ``apply`` writes ``<ds>/config_tessera_v2_fetch.json`` and mirrors every
  eval window into the ``<base>_tessera_v2`` fetch group on that window's own
  calendar year; check the year histogram create_windows logs against the
  label years before launching the fetch. The fetch layers never enter the
  dataset's own config.json, so its hash -- and every registered eval -- is
  untouched until the wire step deliberately changes model.yaml and the
  registry. After materialize come two stages this script does NOT run; it
  prints their commands instead:

    infer  needs this repo's environment plus one GPU (I/O bound: ~50 min per
           2.5k windows on an L40, so budget ~15 h for us_trees). It reads
           scenes from the staging tree and writes the layer + manifest into
           the registered eval tree. The student is pinned to **large**: every
           dataset must match pastis/africa/ethiopia or the numbers are not
           one Tessera column.
    wire   register_embedding_products.py, which refuses a manifest with any
           ``num_windows_failed``; a nonzero count usually means scenes that
           404 permanently at the source, which is what
           ``infer --allow_unmaterialized_s1`` is for (S1 only, recorded in
           the manifest).

  Scale: the six later datasets total ~120k+ eval windows against ~5.1k for
  africa+ethiopia, whose fetch was ~15 GB in ~3M small files and ~12 h of
  materialize on 4 jobs -- expect ~25x that. The fetch groups are disposable:
  delete ``<stage>/<ds>/windows/<base>_tessera_v2`` once inference has written
  the manifest, or the inode bill stays forever.

Commands (all per dataset, ``--only`` to restrict to one):

- ``plan``   -- report config state, window readiness, materialize progress
  and the next stage. Read-only; re-run any time to watch progress.
- ``apply``  -- the weka-side setup above (always executes).
- ``launch`` -- submit one Beaker job per dataset for the detected stage
  (prepare, then materialize once sampled windows read prepared). Dry run
  unless ``--go``. ``--stage`` forces a stage, which is how to re-run prepare
  after sparse failures the readiness sample cannot see.
- ``run``    -- apply (gated by ``--go`` too) then launch. Re-running
  ``run --go`` advances each dataset through its stages.

Usage, from the helios repo root on a weka-mounted machine::

    python scripts/archived/year_aligned_evals/setup_year_aligned_layers.py plan --layer_set landsat
    python scripts/archived/year_aligned_evals/setup_year_aligned_layers.py run --layer_set landsat \
        --hosts jupiter-cs-aus-134.reviz.ai2.in,jupiter-cs-aus-137.reviz.ai2.in --go
    python scripts/archived/year_aligned_evals/setup_year_aligned_layers.py run --layer_set tessera_v2 \
        --only us_trees --jobs_per_dataset 4 --hosts ... --go

Beaker jobs. Submitted with beaker-py from this repo's environment (Beaker
auth via BEAKER_TOKEN or ~/.beaker/config.yml), named
``<layer set>-<stage>-<dataset>-<suffix>``, and host-pinned so they reserve no
GPU (neither prepare nor materialize touches one). Each job is scoped to its
own layers (``--enabled-layers``, or the standalone fetch ``--config``) and
window groups (``--group``), so existing imagery layers are never rescanned
and their rasters stay byte-identical to what published numbers were
measured on. The scoping matters: pastis_year_aligned's config.json carries
the ``*_all`` fetch layers (max_matches 150/100), and the tessera_v2 fetch
groups hold tens of thousands of windows an imagery job must not touch.
Landsat jobs get AWS credentials from the workspace secrets
AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (the usgs-landsat bucket is
requester-pays).

prepare and materialize are bound by different resources, so they get
different defaults. prepare is bound by the Planetary Computer STAC API,
whose rate limit is per ACCOUNT: hosts divide it rather than multiply it, and
these jobs carry no PC subscription key, so they query at the anonymous tier.
rslearn's retry sleeps ``backoff * (attempt + 1) * random(1..2)``, so a 60 s
backoff parks a worker for minutes on its first routine 403 and collapses
parallelism (measured: us_trees went 0.25 -> ~2 windows/s on dropping it to
2). Hence 16 workers / 2 s backoff, and one job per dataset: fan out across
datasets, never by stacking jobs on one. materialize downloads and writes
pixels, so it scales with workers until network or weka saturates: 64 workers
/ 60 s backoff, and ``--jobs_per_dataset`` stacks cooperating jobs (rslearn
shuffles each job's window order, so they mostly avoid each other and skip
completed windows cheaply). ``--ignore-errors`` means a job's exit code is not
the completion signal; ``plan`` and a re-run reporting nothing left to do are.

After a ``landsat`` materialize completes:

1. ``python scripts/tools/backfill_eval_registry_provenance.py`` and commit
   registry.json: the registry pins config.json by sha256
   (``verify_config_json_hash``), so every eval on an edited dataset FAILS
   LOUDLY until the new hash is recorded.
2. Regenerate the packaged model.yaml (build_year_aligned_eval_configs.py
   adds the optional ``landsat`` input) and commit it.

The Landsat eval tasks (``*_ws16_ps1_sentinel1_sentinel2_landsat`` and their
``_knn`` twins in all_evals.py) read that layer, but the landsat input stays
``required: false`` (a required input would shrink the evaluated window set
for every model and detach the published numbers). Windows with Landsat
coverage gaps therefore simply lack the input, so measure per-dataset
completeness before reading those tasks' numbers as Landsat-informed. The
config.json edits change its hash, which invalidates ``.rslearn_dataset_index``
on their own -- no manual index deletion needed.
"""

import argparse
import json
import logging
import random
import sys
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rslearn.dataset import Dataset
from rslearn.dataset.window import Window
from upath import UPath

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.evals.datasets.tessera_v2_export import (
    FETCH_CONFIG_NAME,
    FETCH_LAYERS,
    YEAR_ALIGNED_DATASETS,
    create_windows,
    resolve_spec,
    write_fetch_config,
)
from olmoearth_pretrain.evals.studio_ingest.registry import Registry

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = REPO_ROOT / "data" / "rslearn_dataset_configs"

MONTHS = 12
S2_LAYERS = [f"sentinel2_l2a_mo{i:02d}" for i in range(1, MONTHS + 1)]
S1_LAYERS = [f"sentinel1_mo{i:02d}" for i in range(1, MONTHS + 1)]
LANDSAT_LAYERS = [f"landsat_mo{i:02d}" for i in range(1, MONTHS + 1)]

DEFAULT_STAGE_ROOT = "/weka/dfive-default/rslearn-eai/datasets/olmoearth_evals"
DEFAULT_EVAL_ROOT = "/weka/dfive-default/olmoearth/eval_datasets"
DEFAULT_IMAGE = "favyen/rslpomp20260727a"
DEFAULT_CHECKPOINT = (
    "/weka/dfive-default/helios/models/tessera_v2/ckpt/student_large.pt"
)
# pastis/africa/ethiopia were run with the large student; every further
# dataset must match or the eight are not one Tessera column.
TESSERA_MODEL_SIZE = "large"
TESSERA_MANIFEST_NAME = "embedding_materializer_manifest_tessera_v2.json"

# Beaker submission settings (mirroring rslp's data-materialization launcher).
BEAKER_WORKSPACE = "ai2/earth-systems"
BEAKER_BUDGET = "ai2/atec-olmoearth"
WEKA_BUCKET = "dfive-default"
AWS_SECRET_NAMES = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")

# tessera_v2_export.py adds a `<base>_tessera_v2` fetch group beside the eval
# windows. Those windows have no monthly layers and are not part of any eval,
# so imagery layer sets exclude them from window listings and scope every job
# to the surviving groups.
FETCH_GROUP_SUFFIX = "_tessera_v2"

# The eight supplemental datasets plus pastis, in the order plan prints them.
IMAGERY_DATASETS = tuple(
    f"{name}_year_aligned" for name in (*YEAR_ALIGNED_DATASETS, "pastis")
)

LAUNCH_STAGES = ("prepare", "materialize")


@dataclass
class Status:
    """One dataset's state under a layer set, as plan prints it."""

    # blocked | apply | prepare | materialize, and for tessera_v2 also
    # infer | wire | done (printed, never launched).
    stage: str
    summary: str
    # Layer-set-specific state that apply/scope/next_steps read back.
    detail: Any = None


class LayerSet:
    """What differs between layer sets; the driver in main() is shared."""

    name: str
    datasets: tuple[str, ...]
    secrets: tuple[str, ...] = ()
    plan_footer: str = ""

    def status(self, name: str, stage_path: UPath, args: argparse.Namespace) -> Status:
        """Inspect one dataset (read-only)."""
        raise NotImplementedError

    def apply(self, name: str, stage_path: UPath, status: Status) -> None:
        """Do the weka-side setup this layer set needs before prepare."""
        raise NotImplementedError

    def apply_preview(self, status: Status) -> str:
        """What apply would do, for a dry run."""
        raise NotImplementedError

    def scope(self, name: str, stage_path: UPath, status: Status) -> list[str]:
        """Rslearn flags restricting a job to this layer set's layers/windows."""
        raise NotImplementedError

    def next_steps(
        self, name: str, status: Status, stage_path: UPath, args: argparse.Namespace
    ) -> None:
        """Print manual commands for stages this script does not launch."""


# ---------------------------------------------------------------------------
# monthly / landsat: imagery layers in the dataset's own config.json
# ---------------------------------------------------------------------------


def build_landsat_layers() -> dict[str, dict]:
    """Load the pretraining Landsat monthlies, re-offset to tile Jan 1 -> Dec 27.

    Same rewrite reanchor_year_aligned_dataset.build_monthly_layers applies to
    S2/S1: the pretraining offsets are centred on the window start
    (-180d..+150d); the year-aligned windows are (Jan 1 Y, Jan 1 Y+1), so the
    layers are moved to 0d..330d. Everything else (aws_landsat data source,
    band sets, sort_by cloud_cover) is the config pretraining materialized
    Landsat with, verbatim.
    """
    config = json.loads((CONFIG_ROOT / "config_landsat.json").read_text())
    layers: dict[str, dict] = {}
    for name in LANDSAT_LAYERS:
        layer = json.loads(json.dumps(config["layers"][name]))
        month = int(name[-2:])
        layer["data_source"]["time_offset"] = f"{(month - 1) * 30}d"
        layer["data_source"]["duration"] = "30d"
        layers[name] = layer
    return layers


@dataclass
class ImageryDetail:
    """Imagery layer-set state carried from status() to apply()/scope()."""

    config: dict
    groups: list[str]
    added: list[str]


class ImageryLayerSet(LayerSet):
    """Monthly layers written into config.json and fetched per eval window."""

    datasets = IMAGERY_DATASETS
    plan_footer = (
        "`launch --go` submits prepare or materialize per readiness; "
        "re-run plan until materialize progress stops moving."
    )

    def __init__(
        self,
        name: str,
        layers: list[str],
        required: list[str],
        generate: Callable[[], dict[str, dict]] | None = None,
        secrets: tuple[str, ...] = (),
    ) -> None:
        """Initialize an imagery layer set.

        Args:
            name: layer set name (also the Beaker job prefix).
            layers: the layers jobs prepare/materialize.
            required: layers config.json must already carry (i.e. the dataset
                was re-anchored); missing any blocks the dataset.
            generate: builds the layers apply adds to config.json, or None if
                this layer set adds none.
            secrets: workspace secrets injected into every job.
        """
        self.name = name
        self.layers = layers
        self.required = required
        self.generate = generate
        self.secrets = secrets

    def config_with_layers(self, config: dict) -> tuple[dict, list[str], list[str]]:
        """Return (updated config, layers to add, layers already present).

        Raises:
            ValueError: if the dataset lacks a required layer (not a
                re-anchored year-aligned export) or an existing layer differs
                from what would be generated (manual edit -- resolve before
                re-running).
        """
        layers = config.get("layers", {})
        missing = [name for name in self.required if name not in layers]
        if missing:
            raise ValueError(
                f"dataset lacks monthly layers ({missing[:3]}...); "
                "run reanchor_year_aligned_dataset.py apply first"
            )
        if self.generate is None:
            return config, [], [name for name in self.layers if name in layers]

        updated = json.loads(json.dumps(config))
        added: list[str] = []
        present: list[str] = []
        for name, generated in self.generate().items():
            if name in layers:
                if layers[name] != generated:
                    raise ValueError(
                        f"existing layer {name} differs from the generated "
                        "config; resolve the difference before re-running"
                    )
                present.append(name)
                continue
            updated["layers"][name] = generated
            added.append(name)
        return updated, added, present

    def window_state(self, window: Window) -> str:
        """Has Beaker prepare written this window's layer-data entries?"""
        layer_datas = window.load_layer_datas()
        have = sum(1 for name in self.layers if name in layer_datas)
        if have == len(self.layers):
            return "prepared"
        return "partially prepared" if have else "needs prepare"

    def status(self, name: str, stage_path: UPath, args: argparse.Namespace) -> Status:
        """Config state, sampled window readiness and materialize progress."""
        config = json.loads((stage_path / "config.json").read_text())
        try:
            updated, added, present = self.config_with_layers(config)
        except ValueError as e:
            return Status("blocked", f"BLOCKED -- {e}")

        windows = Dataset(stage_path).storage.get_windows(workers=args.list_workers)
        windows = [w for w in windows if not w.group.endswith(FETCH_GROUP_SUFFIX)]
        if not windows:
            return Status("blocked", "BLOCKED -- no eval windows")
        random.seed(0)
        sampled = random.sample(windows, min(args.sample, len(windows)))
        states = Counter(self.window_state(w) for w in sampled)
        # Months whose period matched no scene never get a completed marker,
        # so mature datasets legitimately top out below 100% -- markedly so
        # for Landsat's 16-day revisit.
        done = sum(
            1 for w in sampled for layer in self.layers if w.is_layer_completed(layer)
        )
        if added:
            stage = "apply"
        elif states["needs prepare"] + states["partially prepared"]:
            stage = "prepare"
        else:
            stage = "materialize"
        summary = (
            f"windows: {len(windows)} ({len(sampled)} sampled)"
            f" | config: {len(present)} present, {len(added)} to add"
            f" | readiness: {dict(states)}"
            f" | materialized: {done}/{len(sampled) * len(self.layers)}"
            " sampled layer-windows"
        )
        groups = sorted({w.group for w in windows})
        return Status(stage, summary, ImageryDetail(updated, groups, added))

    def apply(self, name: str, stage_path: UPath, status: Status) -> None:
        """Write the generated layers into the dataset's config.json."""
        detail: ImageryDetail = status.detail
        logger.info(f"  config.json: +{len(detail.added)} layers")
        if detail.added:
            with (stage_path / "config.json").open("w") as f:
                json.dump(detail.config, f, indent=2)

    def apply_preview(self, status: Status) -> str:
        """What apply would do, for a dry run."""
        return f"would add {len(status.detail.added)} config layers"

    def scope(self, name: str, stage_path: UPath, status: Status) -> list[str]:
        """Only this set's layers, only the eval window groups."""
        return [
            "--enabled-layers",
            ",".join(self.layers),
            "--group",
            *status.detail.groups,
        ]


# ---------------------------------------------------------------------------
# tessera_v2: fetch layers in a standalone config, own window group
# ---------------------------------------------------------------------------


@dataclass
class TesseraDetail:
    """Everything the tessera_v2 stages need to know about one dataset."""

    has_fetch_config: bool
    num_eval: int
    num_fetch: int
    # Over the sampled fetch windows:
    num_sampled: int
    num_unprepared: int  # windows missing any of the three fetch layers
    num_item_groups: int  # prepared scenes (item groups) across the sample
    num_completed: int  # materialized scenes across the sample
    manifest: dict[str, Any] | None  # from the registered eval tree
    wired: bool  # registry entry lists tessera_v2 under embedding_products

    @property
    def materialized_fraction(self) -> float:
        """Materialized share of the sampled prepared scenes."""
        return (
            self.num_completed / self.num_item_groups if self.num_item_groups else 0.0
        )


class TesseraLayerSet(LayerSet):
    """Year-of-scenes fetch for our own TESSERA v2 inference."""

    name = "tesserav2"
    datasets = tuple(f"{name}_year_aligned" for name in YEAR_ALIGNED_DATASETS)
    plan_footer = (
        "`apply` writes fetch configs/windows, `launch --go` submits Beaker "
        "prepare/materialize jobs per readiness; infer (GPU) and wire (repo) "
        "stay manual -- their commands are printed when a dataset reaches them."
    )

    def read_detail(
        self, name: str, stage_path: UPath, args: argparse.Namespace
    ) -> TesseraDetail:
        """Inspect one dataset's staging + eval trees (read-only)."""
        spec = resolve_spec(name)
        windows = Dataset(stage_path).storage.get_windows(workers=args.list_workers)
        eval_windows = [w for w in windows if w.group != spec.fetch_group]
        fetch_windows = [w for w in windows if w.group == spec.fetch_group]

        random.seed(0)
        sampled = random.sample(fetch_windows, min(args.sample, len(fetch_windows)))
        unprepared = item_groups = completed = 0
        for window in sampled:
            layer_datas = window.load_layer_datas()
            if any(layer not in layer_datas for layer in FETCH_LAYERS):
                unprepared += 1
                continue
            item_groups += sum(
                len(layer_datas[layer].serialized_item_groups) for layer in FETCH_LAYERS
            )
            completed += sum(
                1
                for layer, _ in window.list_completed_layers()
                if layer in FETCH_LAYERS
            )

        manifest_path = UPath(args.eval_root) / name / TESSERA_MANIFEST_NAME
        manifest = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        )
        registry = Registry.load()
        wired = (
            name in registry
            and Modality.TESSERA_V2.name in registry.get(name).embedding_products
        )
        return TesseraDetail(
            has_fetch_config=(stage_path / FETCH_CONFIG_NAME).exists(),
            num_eval=len(eval_windows),
            num_fetch=len(fetch_windows),
            num_sampled=len(sampled),
            num_unprepared=unprepared,
            num_item_groups=item_groups,
            num_completed=completed,
            manifest=manifest,
            wired=wired,
        )

    @staticmethod
    def next_stage(detail: TesseraDetail, materialize_done_fraction: float) -> str:
        """Which stage the dataset needs next.

        The materialize threshold is a sampled fraction, not equality: scenes
        that 404 permanently at the source never materialize (africa lost 3
        windows' ascending S1 that way), and months of progress should not
        hide behind them. ``infer`` is strict about unmaterialized-but-prepared
        layers anyway, so declaring materialize done a touch early fails loudly
        there, not silently.
        """
        if not detail.has_fetch_config or detail.num_fetch < detail.num_eval:
            return "apply"
        if detail.num_unprepared:
            return "prepare"
        if detail.materialized_fraction < materialize_done_fraction:
            return "materialize"
        manifest = detail.manifest
        if manifest is None:
            return "infer"
        have = (
            manifest["num_windows_written"] + manifest["num_windows_skipped_existing"]
        )
        if have < detail.num_eval or manifest["num_windows_failed"]:
            return "infer"
        return "done" if detail.wired else "wire"

    def status(self, name: str, stage_path: UPath, args: argparse.Namespace) -> Status:
        """Fetch-group readiness, materialize progress, manifest and wiring."""
        detail = self.read_detail(name, stage_path, args)
        manifest = detail.manifest
        summary = (
            f"eval windows: {detail.num_eval} | fetch windows: {detail.num_fetch}"
            f" | unprepared: {detail.num_unprepared}/{detail.num_sampled} sampled"
            f" | materialized: {detail.num_completed}/{detail.num_item_groups}"
            " sampled scenes | manifest: "
            + (
                "none"
                if manifest is None
                else (
                    f"{manifest['num_windows_written']} written / "
                    f"{manifest['num_windows_skipped_existing']} skipped / "
                    f"{manifest['num_windows_failed']} failed"
                )
            )
            + f" | wired: {detail.wired}"
        )
        stage = self.next_stage(detail, args.materialize_done_fraction)
        return Status(stage, summary, detail)

    def apply(self, name: str, stage_path: UPath, status: Status) -> None:
        """Write the fetch config and mirror the eval windows into the fetch group.

        Both halves are idempotent: the config is regenerated deterministically
        from the dataset's own config.json + the shared layer file, and
        create_windows rewrites each fetch window's metadata from its eval
        sibling (same grid, same per-window year) without touching items.json.
        """
        detail: TesseraDetail = status.detail
        if not detail.has_fetch_config:
            write_fetch_config(str(stage_path))
        else:
            logger.info(f"  {FETCH_CONFIG_NAME} already present")
        if detail.num_fetch < detail.num_eval:
            # Logs the year histogram -- eyeball it against the label years.
            create_windows(str(stage_path), resolve_spec(name))
        else:
            logger.info(f"  fetch group complete ({detail.num_fetch} windows)")

    def apply_preview(self, status: Status) -> str:
        """What apply would do, for a dry run."""
        detail: TesseraDetail = status.detail
        return (
            "would write the fetch config and create "
            f"{detail.num_eval - detail.num_fetch} fetch windows"
        )

    def scope(self, name: str, stage_path: UPath, status: Status) -> list[str]:
        """The standalone fetch config and the fetch group only.

        The --config file carries ONLY the three *_all layers, so the
        dataset's own monthly layers cannot be rescanned; --group keeps the job
        off the ~10-45k eval windows, for which a year-of-scenes fetch would
        be ruinous.
        """
        return [
            "--config",
            str(stage_path / FETCH_CONFIG_NAME),
            "--group",
            resolve_spec(name).fetch_group,
        ]

    def next_steps(
        self, name: str, status: Status, stage_path: UPath, args: argparse.Namespace
    ) -> None:
        """Print the manual command(s) for the infer/wire/done stages.

        infer needs a GPU + this repo; wire edits the repo and registry --
        neither belongs in a fire-and-forget Beaker job.
        """
        detail: TesseraDetail = status.detail
        manifest = detail.manifest
        if status.stage == "infer":
            failed = manifest["num_windows_failed"] if manifest else None
            note = f" (retrying {failed} failed windows)" if failed else ""
            eval_path = UPath(args.eval_root) / name
            print(
                f"  next (GPU session){note}:\n"
                "    python -m olmoearth_pretrain.evals.datasets.tessera_v2_export "
                f"infer --ds_path {stage_path} --eval_ds_path {eval_path} "
                f"--dataset {name} --checkpoint_path {args.checkpoint} "
                f"--model_size {TESSERA_MODEL_SIZE}"
            )
        elif status.stage == "wire":
            print("  next (repo side, then commit registry.json + model.yaml and")
            print("  re-sync the weka model.yaml copy):")
            if not manifest or manifest["num_windows_failed"]:
                failed = manifest["num_windows_failed"] if manifest else "?"
                print(
                    f"    # {failed} windows failed -- retry `infer` first "
                    "(existing layers are skipped); registration refuses a "
                    "bake with failures"
                )
            print(
                "    python scripts/tools/register_embedding_products.py "
                f"--datasets {name} --products tessera_v2"
            )
        elif status.stage == "done":
            print(
                f"  fetch group is disposable now: {stage_path}/windows/"
                f"{resolve_spec(name).fetch_group} (millions of small files)"
            )


LAYER_SETS: dict[str, LayerSet] = {
    "monthly": ImageryLayerSet(
        "monthly", layers=S2_LAYERS + S1_LAYERS, required=S2_LAYERS + S1_LAYERS
    ),
    "landsat": ImageryLayerSet(
        "landsat",
        layers=LANDSAT_LAYERS,
        required=S2_LAYERS,
        generate=build_landsat_layers,
        secrets=AWS_SECRET_NAMES,
    ),
    "tessera_v2": TesseraLayerSet(),
}


# ---------------------------------------------------------------------------
# Beaker jobs (shared)
# ---------------------------------------------------------------------------


def job_command(
    stage_path: UPath, stage: str, scope: list[str], args: argparse.Namespace
) -> list[str]:
    """The rslearn command a Beaker job runs (defaults: see module docstring)."""
    if stage == "prepare":
        workers, backoff = args.prepare_workers, args.prepare_retry_backoff
    else:
        workers, backoff = args.workers, args.retry_backoff
    return [
        "rslearn",
        "dataset",
        stage,
        "--root",
        str(stage_path),
        *scope,
        "--workers",
        str(workers),
        "--no-use-initial-job",
        "--retry-max-attempts",
        str(args.retry_attempts),
        "--retry-backoff-seconds",
        str(backoff),
        "--ignore-errors",
    ]


def get_beaker_client() -> Any:
    """Create the Beaker client (lazy import so plan/apply need no beaker)."""
    from beaker import Beaker

    return Beaker.from_env(default_workspace=BEAKER_WORKSPACE)


def launch_job(
    beaker_client: Any,
    job_name: str,
    command: list[str],
    secrets: tuple[str, ...],
    host: str,
    args: argparse.Namespace,
) -> bool:
    """Submit (or print) one host-pinned Beaker job. Pinned jobs hold no GPU."""
    if not args.go:
        print(f"\n  would submit {job_name} on {host}:\n    {' '.join(command)}")
        return True

    from beaker import Constraints, DataMount, DataSource, EnvVar, ExperimentSpec

    spec = ExperimentSpec.new(
        budget=BEAKER_BUDGET,
        task_name=job_name,
        beaker_image=args.image,
        priority=args.priority,
        command=command,
        env_vars=[EnvVar(name=secret, secret=secret) for secret in secrets] or None,
        datasets=[
            DataMount(
                source=DataSource(weka=WEKA_BUCKET),
                mount_path=f"/weka/{WEKA_BUCKET}",
            )
        ],
        constraints=Constraints(hostname=[host]),
        preemptible=True,
    )
    logger.info(f"  submitting {job_name} on {host}")
    try:
        beaker_client.experiment.create(job_name, spec)
    except Exception:
        logger.exception(f"  FAILED to submit {job_name}")
        return False
    return True


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    """CLI entry point."""
    # Log to stdout so logger and print() lines interleave in order.
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout
    )
    # rslearn logs one INFO line per items.json save -- 162k lines across the
    # eval datasets; this script's own progress lines cover it.
    logging.getLogger("rslearn.dataset.storage.file").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["plan", "apply", "launch", "run"])
    parser.add_argument("--layer_set", required=True, choices=sorted(LAYER_SETS))
    parser.add_argument("--only", default=None, help="One dataset (base or full name).")
    parser.add_argument("--stage_root", default=DEFAULT_STAGE_ROOT)
    parser.add_argument(
        "--eval_root",
        default=DEFAULT_EVAL_ROOT,
        help="Registered (ingested) tree; tessera_v2 writes its layer and "
        "manifest there.",
    )
    parser.add_argument(
        "--checkpoint", default=DEFAULT_CHECKPOINT, help="tessera_v2 student."
    )
    parser.add_argument(
        "--sample", type=int, default=200, help="Readiness sample size."
    )
    parser.add_argument(
        "--materialize_done_fraction",
        type=float,
        default=0.999,
        help="tessera_v2: sampled scene fraction above which materialize "
        "counts as done (exact completion is unreachable when source scenes "
        "404 permanently).",
    )
    parser.add_argument("--list_workers", type=int, default=16)
    parser.add_argument("--hosts", default=None, help="Comma-separated Beaker hosts.")
    parser.add_argument(
        "--jobs_per_dataset",
        type=int,
        default=1,
        help="Cooperating MATERIALIZE jobs per dataset, rotated across hosts. "
        "prepare always gets one job: it is bound by per-account rate "
        "limits, not workers.",
    )
    parser.add_argument(
        "--stage",
        default=None,
        choices=LAUNCH_STAGES,
        help="Force this launch stage instead of the detected one. Needed to "
        "re-run prepare after sparse failures: a few hundred failed windows "
        "out of tens of thousands is invisible to the readiness sample, so "
        "detection would advance to materialize with the gaps still open. "
        "A re-run only re-queries window-layers with no items yet.",
    )
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument(
        "--priority",
        default="high",
        choices=["low", "normal", "high", "immediate", "urgent"],
    )
    parser.add_argument("--workers", type=int, default=64, help="Materialize workers.")
    parser.add_argument("--retry_backoff", type=int, default=60)
    parser.add_argument("--prepare_workers", type=int, default=16)
    parser.add_argument("--prepare_retry_backoff", type=int, default=2)
    parser.add_argument("--retry_attempts", type=int, default=12)
    parser.add_argument(
        "--go",
        action="store_true",
        help="Actually write changes and submit Beaker jobs; without it "
        "launch/run are dry runs.",
    )
    args = parser.parse_args()
    layer_set = LAYER_SETS[args.layer_set]

    names = list(layer_set.datasets)
    if args.only is not None:
        names = [n for n in names if n in (args.only, f"{args.only}_year_aligned")]
        if not names:
            parser.error(
                f"--only {args.only!r} matches none of {list(layer_set.datasets)}"
            )

    do_apply = args.command in ("apply", "run")
    do_launch = args.command in ("launch", "run")

    hosts = [h for h in (args.hosts or "").replace(",", " ").split() if h]
    beaker_client = None
    if do_launch:
        if not hosts:
            parser.error("launch needs --hosts")
        if not args.go:
            logger.info(
                "DRY RUN -- pass --go to actually write changes and submit "
                "Beaker jobs. Nothing is modified or launched without it."
            )
        else:
            beaker_client = get_beaker_client()

    failures = 0
    launched = 0
    for name in names:
        stage_path = UPath(args.stage_root) / name
        print(f"\n{name}:")
        if not stage_path.exists():
            print("  SKIP -- not staged")
            continue

        status = layer_set.status(name, stage_path, args)
        print(f"  {status.summary} | next: {status.stage}")
        if args.command == "plan":
            layer_set.next_steps(name, status, stage_path, args)
            continue
        if status.stage == "blocked":
            continue

        stage = status.stage
        if do_apply and stage == "apply":
            # In `run` mode --go gates the weka writes too, so a dry run is
            # fully read-only; the explicit `apply` command always executes.
            if args.command == "apply" or args.go:
                layer_set.apply(name, stage_path, status)
                status = layer_set.status(name, stage_path, args)
                stage = status.stage
            else:
                print(f"  DRY RUN: {layer_set.apply_preview(status)}")
                stage = "prepare"

        if not do_launch:
            continue
        if stage == "apply":
            print("  SKIP -- needs `apply` first")
            continue
        if args.stage:
            if stage != args.stage:
                print(f"  forcing stage {args.stage} (detected: {stage})")
            stage = args.stage
        if stage not in LAUNCH_STAGES:
            layer_set.next_steps(name, status, stage_path, args)
            continue

        command = job_command(
            stage_path, stage, layer_set.scope(name, stage_path, status), args
        )
        jobs = args.jobs_per_dataset if stage == "materialize" else 1
        for _ in range(max(1, jobs)):
            host = hosts[launched % len(hosts)]
            job_name = f"{layer_set.name}-{stage}-{name}-{uuid.uuid4().hex[:8]}"
            if not launch_job(
                beaker_client, job_name, command, layer_set.secrets, host, args
            ):
                failures += 1
            launched += 1

    if args.command == "plan":
        print(f"\nplan is read-only; {layer_set.plan_footer}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
