"""Get metrics summary from W&B. See get_max_metrics."""

import argparse
import csv
import json
import math
import re
import time
from collections import defaultdict
from collections.abc import Iterator
from datetime import datetime
from numbers import Real
from queue import Queue
from threading import Thread

import numpy as np
import pandas as pd
import wandb

from olmoearth_pretrain.evals.datasets.configs import TaskType, dataset_to_config
from olmoearth_pretrain.evals.metrics import EvalMetric, metric_higher_is_better
from olmoearth_pretrain.evals.models import (
    MODELS_WITH_MULTIPLE_SIZES,
    BaselineModelName,
)
from olmoearth_pretrain.internal.all_evals import (
    EMBEDDING_EVAL_TASKS,
    EVAL_TASKS,
    FT_EVAL_TASKS,
)
from olmoearth_pretrain.train.callbacks.evaluator_callback import EvalMode

WANDB_ENTITY = "eai-ai2"

# W&B's default public-API timeout is 19s, which large eval projects blow through
# while paginating (each page carries every run's full config + summary blob).
DEFAULT_WANDB_TIMEOUT = 120
# Runs per GraphQL page. Bigger pages = fewer round trips, but a heavier response
# per request; on a timeout we halve this down to MIN_RUNS_PER_PAGE and retry.
DEFAULT_RUNS_PER_PAGE = 200
MIN_RUNS_PER_PAGE = 10
DEFAULT_MAX_PAGE_RETRIES = 8
# Parallel createdAt shards to paginate with. Cursor pagination is sequential per
# query, so sharding is the only way to overlap requests; the server throttles, so
# throughput scales sub-linearly (~1.8x at 4 workers).
DEFAULT_FETCH_WORKERS = 4
# Fields in W&B's run fragment that we never read but that dominate the response
# size for eval runs (historyKeys lists a spec for every logged metric, and eval
# runs log hundreds).
UNUSED_RUN_FRAGMENT_FIELDS = ("systemMetrics", "historyKeys")


def make_api(timeout: int = DEFAULT_WANDB_TIMEOUT) -> wandb.Api:
    """Build a W&B public API client with a timeout that survives large projects."""
    _memoize_server_capability_probes()
    return wandb.Api(timeout=timeout)


def _memoize_server_capability_probes() -> None:
    """Stop wandb re-probing the server's schema once per Run object.

    `wandb.apis.public.runs` runs a GraphQL introspection query to decide whether
    the server exposes `projectId`/`internalId`, and (despite the "only performed
    once" comment on it) calls it from `Run.__init__` for every single run -- an
    extra round trip per run, which dominates the wall clock when listing a large
    project. The answer only depends on the server, so cache it per client.
    """
    from wandb.apis.public import runs as wandb_runs

    for name in (
        "_server_provides_project_id_for_run",
        "_server_provides_internal_id_for_project",
    ):
        probe = getattr(wandb_runs, name, None)
        if probe is None or getattr(probe, "_memoized_by_helios", False):
            continue

        def memoized(client, _probe=probe, _cache={}):  # noqa: B006
            # Keep the client alive in the cache so its id() can't be recycled
            # onto a different client.
            key = id(client)
            if key not in _cache:
                _cache[key] = (client, _probe(client))
            return _cache[key][1]

        memoized._memoized_by_helios = True
        setattr(wandb_runs, name, memoized)


def _lean_runs_query():
    """Build the paged runs query with the heavy unused fields stripped out.

    Mirrors wandb.apis.public.runs._create_runs_query but drops `systemMetrics`
    and `historyKeys` from the run fragment (and the optional internalId/projectId
    fields, which we don't read either). Returns None if the vendored fragment no
    longer looks the way we expect, in which case callers keep W&B's own query.
    """
    try:
        from wandb.apis.public.runs import RUN_FRAGMENT, RUN_FRAGMENT_NAME
        from wandb_gql import gql

        fragment = RUN_FRAGMENT
        for field in UNUSED_RUN_FRAGMENT_FIELDS:
            fragment, n_subs = re.subn(
                rf"^\s*{field}\s*$\n", "", fragment, flags=re.MULTILINE
            )
            if n_subs == 0:
                # Fragment changed upstream; don't risk a hand-rolled query.
                return None
        return gql(
            f"""#graphql
            query Runs($project: String!, $entity: String!, $cursor: String, $perPage: Int = 50, $order: String, $filters: JSONString) {{
                project(name: $project, entityName: $entity) {{
                    runCount(filters: $filters)
                    readOnly
                    runs(filters: $filters, after: $cursor, first: $perPage, order: $order) {{
                        edges {{
                            node {{
                                ...{RUN_FRAGMENT_NAME}
                            }}
                            cursor
                        }}
                        pageInfo {{
                            endCursor
                            hasNextPage
                        }}
                    }}
                }}
            }}
            {fragment}
            """
        )
    except Exception as e:  # pragma: no cover - depends on the installed wandb
        print(f"WARNING: falling back to the default W&B runs query ({e})")
        return None


def _run_prefix_filters(run_prefix: str | None) -> dict:
    """Server-side filter for a run-name prefix (empty dict when unfiltered)."""
    if not run_prefix:
        return {}
    return {"displayName": {"$regex": f"^{re.escape(run_prefix)}"}}


def _count_runs(wandb_path: str, filters: dict, timeout: int) -> int:
    """Number of runs matching `filters`, via a cheap metadata-only query."""
    # A dedicated Api: wandb caches Runs objects by (path, filters, order) and
    # ignores `lazy`, so a lazy count query on a shared Api would be handed back
    # for the real fetch and then "upgraded" one run at a time.
    api = make_api(timeout)
    return len(api.runs(wandb_path, filters=filters, per_page=1, lazy=True))


def _shard_filters_by_created_at(
    wandb_path: str, filters: dict, n_shards: int, timeout: int
) -> list[dict] | None:
    """Split `filters` into `n_shards` disjoint createdAt buckets of equal size.

    Pagination is cursor-based and therefore sequential, but disjoint filters can
    be paginated concurrently. Bucket edges are createdAt quantiles rather than
    equal time slices: eval runs are launched in bursts, so equal time slices come
    out badly lopsided (and often empty). Reading the timestamps costs one extra
    metadata-only pass, which is cheap next to the config+summary payload.

    Returns None (meaning: fetch sequentially) if the project is too small to be
    worth sharding, or if the buckets don't add up to the same run count as the
    unsharded query -- a mismatch would silently drop runs, which is far worse
    than being slow.
    """
    api = make_api(timeout)
    try:
        # lazy=True: the lightweight fragment carries createdAt but none of the
        # heavy fields, so this pass is a small fraction of the real fetch.
        listing = api.runs(
            wandb_path, filters=filters, order="+created_at", per_page=1000, lazy=True
        )
        total = len(listing)
        if total < 2 * DEFAULT_RUNS_PER_PAGE:
            return None
        created_at = [
            datetime.fromisoformat(run.created_at).isoformat() for run in listing
        ]
    except Exception as e:
        print(f"WARNING: could not plan parallel shards ({e}); fetching sequentially")
        return None

    # Quantile edges, deduplicated: runs launched in the same second must not be
    # split across shards, and identical edges would make empty buckets.
    edges = sorted({created_at[i * total // n_shards] for i in range(n_shards)})
    if len(edges) < 2:
        return None

    shards = []
    for i, lower in enumerate(edges):
        bucket: dict = {"$gte": lower}
        # Half-open buckets, except the last one, which closes inclusively on the
        # newest run so nothing falls off the end.
        if i + 1 < len(edges):
            bucket["$lt"] = edges[i + 1]
        else:
            bucket["$lte"] = created_at[-1]
        shards.append({**filters, "createdAt": bucket})

    counts = [_count_runs(wandb_path, shard, timeout) for shard in shards]
    if sum(counts) != total:
        print(
            f"WARNING: createdAt shards cover {sum(counts)} of {total} runs; "
            "fetching sequentially instead"
        )
        return None
    print(f"Fetching {total} runs in {len(shards)} parallel shards: {counts}")
    return shards


def _iter_runs_matching(
    api: wandb.Api,
    wandb_path: str,
    filters: dict,
    per_page: int,
    max_retries: int,
    label: str = "",
) -> Iterator[wandb.Run]:
    """Paginate one filtered run query, retrying a failed page rather than dying."""
    runs = api.runs(
        wandb_path,
        filters=filters or None,
        per_page=per_page,
        include_sweeps=False,
        lazy=False,
    )
    lean_query = _lean_runs_query()
    if lean_query is not None:
        runs.QUERY = lean_query

    index = 0
    while True:
        # Index into the paginator rather than calling next(): __getitem__ only
        # mutates state after a page lands, so a failed fetch leaves the cursor
        # untouched and the same index can simply be re-requested -- no page is
        # re-downloaded and no run is skipped.
        for attempt in range(max_retries + 1):
            try:
                run = runs[index]
                break
            except IndexError:
                return
            except Exception as e:
                if attempt == max_retries:
                    raise
                delay = min(2**attempt, 30)
                if runs.per_page > MIN_RUNS_PER_PAGE:
                    runs.per_page = max(MIN_RUNS_PER_PAGE, runs.per_page // 2)
                print(
                    f"WARNING: {label}W&B page fetch failed after {index} runs "
                    f"({type(e).__name__}: {e}); retrying in {delay}s with "
                    f"per_page={runs.per_page} (attempt {attempt + 1}/{max_retries})"
                )
                time.sleep(delay)
        yield run
        index += 1


def iter_runs(
    api: wandb.Api,
    wandb_path: str,
    run_prefix: str | None = None,
    per_page: int = DEFAULT_RUNS_PER_PAGE,
    max_retries: int = DEFAULT_MAX_PAGE_RETRIES,
    workers: int = DEFAULT_FETCH_WORKERS,
    timeout: int = DEFAULT_WANDB_TIMEOUT,
) -> Iterator[wandb.Run]:
    """Iterate over a project's runs, resuming rather than dying on a timeout.

    Faster and sturdier than `api.runs(path, lazy=False)`:
      * `run_prefix` is pushed to the server as a displayName regex, so a prefixed
        query never downloads the rest of the project;
      * sweep lookups (one extra request per distinct sweep) are turned off;
      * unused heavy fields are stripped from the query (see `_lean_runs_query`);
      * a failed page is retried with backoff and a smaller page size;
      * large projects are split into disjoint createdAt shards fetched in
        parallel (runs are then yielded in arbitrary order).

    Args:
        api: the W&B API object, used when fetching sequentially.
        wandb_path: "{entity}/{project}".
        run_prefix: optional run-name prefix; filtered server-side when given.
        per_page: initial page size.
        max_retries: retries per page before giving up.
        workers: parallel fetch shards; 1 disables sharding.
        workers: parallel shards to fetch with; 1 disables sharding.
        timeout: W&B API timeout for the per-shard clients, in seconds.

    Yields:
        wandb.Run objects, with config and summary already populated.
    """
    filters = _run_prefix_filters(run_prefix)
    shards = (
        _shard_filters_by_created_at(wandb_path, filters, workers, timeout)
        if workers > 1
        else None
    )

    if shards is None:
        runs_iter = _iter_runs_matching(api, wandb_path, filters, per_page, max_retries)
    else:
        runs_iter = _iter_runs_sharded(
            wandb_path, shards, per_page, max_retries, timeout
        )

    for run in runs_iter:
        # Belt and braces: the server-side regex should already have done this.
        if run_prefix and not run.name.startswith(run_prefix):
            continue
        yield run


def _iter_runs_sharded(
    wandb_path: str,
    shards: list[dict],
    per_page: int,
    max_retries: int,
    timeout: int,
) -> Iterator[wandb.Run]:
    """Paginate several disjoint run queries concurrently, yielding as they land."""
    queue: Queue = Queue(maxsize=4 * per_page)
    done = object()

    def worker(index: int, filters: dict) -> None:
        try:
            # One client per thread: wandb's Api wraps a requests.Session, which
            # is not safe to share across threads.
            for run in _iter_runs_matching(
                make_api(timeout),
                wandb_path,
                filters,
                per_page,
                max_retries,
                label=f"[shard {index}] ",
            ):
                queue.put(run)
        except BaseException as e:  # surfaced on the consumer thread
            queue.put(e)
        finally:
            queue.put(done)

    for i, shard in enumerate(shards):
        Thread(target=worker, args=(i, shard), daemon=True).start()

    remaining = len(shards)
    while remaining:
        item = queue.get()
        if item is done:
            remaining -= 1
        elif isinstance(item, BaseException):
            raise item
        else:
            yield item


# Extra eval task names defined in ../olmoearth_plus_cropharvest (CROPHARVEST_EVAL_TASKS,
# BREIZHCROPS_EVAL_TASKS, and OLD_NANDI_AWF_EVAL_TASKS in olmoearth_plus_cropharvest/run_evals.py).
# Hardcoded so this script can surface them without importing the sibling repo.
EXTRA_EVAL_TASKS = [
    "cropharvest_Togo_12_sentinel2",
    "cropharvest_Togo_12_sentinel1",
    "cropharvest_Peoples_Republic_of_China_6",
    "cropharvest_Peoples_Republic_of_China_6_sentinel1",
    "cropharvest_Togo_12_sentinel2_sentinel1",
    "cropharvest_Peoples_Republic_of_China_6_sentinel1_sentinel2",
    "breizhcrops",
    # Legacy per-modality nandi/awf tasks (pre-PR-506; gated by OLD_NANDI_AWF=1).
    "nandi_sentinel2",
    "nandi_sentinel1",
    "nandi_landsat",
    "awf_sentinel2",
    "awf_sentinel1",
    "awf_landsat",
]

# Dataset partitions to consider (excluding default)
PARTITIONS = [
    "0.01x_train",
    # "0.02x_train",
    "0.05x_train",
    "0.10x_train",
    "0.20x_train",
    "0.50x_train",
]


def get_run_group_name(run_name: str, keep_steps_separate: bool = False) -> str:
    """Extracts the group name from a run name by stripping hyperparams.

    Default: 'exp_step300000_dataset_lr0.001_ptmean' -> 'exp'
    keep_steps_separate: 'exp_step300000_dataset_lr0.001_ptmean' -> 'exp_step300000'
    """
    # Bin-sharded sweeps split one arm's task list across N jobs whose names
    # differ only by a _b{NN} index (embedding_eval_beaker_balanced_trials*.yaml
    # packs 160 tasks into 48 bins per arm). The bins partition the task set, so
    # every metric appears in exactly one of them and merging is a plain union
    # -- drop the index here rather than leaving 48 single-bin groups to be
    # stitched together at analysis time.
    run_name = re.sub(r"_b\d+(?=_emb)", "", run_name)

    if keep_steps_separate:
        # Greedy match up to and including _step{N}: "exp_step300000_lr..." -> "exp_step300000"
        pattern = r"(.+_step\d+)"
    else:
        # Non-greedy match up to (excluding) _step{N}: "exp_step300000_lr..." -> "exp"
        pattern = r"(.+?)_step\d+"
    match = re.match(pattern, run_name)
    if match:
        return match.group(1)
    # Runs without _step (full_eval_sweep.py): strip from the norm mode +
    # lr/knn suffix onwards, e.g. "model_dataset_lr0.001_ptmean" -> "model",
    # "aef_9ac5_fixed_lr0.0001_ptdf" -> "aef_9ac5", "aef_9ac5_fixed_knn_ptdf"
    # -> "aef_9ac5". Norm modes come from _get_norm_mode_str ("mixed" is the
    # multi-setting marker in the best-settings path); the middle token is the
    # lr_str, which is "knn" for KNN-only runs.
    match = re.match(
        r"(.+?)_(dataset|pre_trained|df|fixed|mixed)_(lr[\d.eE+-]+|knn|mixed)",
        run_name,
    )
    if match:
        return match.group(1)
    # Precomputed-embedding sweep runs (embedding_eval_sweep.py) have no norm
    # token, just a terminal lr or knn suffix:
    # "aef_9ac5_emb_lr0.0001" -> "aef_9ac5_emb",
    # "aef_9ac5_emb_ws8_knn" -> "aef_9ac5_emb_ws8"
    match = re.match(r"(.+)_lr[\d.eE+-]+$", run_name)
    if match:
        return match.group(1)
    if run_name.endswith("_knn"):
        return run_name[: -len("_knn")]
    print(
        f"WARNING: could not parse a group from run name {run_name}; "
        "using the full run name as its own group"
    )
    return run_name


def get_run_groups(
    project_name: str,
    run_prefix: str | None = None,
    group_baseline_model_and_size: bool = False,
    keep_steps_separate: bool = False,
    timeout: int = DEFAULT_WANDB_TIMEOUT,
    per_page: int = DEFAULT_RUNS_PER_PAGE,
    max_retries: int = DEFAULT_MAX_PAGE_RETRIES,
    workers: int = DEFAULT_FETCH_WORKERS,
) -> dict[str, dict[str, float]]:
    """Get the maximum value for each metric grouped by run prefix before '_step'.

    Args:
        project_name: the W&B project for the run.
        run_prefix: optional prefix to filter runs. If None, processes all runs.
        group_baseline_model_and_size: if True, group by baseline model name and model size key instead of run prefix before '_step'.
        keep_steps_separate: if True, keep runs with different steps as separate groups
            instead of collapsing them by prefix.
        timeout: W&B API timeout, in seconds.
        per_page: runs fetched per W&B request.
        max_retries: retries per page before giving up.
        workers: parallel fetch shards; 1 disables sharding.

    Returns:
        a dictionary mapping from group name to a dict of metric name to max value.
    """
    api = make_api(timeout)
    wandb_path = f"{WANDB_ENTITY}/{project_name}"

    if not group_baseline_model_and_size:
        grouped_runs = group_runs_by_run_prefix_and_step(
            api,
            wandb_path,
            run_prefix,
            keep_steps_separate,
            per_page,
            max_retries,
            workers,
            timeout,
        )
    else:
        grouped_runs = group_runs_by_baseline_model_and_size(
            api, wandb_path, per_page, max_retries, workers, timeout
        )

    print(f"\nFound {len(grouped_runs)} groups")

    # print all the groups found and stop here
    print(f"\nGroups found: {grouped_runs.keys()}")
    return grouped_runs


def group_runs_by_run_prefix_and_step(
    api: wandb.Api,
    wandb_path: str,
    run_prefix: str | None = None,
    keep_steps_separate: bool = False,
    per_page: int = DEFAULT_RUNS_PER_PAGE,
    max_retries: int = DEFAULT_MAX_PAGE_RETRIES,
    workers: int = DEFAULT_FETCH_WORKERS,
    timeout: int = DEFAULT_WANDB_TIMEOUT,
) -> dict[str, list[wandb.Run]]:
    """Group runs by their prefix before "_step".

    Args:
        api: the W&B API object.
        wandb_path: the W&B path for the run.
        run_prefix: optional prefix to filter runs. If None, processes all runs.
        keep_steps_separate: if True, use the full run name as the group key
            instead of stripping the step suffix.
        per_page: runs fetched per W&B request.
        max_retries: retries per page before giving up.
        workers: parallel fetch shards; 1 disables sharding.
        timeout: W&B API timeout for the per-shard clients, in seconds.

    Returns:
        a dictionary mapping from group name to a list of wandb.Run objects.
    """
    grouped_runs = defaultdict(list)
    for n_runs, run in enumerate(
        iter_runs(api, wandb_path, run_prefix, per_page, max_retries, workers, timeout),
        start=1,
    ):
        group_name = get_run_group_name(run.name, keep_steps_separate)
        grouped_runs[group_name].append(run)
        print(f"Found run {run.name} ({run.id}) -> group: {group_name}")
        if n_runs % 500 == 0:
            print(f"... fetched {n_runs} runs so far")
    return grouped_runs


def group_runs_by_baseline_model_and_size(
    api: wandb.Api,
    wandb_path: str,
    per_page: int = DEFAULT_RUNS_PER_PAGE,
    max_retries: int = DEFAULT_MAX_PAGE_RETRIES,
    workers: int = DEFAULT_FETCH_WORKERS,
    timeout: int = DEFAULT_WANDB_TIMEOUT,
) -> dict[str, list[wandb.Run]]:
    """Group runs by their baseline model name and model size key."""

    def _find_model_name_and_size(run: wandb.Run) -> tuple[BaselineModelName, str]:
        """Find the baseline model name and size key in the run config."""
        for name in list(BaselineModelName):
            if name.value in run.name:
                model_config = run.config["model"]
                print(f"Model config: {model_config} type: {type(model_config)}")
                return name, model_config.get("size", None)
        raise ValueError(f"No baseline model name found in run {run.name}")

    def _get_group_name(model_name: BaselineModelName, size: str | None) -> str:
        """Get the group name for the run."""
        if size is None:
            return model_name.value
        return f"{model_name.value}_{size}"

    grouped_runs = defaultdict(list)
    for run in iter_runs(
        api, wandb_path, None, per_page, max_retries, workers, timeout
    ):
        print(f"Processing run {run.name} ({run.id})")
        model_name, size = _find_model_name_and_size(run)
        if model_name in MODELS_WITH_MULTIPLE_SIZES and size is None:
            print(
                f"Skipping run {run.name} ({run.id}) because it has no size specified and is a model with multiple sizes"
            )
            continue
        group_name = _get_group_name(model_name, size)
        grouped_runs[group_name].append(run)
        print(f"Found run {run.name} ({run.id}) -> group: {group_name}")
    return grouped_runs


def _get_corresponding_test_key(key: str) -> str:
    """Get the corresponding test key for a given metric key."""
    return key.replace("eval/", "eval/test/")


def _normalize_eval_key(key: str) -> str:
    """Normalize eval_other/ keys back to eval/ keys for consistent CSV columns.

    eval_other/{task}/{metric} -> eval/{task}/{metric}
    eval_other/test/{task}/{metric} -> eval/test/{task}/{metric}
    """
    if key.startswith("eval_other/"):
        return key.replace("eval_other/", "eval/", 1)
    return key


def _infer_default_primary_metric(dataset_name: str) -> str | None:
    """Return the lowercase metric key the eval pipeline uses as primary by default.

    The eval pipeline writes the primary metric to bare `eval/{task}` and only the
    *non-primary* metrics to `eval_other/{task}/{name}`. For tasks that don't set
    `primary_metric` explicitly (e.g. CropHarvest, breizhcrops), we have to infer
    the default to expose the bare value under an explicit sub-metric key.
    """
    # cropharvest_* is registered in olmoearth_plus_cropharvest/run_evals.py at
    # train time and not in this script's process; all cropharvest tasks are
    # binary classification (primary defaults to accuracy).
    if dataset_name.startswith("cropharvest"):
        return "accuracy"
    try:
        cfg = dataset_to_config(dataset_name)
    except (KeyError, ValueError):
        return None
    if cfg.task_type == TaskType.CLASSIFICATION:
        return "f1" if cfg.is_multilabel else "accuracy"
    if cfg.task_type == TaskType.SEGMENTATION:
        return "miou"
    return None


def _get_tasks_config(run: wandb.Run) -> dict:
    return (
        run.config.get("trainer", {})
        .get("callbacks", {})
        .get("downstream_evaluator", {})
        .get("tasks", {})
    )


_BOOTSTRAP_SUFFIX = re.compile(r"_bootstrap_(mean|std|ci_lower|ci_upper)$")


def _higher_is_better(normalized_key: str, tasks_config: dict) -> bool:
    """Whether a larger value of the metric logged at ``normalized_key`` is better.

    Bare ``eval/{task}`` and ``eval/test/{task}`` keys hold the task's primary metric;
    the others name the metric in their last segment.
    """
    parts = normalized_key.split("/")
    if len(parts) > 2 and parts[1] == "test":
        del parts[1]
    if len(parts) == 2:
        # eval/test/{task}_bootstrap_{mean,std,ci_lower,ci_upper} are statistics
        # of the task's primary metric.
        task = _BOOTSTRAP_SUFFIX.sub("", parts[1])
        metric_name = tasks_config.get(task, {}).get("primary_metric")
        if metric_name is None:
            return True
    else:
        metric_name = parts[-1]
    try:
        metric = EvalMetric(metric_name.lower())
    except ValueError:
        return True
    return metric_higher_is_better(metric)


def _is_better(value: float, best: float | None, higher_is_better: bool) -> bool:
    # A NaN (e.g. a probe that diverged at a high LR) would never be replaced
    # once stored, since every comparison with it is False.
    if not isinstance(value, Real) or not math.isfinite(value):
        return False
    if best is None:
        return True
    return value > best if higher_is_better else value < best


def _strip_seed_from_name(run_name: str) -> str:
    """Remove the `_seed{N}` segment from a run name.

    e.g. "..._step667200_seed1234_FT_lr0.001" -> "..._step667200_FT_lr0.001"
    """
    return re.sub(r"_seed\d+", "", run_name)


class _AveragedSummary:
    """Dict-like proxy that returns mean values across a list of wandb runs.

    Only keys that are numeric in every underlying run are exposed; partial
    coverage is dropped (with a warning) so that averages aren't silently
    computed over a subset of seeds.
    """

    def __init__(self, runs: list[wandb.Run]):
        key_to_values: dict[str, list[float]] = defaultdict(list)
        for run in runs:
            for k, v in run.summary.items():
                if isinstance(v, bool):
                    continue
                if isinstance(v, int | float):
                    key_to_values[k].append(float(v))
        self._averaged: dict[str, float] = {}
        for k, vs in key_to_values.items():
            if len(vs) == len(runs):
                self._averaged[k] = sum(vs) / len(vs)
            elif k.startswith("eval/") or k.startswith("eval_other/"):
                print(
                    f"Skipping {k} from seed averaging: only {len(vs)}/{len(runs)} runs reported it"
                )

    def items(self):
        return self._averaged.items()

    def get(self, key, default=None):
        return self._averaged.get(key, default)


class _SeedAveragedRun:
    """Run-like proxy for a list of wandb runs that differ only by seed.

    Exposes the attributes used by `get_max_metrics_grouped` and
    `serialize_max_settings_per_group`: `.name`, `.id`, `.config`, `.summary`.
    `summary` returns seed-averaged values; `config` is taken from the first
    run (seeds share config by construction).
    """

    def __init__(self, runs: list[wandb.Run], stripped_name: str):
        self._runs = runs
        self.name = stripped_name
        self.id = "+".join(r.id for r in runs)
        self.config = runs[0].config
        self.summary = _AveragedSummary(runs)


def _average_runs_by_seed(runs: list) -> list:
    """Collapse runs whose names match after stripping `_seed{N}`.

    collapse into a single seed-averaged virtual run. Singletons are returned unchanged.
    """
    seed_groups: dict[str, list] = defaultdict(list)
    for run in runs:
        seed_groups[_strip_seed_from_name(run.name)].append(run)

    out: list = []
    for stripped_name, group in seed_groups.items():
        if len(group) == 1:
            out.append(group[0])
        else:
            print(
                f"Averaging {len(group)} seeds -> {stripped_name}: "
                f"{[r.name for r in group]}"
            )
            out.append(_SeedAveragedRun(group, stripped_name))
    return out


def _filter_runs_by_seed(runs: list, seed: int) -> list:
    """Keep only runs whose names contain `_seed{seed}` (exact match on the integer)."""
    out: list = []
    for run in runs:
        m = re.search(r"_seed(\d+)", run.name)
        if m is not None and int(m.group(1)) == seed:
            out.append(run)
        else:
            print(f"Skipping {run.name}: does not match _seed{seed}")
    return out


def get_max_metrics_grouped(
    grouped_runs: dict[str, list[wandb.Run]],
    get_test_metrics: bool = False,
    average_seeds: bool = False,
    seed: int | None = None,
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, wandb.Run]],
]:
    """Get max metrics for each group.

    If `average_seeds` is set, runs within each group that share a name after
    stripping `_seed{N}` are first averaged together (per metric); the per-group
    max is then taken across these seed-averaged virtual runs.

    If `seed` is set, runs are first filtered to only those whose names contain
    `_seed{seed}`; runs without a matching seed segment are dropped.
    """
    if seed is not None and average_seeds:
        raise ValueError("--seed and --average-seeds are mutually exclusive")

    # Get max metrics for each group
    group_metrics = {}
    group_max_runs_per_metric = {}
    for group_name, runs in grouped_runs.items():
        if seed is not None:
            runs = _filter_runs_by_seed(runs, seed)
        if average_seeds:
            runs = _average_runs_by_seed(runs)
        print(f"\nProcessing group: {group_name} ({len(runs)} runs)")
        #  Get the run that has test metrics with the highest validation score for each metric
        metrics = {}
        max_runs_per_metric = {}
        for run in runs:
            tasks_config = _get_tasks_config(run)
            for key, value in run.summary.items():
                # TODO: Make these metrics names constants
                # Accept both eval/ and eval_other/ keys
                if not (key.startswith("eval/") or key.startswith("eval_other/")):
                    continue
                # Skip test metrics (in both namespaces)
                if key.startswith("eval/test/") or key.startswith("eval_other/test/"):
                    continue

                # Normalize eval_other/ keys to eval/ for consistent column names
                normalized_key = _normalize_eval_key(key)

                # For post-PR#504 runs, eval/{task} contains the primary metric value
                # (e.g., micro_f1 for mados). Also store it under eval/{task}/{primary_metric}
                # so it lands in the correct sub-metric column alongside pre-PR#504 data.
                parts = normalized_key.split("/")
                task_name = parts[1]
                additional_key = None
                if len(parts) == 2:
                    # This is a primary-only key like eval/{task}
                    task_config_for_primary = tasks_config.get(task_name, {})
                    pm = task_config_for_primary.get("primary_metric", None)
                    if pm is not None:
                        # Config stores the enum name (e.g. "MICRO_F1") but metric
                        # keys use the enum value (e.g. "micro_f1"), so lowercase it.
                        primary_metric_name = pm.lower()
                    else:
                        # No explicit override: infer the default for the task type
                        # so the bare value (e.g. accuracy for binary classification)
                        # is exposed under its explicit metric name alongside f1.
                        dataset = task_config_for_primary.get("dataset", task_name)
                        primary_metric_name = _infer_default_primary_metric(dataset)
                    if primary_metric_name is not None:
                        additional_key = f"{normalized_key}/{primary_metric_name}"

                # Keys under a task name the run never registered are synthetic
                # results that a registered eval logs on its behalf (e.g. one
                # task per predictor). There is no task config to gate them on,
                # and some have no test split of their own, so the has-test gate
                # and the task-config lookup below don't apply: take the max
                # directly. Any test keys they do log are still picked up by the
                # test pass below like any other task's.
                higher_is_better = _higher_is_better(normalized_key, tasks_config)
                if task_name not in tasks_config:
                    if _is_better(value, metrics.get(normalized_key), higher_is_better):
                        metrics[normalized_key] = value
                        max_runs_per_metric[normalized_key] = run
                    continue

                # Ensure the run has test metrics (check both namespaces).
                # For post-PR#504 runs, the primary test metric is at eval/test/{task}
                # while sub-metrics are at eval_other/test/{task}/{metric}.
                test_key_primary = f"eval/test/{task_name}"
                test_key = _get_corresponding_test_key(normalized_key)
                has_test = (
                    run.summary.get(test_key) is not None
                    or run.summary.get(test_key.replace("eval/", "eval_other/", 1))
                    is not None
                    or run.summary.get(test_key_primary) is not None
                )
                if not has_test:
                    continue

                # If for the given metric, it is a linear probe task skip if it was not done with early stop linear probing
                task_config = tasks_config[task_name]

                eval_mode = task_config.get("eval_mode", None)
                is_linear_probe_task = (
                    EvalMode(eval_mode.lower()) == EvalMode.LINEAR_PROBE
                    if eval_mode is not None
                    else False
                )
                is_select_best_by_primary_metric = task_config.get(
                    "select_best_by_primary_metric",
                    task_config.get(
                        "select_final_test_miou_based_on_epoch_of_max_val_miou", False
                    ),
                )
                if (
                    is_linear_probe_task
                    and get_test_metrics
                    and not is_select_best_by_primary_metric
                ):
                    print(
                        f"Skipping metric {normalized_key} for run {run.name} because it is a linear probe task but not done with early stop linear probing"
                    )
                    continue

                if _is_better(value, metrics.get(normalized_key), higher_is_better):
                    metrics[normalized_key] = value
                    max_runs_per_metric[normalized_key] = run

                # Also record under the explicit sub-metric key
                if additional_key is not None and _is_better(
                    value, metrics.get(additional_key), higher_is_better
                ):
                    metrics[additional_key] = value
                    max_runs_per_metric[additional_key] = run

        group_metrics[group_name] = metrics
        group_max_runs_per_metric[group_name] = max_runs_per_metric

    grouped_test_metrics = {}
    if get_test_metrics:
        print("\nGetting test metrics...")
        # get the test set values for all the max runs per metric

        for group_name, max_runs_per_metric in group_max_runs_per_metric.items():
            test_metrics = {}
            for metric, run in max_runs_per_metric.items():
                # metric is already normalized to eval/ namespace (e.g. eval/mados/micro_f1)
                test_metric_key = metric.replace("eval/", "eval/test/")
                # Check both eval/ and eval_other/ namespaces for test metrics.
                # For post-PR#504 runs with remapped primary keys (eval/{task}/{primary_metric}),
                # the actual test value may be at eval/test/{task} (the primary).
                value = run.summary.get(test_metric_key, None)
                if value is None:
                    alt_key = test_metric_key.replace("eval/", "eval_other/", 1)
                    value = run.summary.get(alt_key, None)
                if value is None:
                    # Try the primary test key (eval/test/{task})
                    task_name = metric.split("/")[1]
                    value = run.summary.get(f"eval/test/{task_name}", None)
                if value is None:
                    print(
                        f"No test metric found for run {run.name} for metric {metric}"
                    )
                    continue
                # print(
                #     f"Found test metric {test_metric_key} for run {run.name} with value {value}"
                # )
                test_metrics[test_metric_key] = value
            grouped_test_metrics[group_name] = test_metrics
    return group_metrics, grouped_test_metrics, group_max_runs_per_metric


def get_max_metrics_per_partition(
    project_name: str,
    run_prefix: str,
    timeout: int = DEFAULT_WANDB_TIMEOUT,
    per_page: int = DEFAULT_RUNS_PER_PAGE,
    max_retries: int = DEFAULT_MAX_PAGE_RETRIES,
    workers: int = DEFAULT_FETCH_WORKERS,
) -> dict[str, dict[str, float]]:
    """Get the maximum value for each metric per dataset partition (excluding default).

    This function finds runs for each partition and computes the maximum for each metric
    within each partition separately.

    Args:
        project_name: the W&B project for the run.
        run_prefix: the prefix to search for. We will compute the maximum for each
            metric across all runs sharing this prefix within each partition.
        timeout: W&B API timeout, in seconds.
        per_page: runs fetched per W&B request.
        max_retries: retries per page before giving up.
        workers: parallel fetch shards; 1 disables sharding.

    Returns:
        a dictionary mapping from partition to a dict of metric name to max value.
    """
    api = make_api(timeout)

    # List the project once and bucket the matching runs by partition, rather
    # than re-paginating the whole project for every partition.
    runs_per_partition: dict[str, list[wandb.Run]] = defaultdict(list)
    for run in iter_runs(
        api,
        f"{WANDB_ENTITY}/{project_name}",
        run_prefix,
        per_page,
        max_retries,
        workers,
        timeout,
    ):
        for partition in PARTITIONS:
            if partition in run.name:
                print(f"Found run {run.name} ({run.id}) for partition {partition}")
                runs_per_partition[partition].append(run)

    # Dictionary to store max metrics for each partition
    partition_metrics = {}

    for partition in PARTITIONS:
        print(f"\nProcessing partition: {partition}")
        runs = runs_per_partition.get(partition, [])
        if not runs:
            print(f"No runs found for partition {partition}")
            continue

        print(
            f"Found {len(runs)} runs with prefix {run_prefix} and partition {partition}"
        )

        # Get the metrics for each run in this partition, and save max across runs.
        # The summaries are already populated by iter_runs, so no refetch is needed.
        partition_max_metrics: dict[str, float] = {}
        for run in runs:
            tasks_config = _get_tasks_config(run)
            for key, value in run.summary.items():
                if not (key.startswith("eval/") or key.startswith("eval_other/")):
                    continue
                normalized_key = _normalize_eval_key(key)
                if _is_better(
                    value,
                    partition_max_metrics.get(normalized_key),
                    _higher_is_better(normalized_key, tasks_config),
                ):
                    partition_max_metrics[normalized_key] = value

        partition_metrics[partition] = partition_max_metrics

    return partition_metrics


def get_max_metrics(
    project_name: str,
    run_prefix: str,
    timeout: int = DEFAULT_WANDB_TIMEOUT,
    per_page: int = DEFAULT_RUNS_PER_PAGE,
    max_retries: int = DEFAULT_MAX_PAGE_RETRIES,
    workers: int = DEFAULT_FETCH_WORKERS,
) -> dict[str, float]:
    """Get the maximum value for each metric across runs sharing the prefix.

    This assumes you have run a sweep like scripts/2025_06_23_naip/eval_sweep.py and now
    want to get the maximum for each metric across probe learning rates.

    Args:
        project_name: the W&B project for the run.
        run_prefix: the prefix to search for. We will compute the maximum for each
            metric across all runs sharing this prefix.
        timeout: W&B API timeout, in seconds.
        per_page: runs fetched per W&B request.
        max_retries: retries per page before giving up.
        workers: parallel fetch shards; 1 disables sharding.

    Returns:
        a dictionary mapping from the metric name to the max value.
    """
    api = make_api(timeout)

    # List all the runs in the project and find the subset matching the prefix.
    runs: list[wandb.Run] = []
    for run in iter_runs(
        api,
        f"{WANDB_ENTITY}/{project_name}",
        run_prefix,
        per_page,
        max_retries,
        workers,
        timeout,
    ):
        print(f"Found run {run.name} ({run.id})")
        runs.append(run)
    print(f"Found {len(runs)} runs with prefix {run_prefix}")

    # Get the metrics for each run, and save max across runs. Summaries come
    # back with the listing, so there is no per-run refetch here.
    metrics: dict[str, float] = {}
    for run in runs:
        tasks_config = _get_tasks_config(run)
        for key, value in run.summary.items():
            if not (key.startswith("eval/") or key.startswith("eval_other/")):
                continue
            normalized_key = _normalize_eval_key(key)
            if _is_better(
                value,
                metrics.get(normalized_key),
                _higher_is_better(normalized_key, tasks_config),
            ):
                metrics[normalized_key] = value
    return metrics


def save_metrics_to_csv(metrics_dict: dict[str, dict[str, float]], filename: str):
    """Saves the metrics dictionary to a CSV file."""
    all_groups = list(metrics_dict.keys())
    # Collect all unique metric names across all groups
    all_metric_names = set()
    for group_metrics in metrics_dict.values():
        all_metric_names.update(group_metrics.keys())
    all_metric_names = sorted(all_metric_names)

    # Build rows, using np.nan if a metric is missing for a group
    rows = []
    for group in all_groups:
        row = {"group": group}
        for metric in all_metric_names:
            row[metric] = metrics_dict[group].get(metric, np.nan)
        rows.append(row)

    all_metrics_df = pd.DataFrame(rows)
    print(all_metrics_df.head())
    all_metrics_df.to_csv(filename, index=False)
    print(f"\nMetrics saved to {filename}")


def serialize_max_settings_per_group(
    json_filename: str, group_max_runs_per_metric: dict[str, dict[str, wandb.Run]]
) -> None:
    """Serialize the max settings per group."""
    output_dict = {}
    # I want  it to be group name -> metric name -> run settings
    # Run settings should include whether we are doing mean or max pooling
    # what lr we are using if it linear probing
    # whether or not we used pretrained normalizer
    for group_name, max_runs_per_metric in group_max_runs_per_metric.items():
        for metric, run in max_runs_per_metric.items():
            task_name = metric.replace("eval/", "")

            # Ensure nested structure exists
            output_dict.setdefault(group_name, {}).setdefault(task_name, {})

            run_settings = {}
            task_config = run.config["trainer"]["callbacks"]["downstream_evaluator"][
                "tasks"
            ][task_name]
            run_settings["pooling_type"] = task_config["pooling_type"]
            run_settings["probe_lr"] = task_config.get("probe_lr", None)
            run_settings["norm_stats_from_pretrained"] = task_config[
                "norm_stats_from_pretrained"
            ]
            output_dict[group_name][task_name]["settings"] = run_settings
            output_dict[group_name][task_name]["run_id"] = run.id

    # Save the output dict to a JSON file
    with open(json_filename, "w") as f:
        json.dump(output_dict, f)
    return output_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Get maximum metrics from W&B runs, grouped by run prefix before '_step'."
    )
    parser.add_argument(
        "-p", "--project_name", type=str, help="W&B project name under eai-ai2 entity"
    )
    parser.add_argument(
        "--run_prefix",
        type=str,
        default=None,
        help="Optional prefix to filter runs (e.g., 'my_experiment'). If not specified, processes all runs.",
    )
    # pull and group by baseline model name and model size key
    parser.add_argument(
        "--group_baseline_model_and_size",
        action="store_true",
        help="Group by baseline model name and model size key",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output CSV file path (default: {project_name}_eval_metrics.csv or {run_prefix}_eval_metrics.csv)",
    )
    parser.add_argument(
        "--per-partition",
        action="store_true",
        help="Aggregate metrics per dataset partition instead of grouping by '_step'",
    )
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="Use finetune evaluation tasks when determining metrics",
    )
    parser.add_argument(
        "--get_test_metrics",
        action="store_true",
        help="Report test metrics based on the configuration of the validation results witht the highest score",
    )
    parser.add_argument(
        "--keep-steps-separate",
        action="store_true",
        help="Keep runs with different steps as separate groups instead of collapsing them by prefix before '_step'.",
    )
    parser.add_argument(
        "--average-seeds",
        action="store_true",
        help="Within each group, average metrics across runs that share a name "
        "after stripping `_seed{N}` (e.g., for averaging finetuning runs across seeds).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Only consider runs whose names contain `_seed{N}` matching this value; "
        "runs without a matching seed segment are dropped. Mutually exclusive with --average-seeds.",
    )
    parser.add_argument(
        "--wandb-timeout",
        type=int,
        default=DEFAULT_WANDB_TIMEOUT,
        help=f"Timeout (seconds) for W&B API requests (default: {DEFAULT_WANDB_TIMEOUT}). "
        "Raise it if pages still time out on very large projects.",
    )
    parser.add_argument(
        "--per-page",
        type=int,
        default=DEFAULT_RUNS_PER_PAGE,
        help=f"Runs fetched per W&B request (default: {DEFAULT_RUNS_PER_PAGE}). "
        "Lower it to trade speed for smaller, more reliable responses.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_PAGE_RETRIES,
        help=f"Retries per failed page before giving up (default: {DEFAULT_MAX_PAGE_RETRIES}).",
    )
    parser.add_argument(
        "--fetch-workers",
        type=int,
        default=DEFAULT_FETCH_WORKERS,
        help=f"Parallel shards to fetch runs with (default: {DEFAULT_FETCH_WORKERS}); "
        "pass 1 to fetch sequentially.",
    )
    parser.add_argument(
        "--json_filename",
        type=str,
        default=None,
        help="Output JSON file path (default: {project_name}_eval_metrics.json)",
    )

    args = parser.parse_args()
    all_metrics = (
        list(FT_EVAL_TASKS.keys()) if args.finetune else list(EVAL_TASKS.keys())
    )
    all_metrics.extend(EMBEDDING_EVAL_TASKS.keys())
    all_metrics.extend(EXTRA_EVAL_TASKS)

    if args.per_partition:
        if not args.run_prefix:
            parser.error("--per-partition requires run_prefix to be specified")
        print("Getting max metrics per dataset partition (excluding default)...")
        partition_metrics = get_max_metrics_per_partition(
            args.project_name,
            args.run_prefix,
            args.wandb_timeout,
            args.per_page,
            args.max_retries,
            args.fetch_workers,
        )

        print("\nResults per partition:")
        rows = []  # for CSV: partition, metric, value
        for partition in PARTITIONS:
            if partition in partition_metrics:
                print(f"\n{partition}:")
                for metric in all_metrics:
                    # Try original name
                    key = f"eval/{metric}"
                    val = partition_metrics[partition].get(key)
                    name_for_print = metric
                    # Fallback with underscore variant
                    if val is None:
                        metric_alt = metric.replace("-", "_")
                        key_alt = f"eval/{metric_alt}"
                        val = partition_metrics[partition].get(key_alt)
                        name_for_print = metric_alt if val is not None else metric
                    # also try the segmentation suffixes
                    if val is None:
                        metric_alt = f"{metric}/miou"
                        key_alt = f"eval/{metric_alt}"
                        val = partition_metrics[partition].get(key_alt)
                        name_for_print = metric_alt if val is not None else metric

                    if val is None:
                        print(f"  {metric}: not found")
                        rows.append((partition, metric, "not found"))
                    else:
                        print(f"  {name_for_print}: {val}")
                        rows.append((partition, name_for_print, val))
            else:
                print(f"\n{partition}: no runs found")

        with open(args.output_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["partition", "metric", "value"])
            writer.writerows(rows)
        print(f"\nPer-partition metrics written to {args.output_file}")

    else:
        print(f"Running with the following arguments: {args}")
        run_groups = get_run_groups(
            args.project_name,
            args.run_prefix,
            args.group_baseline_model_and_size,
            args.keep_steps_separate,
            args.wandb_timeout,
            args.per_page,
            args.max_retries,
            args.fetch_workers,
        )
        group_metrics, group_test_metrics, group_max_runs_per_metric = (
            get_max_metrics_grouped(
                run_groups,
                args.get_test_metrics,
                args.average_seeds,
                args.seed,
            )
        )
        # print(group_max_runs_per_metric)
        if args.json_filename:
            serialize_max_settings_per_group(
                args.json_filename, group_max_runs_per_metric
            )

        def _print_task_metrics(
            metrics: dict[str, float], prefix: str, task_name: str
        ) -> None:
            """Print all sub-metrics for a task."""
            task_name_alt = task_name.replace("-", "_")
            task_prefix = f"{prefix}/{task_name}/"
            task_prefix_alt = f"{prefix}/{task_name_alt}/"
            sub_metrics = {
                k: v
                for k, v in metrics.items()
                if (k.startswith(task_prefix) or k.startswith(task_prefix_alt))
                and "/f1_class_" not in k  # skip per-class f1 (too verbose)
            }
            if sub_metrics:
                for k in sorted(sub_metrics):
                    # Extract just the metric name after the task
                    metric_name = k.split("/")[-1]
                    print(f"  {task_name}/{metric_name}: {sub_metrics[k]}")
            else:
                # Fall back to eval/{task} (pre-PR#504 runs without sub-metrics).
                # Tasks with no result for this group are skipped silently.
                for name in (task_name, task_name_alt):
                    k = f"{prefix}/{name}"
                    if k in metrics:
                        print(f"  {name}: {metrics[k]}")
                        return

        print("\nFinal Results:")
        for group_name, metrics in group_metrics.items():
            print(f"\n{group_name}:")
            for metric in all_metrics:
                _print_task_metrics(metrics, "eval", metric)
        if args.get_test_metrics:
            print("\nFinal Test Results:")
            for group_name, metrics in group_test_metrics.items():
                print(f"\n{group_name}:")
                for metric in all_metrics:
                    _print_task_metrics(metrics, "eval/test", metric)

        # Save to CSV
        if args.output:
            output_csv = args.output
            test_output_csv = args.output.replace(".csv", "_test.csv")
        elif args.run_prefix:
            output_csv = f"{args.run_prefix}_eval_metrics.csv"
            test_output_csv = f"{args.run_prefix}_eval_metrics_test.csv"
        else:
            output_csv = f"{args.project_name}_eval_metrics.csv"
            test_output_csv = f"{args.project_name}_eval_metrics_test.csv"
        save_metrics_to_csv(group_metrics, output_csv)
        if args.get_test_metrics:
            save_metrics_to_csv(group_test_metrics, test_output_csv)
