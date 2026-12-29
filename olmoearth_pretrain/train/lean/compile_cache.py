"""Start-up of the compiled lean step: compile caches and compile statistics.

Opt-in start-up savings for the lean step's compiled code (per-block compile, the
compiled glue of every bucket, the compiled pooler and Muon update), each reusing work a
previous run cached instead of redoing it at every start:

* :func:`allow_custom_autograd_in_aot_cache`: graphs that trace a custom
  ``torch.autograd.Function`` (the flash-attention wrappers) skip the AOTAutograd cache by
  default (``torch._functorch.config.autograd_cache_allow_custom_autograd_functions``),
  so every start re-traces their joint graph and partitions it. With it they hit the
  cache like any other graph (the function's forward and backward are traced into the
  graph as subgraphs, so the cache key covers them).
* :func:`cache_graphs_with_aliased_outputs`: graphs that return a view of an input
  (e.g. a ``rearrange`` of the location tokens) cannot be saved to the AOTAutograd
  cache with torch's view replay; rebuilding those outputs with ``as_strided`` lets
  them be cached.
* :func:`reuse_cached_coordesc_configs`: with coordinate-descent tuning
  (``FR_BLOCK_COMPILE=cdt``) torch 2.9 tunes ~160 kernels again at every start: a
  statically launched kernel loaded from the FX graph cache keeps a cached best config
  (``CachingAutotuner.recheck_autotune_cache``) only when it had several, and then
  without its found-by-coordesc mark, so ``run`` tunes it anew. The patch gives every
  such kernel the config a previous run's tuning saved (``*.best_config``), as the
  cold-compile path does, instead of a fresh tuning's.
* :class:`MegaCache`: a cache directory on a network file system is read file by file
  (thousands of small reads per start, slow when many jobs read it at once). The mega
  cache keeps what one run configuration needs in ONE file: the compiled artifacts
  (PyTorch's "mega-cache", :func:`torch.compiler.save_cache_artifacts`) plus the Triton
  binaries compiled outside them (coordinate-descent configs). A run that finds the file
  reads it in one go, unpacks it into cache directories on local disk (in a background
  thread while the rest of the start-up runs) and compiles from there; a run that does
  not compiles from the cache directory it was given (``TORCHINDUCTOR_CACHE_DIR``, Triton
  binaries on local disk) and writes the file after its first optimizer step. A file
  that lacks an entry (a code change since it was written) only means that graph
  compiles locally; the run then writes a new file with every entry it used.

:func:`compile_stats` summarizes ``torch._dynamo``'s counters (cache hits, misses and
bypasses of the AOTAutograd and FX graph caches, frames, graph breaks) and
:func:`compile_time_summary` its compile-phase timers, for the start-up log.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import tarfile
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

# The mega-cache file is a tar of the compiled artifacts and the Triton binaries.
_ARTIFACTS_MEMBER = "artifacts.bin"
_TRITON_PREFIX = "triton/"


def compile_stats(top_breaks: int = 6) -> dict[str, Any]:
    """The compile counters so far: cache outcomes, frames, graphs and graph breaks."""
    from torch._dynamo.utils import counters

    def prefixed(group: str, prefix: str) -> dict[str, int]:
        return {
            k[len(prefix) :]: v
            for k, v in counters[group].items()
            if k.startswith(prefix)
        }

    breaks: Counter[str] = counters["graph_break"]
    return {
        "aot_autograd_cache": prefixed("aot_autograd", "autograd_cache_"),
        "fx_graph_cache": prefixed("inductor", "fxgraph_cache_"),
        "coordesc": prefixed("inductor", "lean_coordesc_"),
        "frames": dict(counters["frames"]),
        "unique_graphs": counters["stats"]["unique_graphs"],
        "graph_breaks": sum(breaks.values()),
        "top_graph_breaks": [
            [reason[:160], n] for reason, n in breaks.most_common(top_breaks)
        ],
    }


def compile_time_summary(top: int = 16) -> dict[str, list[float]]:
    """``torch._dynamo``'s compile-phase timers: ``{phase: [calls, total s]}``, top first.

    The phases nest (e.g. ``_compile.compile_inner`` contains the backend's), so their
    totals overlap.
    """
    from torch._dynamo.utils import compilation_time_metrics

    totals = {
        name: [len(values), round(sum(values), 1)]
        for name, values in compilation_time_metrics.items()
    }
    return dict(sorted(totals.items(), key=lambda kv: -kv[1][1])[:top])


def source_digest(roots: Iterable[Path]) -> str:
    """sha256 of every ``*.py`` file under ``roots`` (relative paths and contents)."""
    digest = hashlib.sha256()
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            digest.update(str(path.relative_to(root.parent)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def allow_custom_autograd_in_aot_cache() -> None:
    """Let graphs with custom autograd functions use the AOTAutograd cache (module doc)."""
    import torch._functorch.config as functorch_config

    functorch_config.autograd_cache_allow_custom_autograd_functions = True


def cache_graphs_with_aliased_outputs() -> None:
    """Let graphs that return views of their inputs use the AOTAutograd cache.

    By default AOTAutograd rebuilds such an output by replaying its view ops, from
    metadata that holds a FunctionalTensor, which does not pickle ("view replay is
    currently not compatible with AOTAutogradCache", torch 2.9's functorch config):
    the graph is traced and partitioned again at every start. Without view replay the
    output is rebuilt with ``as_strided`` on the same storage (the same values; its
    backward copies the gradient into place, also the same values).
    """
    import torch._functorch.config as functorch_config

    functorch_config.view_replay_for_aliased_outputs = False


def reuse_cached_coordesc_configs() -> bool:
    """Patch torch 2.9's static-kernel cache load to apply cached coordesc configs.

    See the module docstring. Idempotent; returns False (and patches nothing) on a torch
    other than 2.9, whose code this was written against.
    """
    from torch._inductor.runtime import triton_heuristics as th

    if not torch.__version__.startswith("2.9."):
        logger.warning(
            f"reuse_cached_coordesc_configs: written for torch 2.9, not "
            f"{torch.__version__}; not patched"
        )
        return False
    original = th.CachingAutotuner.recheck_autotune_cache
    if getattr(original, "_lean_coordesc", False):
        return True

    def recheck_autotune_cache(
        self: Any, reload_kernel_from_src: Callable[[], Any]
    ) -> None:
        _reroot_autotune_paths(self)
        original(self, reload_kernel_from_src)
        _apply_cached_coordesc(self, reload_kernel_from_src)

    recheck_autotune_cache._lean_coordesc = True  # type: ignore[attr-defined]
    th.CachingAutotuner.recheck_autotune_cache = recheck_autotune_cache  # type: ignore[method-assign]

    tune = th.CachingAutotuner.coordinate_descent_tuning

    def coordinate_descent_tuning(self: Any, *args: Any, **kwargs: Any) -> Any:
        # The tunings that still run, by the recheck's outcome (compile_stats).
        _count("tuned")
        _count(f"tuned_after_{getattr(self, '_lean_coordesc', 'no_recheck')}")
        if getattr(self, "save_cache_hook", None) is None:
            _count("tuned_without_save_hook")
        return tune(self, *args, **kwargs)

    th.CachingAutotuner.coordinate_descent_tuning = coordinate_descent_tuning  # type: ignore[method-assign]
    return True


def _count(outcome: str) -> None:
    from torch._dynamo.utils import counters

    counters["inductor"][f"lean_coordesc_{outcome}"] += 1


def _reroot_autotune_paths(autotuner: Any) -> None:
    """Point a cache-loaded kernel's autotune paths into this run's cache directory.

    A statically launched kernel loaded from the FX graph cache keeps the paths of the
    run that compiled it (its source file, its ``*.best_config``), possibly in another
    cache directory; its entries live at the same ``<xx>/<name>`` under every cache
    directory (``AutotuneCacheArtifact`` keys them so), so read and write them here.
    """
    from torch._inductor.runtime.cache_dir_utils import cache_dir

    def here(path: str) -> str:
        return os.path.join(cache_dir(), *path.split(os.sep)[-2:])

    if autotuner.filename is not None:
        autotuner.filename = here(autotuner.filename)
    cache = getattr(autotuner.save_cache_hook, "__self__", None)
    local = getattr(cache, "local_cache", None)
    if local is not None:
        cache.local_cache = (local[0], here(local[1]))


def _apply_cached_coordesc(
    autotuner: Any, reload_kernel_from_src: Callable[[], Any]
) -> None:
    """Give a static kernel with one config left its cached coordesc config, if any.

    After ``recheck_autotune_cache``, a kernel compiled with one config, or one whose
    cached best config was among its several, has one config left, not marked as
    found by coordesc, so ``run`` would tune it again. The kernel's own autotune cache
    (the one its tuning saves to, ``save_cache_hook``, re-rooted by
    :func:`_reroot_autotune_paths`) tells whether a tuning was saved: if so, the kernel
    gets that config (marked, or compiled when it is another one), as the cold-compile
    path does. The read records the entry as a compile artifact (``LocalAutotuneCache``
    does on a hit), so a :class:`MegaCache` file carries it.
    """
    from torch._dynamo.utils import dynamo_timed
    from torch._inductor.runtime.autotune_cache import _load_cached_autotuning
    from torch._inductor.runtime.runtime_utils import triton_config_to_hashable

    meta = autotuner.inductor_meta

    def outcome(name: str) -> None:
        autotuner._lean_coordesc = name
        _count(f"recheck_{name}")

    if not meta.get("coordinate_descent_tuning"):
        return
    if len(autotuner.compile_results) != 1:
        outcome("several_configs")
        return
    config = autotuner.compile_results[0].config
    if getattr(config, "found_by_coordesc", False):
        outcome("already_tuned")
        return
    cache = getattr(autotuner.save_cache_hook, "__self__", None)
    local = getattr(cache, "local_cache", None)
    if local is None or meta.get("force_disable_caches", False):
        outcome("no_cache")
        return
    backend, path = local
    try:
        data = backend.get(path)
    except Exception:  # noqa: BLE001 - an unreadable entry: tune as without the patch
        logger.warning(f"reuse_cached_coordesc_configs: cannot read {path}")
        outcome("unreadable")
        return
    if not isinstance(data, dict):
        outcome("no_entry")
        return
    best = _load_cached_autotuning(dict(data), cache.configs_hash, [config], meta)
    if best is None or not getattr(best, "found_by_coordesc", False):
        outcome("entry_not_coordesc")
        return
    if triton_config_to_hashable(best) == triton_config_to_hashable(config):
        config.found_by_coordesc = True
        outcome("applied")
        return
    with dynamo_timed("CachingAutotuner.slow_precompile_config"):
        if autotuner.fn.fn is None:
            autotuner.fn = reload_kernel_from_src().fn
        autotuner.compile_results = [autotuner._precompile_config(best)]
    outcome("applied_recompiled")


# Kernel hashes whose Triton binaries came out of a compiled artifact's bundle
# (TritonBundler.read_and_emit), i.e. that a mega-cache file already carries.
_BUNDLED_KERNELS: set[str] = set()


def _track_bundled_kernels() -> None:
    """Record the kernels Inductor's Triton bundles emit (idempotent)."""
    from torch._inductor.triton_bundler import TritonBundler

    original = TritonBundler.read_and_emit
    if getattr(original, "_lean_tracked", False):
        return

    def read_and_emit(bundle: Any) -> Any:
        _BUNDLED_KERNELS.update(a.kernel_hash for a in bundle.kernel_artifacts)
        return original(bundle)

    read_and_emit._lean_tracked = True  # type: ignore[attr-defined]
    TritonBundler.read_and_emit = staticmethod(read_and_emit)  # type: ignore[method-assign]


class MegaCache:
    """One file with the compiled code of one run configuration (see the module doc).

    ``path``: the file (its name should carry what changes the compiled graphs: torch /
    Triton versions, the code, the compile options; Inductor's own keys still decide
    every hit, so a stale file costs compile time, never correctness). ``local_dir``:
    the local-disk directory it is unpacked into (the Inductor cache when the file is
    loaded; its ``triton`` subdirectory is Triton's cache either way).

    :meth:`start_load` (before anything compiles): points ``TRITON_CACHE_DIR`` at
    ``<local_dir>/triton`` and, if the file exists, ``TORCHINDUCTOR_CACHE_DIR`` at
    ``local_dir`` and unpacks the file there in a background thread; :meth:`wait` joins
    it (before the first compile). A file that cannot be read leaves the Inductor cache
    directory as it was. :meth:`save` (once every graph of the run has compiled): writes
    the file when it was not loaded or the run compiled a graph it lacked (in a
    background thread, via a temporary file and an atomic rename).
    """

    def __init__(self, path: str | Path, local_dir: str | Path) -> None:
        """Set the file and the local directory; nothing is read yet."""
        self.path = Path(path)
        # One directory per file: runs of other keys on the same disk do not mix in.
        self.local_dir = Path(local_dir) / self.path.stem
        self.triton_dir = self.local_dir / "triton"
        self.started = False
        self.loaded = False
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._previous_dir: str | None = None
        self._load_info: dict[str, Any] = {}

    def start_load(self) -> bool:
        """Start unpacking the file into ``local_dir``; False if there is none."""
        self.started = True
        # The caches' modules, imported here rather than by both threads at once.
        import torch._functorch._aot_autograd.autograd_cache  # noqa: F401
        import torch._inductor.codecache  # noqa: F401
        import torch._inductor.runtime.autotune_cache  # noqa: F401

        _track_bundled_kernels()
        if "TRITON_CACHE_DIR" in os.environ:
            logger.warning(
                f"mega-cache: TRITON_CACHE_DIR={os.environ['TRITON_CACHE_DIR']} "
                f"replaced by {self.triton_dir}"
            )
        self.triton_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(self.triton_dir)
        if not self.path.is_file():
            logger.info(
                f"mega-cache: no {self.path}; compiling from "
                f"{os.environ.get('TORCHINDUCTOR_CACHE_DIR', '(default)')}, the file "
                "is written after the first step"
            )
            return False
        self._previous_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(self.local_dir)
        self._thread = threading.Thread(
            target=self._load, name="mega-cache-load", daemon=True
        )
        self._thread.start()
        return True

    def _load(self) -> None:
        start = time.monotonic()
        try:
            with tarfile.open(self.path) as tar:
                members = tar.getmembers()
                triton = [m for m in members if m.name.startswith(_TRITON_PREFIX)]
                tar.extractall(self.local_dir, members=triton, filter="data")
                extracted = tar.extractfile(_ARTIFACTS_MEMBER)
                assert extracted is not None
                data = extracted.read()
            read_s = time.monotonic() - start
            info = torch.compiler.load_cache_artifacts(data)
            if info is None:  # torch logs and swallows a deserialization error
                raise ValueError(f"no compile artifacts in {self.path}")
            self._load_info = {
                "mib": round(self.path.stat().st_size / 2**20, 1),
                "read_s": round(read_s, 1),
                "unpack_s": round(time.monotonic() - start - read_s, 1),
                "artifacts": _artifact_counts(info),
                "triton_files": sum(m.isfile() for m in triton),
            }
        except BaseException as exc:  # noqa: BLE001 - reported (and undone) in wait()
            self._error = exc

    def wait(self) -> None:
        """Join the background load; on a failed load, restore the cache directory."""
        if self._thread is None:
            return
        start = time.monotonic()
        self._thread.join()
        self._thread = None
        if self._error is not None:
            if self._previous_dir is None:
                os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
            else:
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = self._previous_dir
            logger.warning(
                f"mega-cache: loading {self.path} failed ({self._error!r}); compiling "
                f"from {self._previous_dir or '(default)'}"
            )
            return
        self.loaded = True
        logger.info(
            f"mega-cache: {self.path} unpacked into {self.local_dir} "
            f"({self._load_info}; waited {time.monotonic() - start:.1f}s for it)"
        )

    def save(self, force: bool = False) -> threading.Thread | None:
        """Write the file in a background thread if needed; returns the thread or None.

        Needed when the file was not loaded, or the run missed the cache for a graph
        or tuned a kernel (the file lacked it). ``force``: write anyway. Graphs that
        compile after this call are in no file (the lean step compiles none).
        """
        stats = compile_stats()
        misses = (
            stats["fx_graph_cache"].get("miss", 0)
            + stats["aot_autograd_cache"].get("miss", 0)
            + stats["coordesc"].get("tuned", 0)
        )
        if self.loaded and not misses and not force:
            logger.info(f"mega-cache: {self.path} had every graph; not rewritten")
            return None
        result = torch.compiler.save_cache_artifacts()
        if result is None:
            logger.warning("mega-cache: no compile artifacts recorded; nothing written")
            return None
        data, info = result
        counts = _artifact_counts(info)
        # The Triton binaries no compiled artifact carries (compiled in this process,
        # e.g. coordinate-descent configs); the bundled ones come back from the bundles.
        kernels = sorted(
            d.name
            for d in self.triton_dir.iterdir()
            if d.is_dir()
            and not d.name.startswith("tmp.")
            and d.name not in _BUNDLED_KERNELS
        )

        def write() -> None:
            start = time.monotonic()
            tmp: Path | None = None
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # A unique name: several first runs of a key may write at once.
                fd, name = tempfile.mkstemp(
                    prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
                )
                os.close(fd)
                tmp = Path(name)
                with tarfile.open(tmp, "w") as tar:
                    member = tarfile.TarInfo(_ARTIFACTS_MEMBER)
                    member.size = len(data)
                    tar.addfile(member, io.BytesIO(data))
                    for name in kernels:
                        tar.add(self.triton_dir / name, f"{_TRITON_PREFIX}{name}")
                os.replace(tmp, self.path)
            except OSError as exc:
                logger.warning(f"mega-cache: writing {self.path} failed: {exc!r}")
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
                return
            logger.info(
                f"mega-cache: wrote {self.path} "
                f"({self.path.stat().st_size / 2**20:.1f} MiB: {counts}, "
                f"{len(kernels)} Triton kernels) in {time.monotonic() - start:.1f}s"
            )

        thread = threading.Thread(target=write, name="mega-cache-save", daemon=True)
        thread.start()
        return thread


def _artifact_counts(info: Any) -> dict[str, int]:
    """Artifacts per type of a :class:`torch.compiler._cache.CacheInfo`."""
    return {kind: len(keys) for kind, keys in info.artifacts.items() if keys}
