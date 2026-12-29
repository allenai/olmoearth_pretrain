"""Start-up options: the compile caches of ``lean.compile_cache`` and the recipes' reserve.

None of them may change what a compiled graph computes: a mega-cache file only moves
where the Inductor and AOTAutograd cache entries are read from, and the custom-autograd
AOTAutograd cache returns the graph a re-trace compiles. CPU Inductor stands in for the
GPU here; the coordinate-descent patch needs Triton (checked in the GPU jobs, see
``research/startup.md`` of fast_short).
"""

import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest
import torch
from torch._dynamo.utils import counters

from olmoearth_pretrain.train.lean import compile_cache
from olmoearth_pretrain.train.lean.compile_cache import MegaCache
from tests.unit.train.test_lean_accum import FAST_RECIPE


def _recipe() -> tuple[Any, Any]:
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_common as lc
    import recipe_common as rc

    return lc, rc


# ------------------------------------------------------------------ reserve, step 0


def test_reserve_and_watchdog_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR_RESERVE_S: default 240 with the 60/30/150 s watchdog; smaller scales down."""
    _, rc = _recipe()
    monkeypatch.delenv("FR_RESERVE_S", raising=False)
    assert rc.reserve_s() == rc.RESERVE_S == 240
    assert rc.watchdog_timeouts(240.0) == {
        "watchdog_grace_s": rc.WATCHDOG_GRACE_S,
        "watchdog_lock_timeout_s": rc.WATCHDOG_LOCK_TIMEOUT_S,
        "watchdog_save_timeout_s": 240.0 - 60.0 - 30.0,
    }
    monkeypatch.setenv("FR_RESERVE_S", "60")
    assert rc.reserve_s() == 60.0
    assert rc.watchdog_timeouts(60.0) == {
        "watchdog_grace_s": 15.0,
        "watchdog_lock_timeout_s": 7.5,
        "watchdog_save_timeout_s": 37.5,
    }
    for bad in ("0", "-5"):
        monkeypatch.setenv("FR_RESERVE_S", bad)
        with pytest.raises(ValueError, match="FR_RESERVE_S"):
            rc.reserve_s()


def test_trainer_reserve_and_step0_save(monkeypatch: pytest.MonkeyPatch) -> None:
    """The budget callback takes FR_RESERVE_S; FR_SKIP_STEP0_SAVE drops the step-0 save."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench

    lc, rc = _recipe()
    for name in (
        "FR_RESERVE_S",
        "FR_SKIP_STEP0_SAVE",
        "FR_BUDGET_WATCHDOG",
        "FR_CHAIN_TOTAL_S",
        "FR_EMA",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FR_BUDGET_S", "1800")
    common = lean_bench.common_components("t")
    module = "scripts/fast_recipe/lean_v13_small.py"
    config = lc.build_trainer_config(common, module)
    assert config.callbacks["time_budget"].reserve_s == 240.0
    assert config.callbacks["checkpointer"].pre_train_checkpoint is None
    monkeypatch.setenv("FR_RESERVE_S", "60")
    monkeypatch.setenv("FR_SKIP_STEP0_SAVE", "1")
    config = lc.build_trainer_config(common, module)
    callback = config.callbacks["time_budget"]
    assert (callback.budget_s, callback.reserve_s) == (1800.0, 60.0)
    assert (
        callback.watchdog_grace_s,
        callback.watchdog_lock_timeout_s,
        callback.watchdog_save_timeout_s,
    ) == (15.0, 7.5, 37.5)
    assert config.callbacks["checkpointer"].pre_train_checkpoint is False
    monkeypatch.setenv("FR_BUDGET_WATCHDOG", "0")
    config = lc.build_trainer_config(common, module)
    assert config.callbacks["time_budget"].watchdog_grace_s is None


# ------------------------------------------------------------------ mega-cache key


def test_mega_cache_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Off by default; the key ignores seeds and run identity, not the recipe's env."""
    lc, _ = _recipe()
    monkeypatch.delenv("FR_MEGA_CACHE", raising=False)
    assert lc.mega_cache_path() is None
    monkeypatch.setenv("FR_MEGA_CACHE", str(tmp_path))
    monkeypatch.setenv("FR_ARGS", "--train_module.optim_config.lr=0.0003")
    monkeypatch.setenv("FR_RUN_NAME", "a")
    path = lc.mega_cache_path()
    assert path is not None and Path(path).parent == tmp_path
    assert path.endswith(".tar")
    parts = json.loads(Path(path).with_suffix(".json").read_text())
    assert parts["torch"] == torch.__version__
    assert "FR_RUN_NAME" not in parts["env"] and "FR_MEGA_CACHE" not in parts["env"]
    monkeypatch.setenv("FR_RUN_NAME", "b")
    monkeypatch.setenv(
        "FR_ARGS",
        "--train_module.optim_config.lr=0.0003 --init_seed=7 --data_loader.seed=7",
    )
    monkeypatch.setenv("FR_RESERVE_S", "60")
    assert lc.mega_cache_path() == path
    # Options that change no compiled graph: init-only, sampling-only, LR and warmup.
    monkeypatch.setenv(
        "FR_ARGS",
        "--train_module.optim_config.lr=0.0009 --init_seed=7 "
        "--train_module.scheduler.warmup=500",
    )
    monkeypatch.setenv("FR_MIMETIC_INIT", "1")
    monkeypatch.setenv("FR_MIMETIC_INIT_SCOPE", "encoder,pooler")
    monkeypatch.setenv("FR_PATCH_EMBED_INIT", "pca")
    monkeypatch.setenv("FR_LEAN_CURRICULUM", "coarse_to_fine")
    monkeypatch.setenv("FR_MUON_LR", "0.001")
    assert lc.mega_cache_path() == path
    # Extra rows: the shares are left out, not the sources.
    monkeypatch.setenv("FR_LEAN_EXTRA_ROWS", "eucrop:0.35,tropics=/d/tp:0.05")
    with_extra = lc.mega_cache_path()
    assert with_extra != path
    monkeypatch.setenv("FR_LEAN_EXTRA_ROWS", "eucrop:0.5, tropics=/d/tp:0.1")
    assert lc.mega_cache_path() == with_extra
    parts = json.loads(Path(with_extra).with_suffix(".json").read_text())
    assert parts["env"]["FR_LEAN_EXTRA_ROWS"] == "eucrop,tropics=/d/tp"
    monkeypatch.setenv("FR_LEAN_EXTRA_ROWS", "eucrop:0.5")
    assert lc.mega_cache_path() != with_extra
    monkeypatch.delenv("FR_LEAN_EXTRA_ROWS")
    # What changes the graphs stays in the key.
    monkeypatch.setenv("FR_ARGS", "--data_loader.global_batch_size=128")
    assert lc.mega_cache_path() != path
    monkeypatch.delenv("FR_ARGS")
    monkeypatch.setenv("FR_LEAN_BUCKETS", "v13_like")
    assert lc.mega_cache_path() != path


# ------------------------------------------------------------------ compiled caches


@pytest.fixture
def fresh_compile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """An empty Inductor cache dir, no in-memory compile state, counters at zero."""
    from torch._inductor.utils import clear_caches
    from torch.compiler._cache import CacheArtifactManager

    def reset() -> None:
        torch._dynamo.reset()
        clear_caches()
        CacheArtifactManager.clear()
        counters.clear()
        compile_cache._FALLBACK_DIR = None

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.setattr(torch._inductor.config, "fx_graph_cache", True)
    monkeypatch.setattr(torch._functorch.config, "enable_autograd_cache", True)
    reset()
    yield reset
    reset()


def _train_step(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (torch.tanh(x @ w) * 2.0).square().mean()


def _compiled_grad(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    w = w.detach().requires_grad_()
    torch.compile(_train_step, dynamic=False)(x, w).backward()
    assert w.grad is not None
    return w.grad


def test_mega_cache_roundtrip(fresh_compile: Any, tmp_path: Path) -> None:
    """A run without the file writes it; the next loads it and hits on local disk."""
    x, w = torch.randn(8, 4), torch.randn(4, 3)
    path = tmp_path / "blob.tar"
    first = MegaCache(path, tmp_path / "local1")
    assert not first.start_load()
    first.wait()
    expected = _compiled_grad(x, w)
    assert counters["inductor"]["fxgraph_cache_miss"] > 0
    thread = first.save()
    assert thread is not None
    thread.join()
    with tarfile.open(path) as tar:
        assert compile_cache._ARTIFACTS_MEMBER in tar.getnames()
    assert path.stat().st_mode & 0o777 == 0o644  # readable by every user

    fresh_compile()
    second = MegaCache(path, tmp_path / "local2")
    assert second.start_load()
    second.wait()
    assert second.loaded
    # One local directory per file (its stem).
    assert Path(torch._inductor.runtime.cache_dir_utils.cache_dir()) == (
        tmp_path / "local2" / "blob"
    )
    got = _compiled_grad(x, w)
    assert counters["aot_autograd"]["autograd_cache_hit"] > 0
    assert counters["inductor"]["fxgraph_cache_miss"] == 0
    assert torch.equal(got, expected)
    assert second.save() is None  # every graph was in the file
    # Kernels tuned again at every start are no reason to rewrite it ...
    counters["inductor"]["lean_coordesc_tuned"] += 8
    assert second.save() is None
    # ... a graph the run compiled is.
    counters["inductor"]["fxgraph_cache_miss"] += 1
    thread = second.save()
    assert thread is not None
    thread.join()


def test_mega_cache_removes_stale_temporary_files(tmp_path: Path) -> None:
    """A cut-off writer's temporary file older than STALE_TEMP_S goes at the next start."""
    import time

    stale = tmp_path / ".blob.tar.old123.tmp"
    fresh = tmp_path / ".blob.tar.new456.tmp"
    other = tmp_path / ".notes.tmp"
    for f in (stale, fresh, other):
        f.write_bytes(b"partial")
    old = time.time() - compile_cache.STALE_TEMP_S - 60
    os.utime(stale, (old, old))
    os.utime(other, (old, old))
    cache = MegaCache(tmp_path / "blob.tar", tmp_path / "local")
    assert not cache.start_load()
    assert not stale.exists() and fresh.exists() and other.exists()


def _other_step(x: torch.Tensor) -> torch.Tensor:
    return (torch.cos(x) + 1.0).sum()


def test_mega_cache_falls_back_to_the_shared_dir(
    fresh_compile: Any, tmp_path: Path
) -> None:
    """A graph the file lacks is read from the directory the file replaces, not compiled."""
    x, w = torch.randn(8, 4), torch.randn(4, 3)
    path = tmp_path / "blob.tar"
    first = MegaCache(path, tmp_path / "local1")
    assert not first.start_load()
    _compiled_grad(x, w)
    thread = first.save()
    assert thread is not None
    thread.join()
    # Another graph, compiled into the shared directory only (not in the file).
    fresh_compile()
    expected = torch.compile(_other_step, dynamic=False)(x)
    fresh_compile()
    second = MegaCache(path, tmp_path / "local2")
    assert second.start_load()
    second.wait()
    got = torch.compile(_other_step, dynamic=False)(x)
    assert torch.equal(got, expected)
    stats = compile_cache.compile_stats()
    assert stats["fx_graph_cache"].get("miss", 0) == 0
    assert stats["fallback_hits"] > 0


def test_mega_cache_default_local_dir(tmp_path: Path) -> None:
    """Without a local directory: ``lean_mega_cache/<stem>`` in the temporary directory."""
    import tempfile

    cache = MegaCache(tmp_path / "blob.tar")
    assert cache.local_dir == Path(tempfile.gettempdir()) / "lean_mega_cache" / "blob"
    assert not cache.started  # nothing read or created yet


@pytest.mark.parametrize("content", ["not a tar", "garbage artifacts"])
def test_mega_cache_unreadable_file_falls_back(
    fresh_compile: Any, tmp_path: Path, content: str
) -> None:
    """A corrupt file leaves the cache dir as it was (and the run compiles there).

    Triton binaries unpacked before the failure are removed: Triton's directory is
    empty, as without a file.
    """
    path = tmp_path / "blob.tar"
    if content == "not a tar":
        path.write_bytes(b"not a tar")
    else:
        import io

        with tarfile.open(path, "w") as tar:
            binary = tarfile.TarInfo(f"{compile_cache._TRITON_PREFIX}abc/k.cubin")
            binary.size = 4
            tar.addfile(binary, io.BytesIO(b"cubi"))
            member = tarfile.TarInfo(compile_cache._ARTIFACTS_MEMBER)
            member.size = 7
            tar.addfile(member, io.BytesIO(b"garbage"))
    cache = MegaCache(path, tmp_path / "local")
    assert cache.start_load()
    cache.wait()
    assert not cache.loaded
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(tmp_path / "inductor")
    assert os.environ["TRITON_CACHE_DIR"] == str(cache.triton_dir)
    assert cache.triton_dir.is_dir() and not any(cache.triton_dir.iterdir())


class _Scale(torch.autograd.Function):
    """A custom autograd function (as the flash-attention wrappers are)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return x * 3.0

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        return grad * 3.0


def _custom_step(x: torch.Tensor) -> torch.Tensor:
    return _Scale.apply(torch.sin(x)).sum()


@pytest.mark.parametrize("allow", [False, True])
def test_custom_autograd_aot_cache(
    fresh_compile: Any, monkeypatch: pytest.MonkeyPatch, allow: bool
) -> None:
    """Custom autograd graphs bypass the AOTAutograd cache unless allowed; same grads."""
    monkeypatch.setattr(
        torch._functorch.config, "autograd_cache_allow_custom_autograd_functions", False
    )
    if allow:
        compile_cache.allow_custom_autograd_in_aot_cache()
    grads = []
    for _ in range(2):
        x = torch.linspace(-1.0, 1.0, 16).requires_grad_()
        torch.compile(_custom_step, dynamic=False)(x).backward()
        assert x.grad is not None
        grads.append(x.grad)
        torch._dynamo.reset()
    aot = counters["aot_autograd"]
    if allow:
        assert aot["autograd_cache_bypass"] == 0 and aot["autograd_cache_hit"] == 1
    else:
        assert aot["autograd_cache_bypass"] == 2 and aot["autograd_cache_hit"] == 0
    assert torch.equal(grads[0], grads[1])


# ------------------------------------------------------------------ W&B in the background


class _FakeWandb:
    """The wandb calls the callback makes; ``init`` waits for ``release``."""

    def __init__(self, fail: bool = False) -> None:
        import threading
        from types import SimpleNamespace

        self.release = threading.Event()
        self.fail = fail
        self.run: Any = None
        self.logged: list[int] = []
        self.finished = False
        self.Settings = lambda **kwargs: kwargs
        self._run = SimpleNamespace(id="abc123", path="eai/p/abc123")

    def init(self, **kwargs: Any) -> Any:
        self.release.wait(timeout=30)
        if self.fail:
            raise OSError("no network")
        self.run = self._run
        return self.run

    def log(self, metrics: dict[str, float], step: int) -> None:
        self.logged.append(step)

    def finish(self, exit_code: int = 0, quiet: bool = False) -> None:
        self.finished = True


def _background_callback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake: _FakeWandb
) -> Any:
    from types import SimpleNamespace

    from olmoearth_pretrain.train.callbacks import wandb as wb

    monkeypatch.setattr(wb, "get_rank", lambda: 0)
    monkeypatch.setenv(wb.WANDB_API_KEY_ENV_VAR, "x")
    callback = wb.OlmoEarthWandBCallback(
        enabled=True,
        background_init=True,
        upload_dataset_distribution_pre_train=False,
    )
    callback._wandb = fake
    callback.trainer = SimpleNamespace(save_folder=str(tmp_path))
    return callback


def test_background_wandb_init(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """pre_train returns at once; the run's uses wait for the real init (run id saved)."""
    fake = _FakeWandb()
    callback = _background_callback(monkeypatch, tmp_path, fake)
    callback.pre_train()
    assert fake.run is None  # still initializing, not waited for
    fake.release.set()
    callback.log_metrics(1, {"x": 1.0})
    assert fake.logged == [1]
    assert callback.run is fake.run and callback.run_path == "eai/p/abc123"
    assert (tmp_path / "wandb" / "wandb_runid.txt").read_text() == "abc123"
    callback.close()
    assert fake.finished


def test_background_wandb_init_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed background init raises at every use of the run, not in on_error/close."""
    fake = _FakeWandb(fail=True)
    fake.release.set()
    callback = _background_callback(monkeypatch, tmp_path, fake)
    callback.pre_train()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="background W&B init failed"):
            callback.log_metrics(1, {"x": 1.0})
    callback.on_error(ValueError("boom"))
    callback.close()
    assert not fake.finished


def test_hung_background_wandb_init_does_not_hold_the_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An init still running at the end: close/on_error wait END_OF_RUN_WAIT_S, no finish."""
    import time

    from olmoearth_pretrain.train.callbacks import wandb as wb

    monkeypatch.setattr(wb, "END_OF_RUN_WAIT_S", 0.05)
    fake = _FakeWandb()  # release never set: init hangs (30 s)
    callback = _background_callback(monkeypatch, tmp_path, fake)
    callback.pre_train()
    start = time.monotonic()
    callback.on_error(ValueError("boom"))
    callback.close()
    assert time.monotonic() - start < 5 and not fake.finished
    fake.release.set()


def test_deferred_beaker_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR_WANDB_BACKGROUND swaps the callbacks; Beaker updates wait for its pre_train."""
    import threading

    from olmoearth_pretrain.train.callbacks import wandb as wb

    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench

    lc, _ = _recipe()
    monkeypatch.setenv("FR_WANDB_BACKGROUND", "1")
    monkeypatch.setenv("FR_BUDGET_S", "1800")
    common = lean_bench.common_components("t")
    config = lc.build_trainer_config(common, "scripts/fast_recipe/lean_v13_small.py")
    assert config.callbacks["wandb"].background_init
    beaker = config.callbacks["beaker"]
    assert isinstance(beaker, wb.DeferredBeakerCallback)

    release = threading.Event()
    calls: list[str] = []
    monkeypatch.setattr(
        wb.BeakerCallback,
        "pre_train",
        lambda self: (release.wait(30), calls.append("pre")),
    )
    monkeypatch.setattr(
        wb.BeakerCallback, "post_step", lambda self: calls.append("step")
    )
    monkeypatch.setattr(
        wb.BeakerCallback, "post_train", lambda self: calls.append("end")
    )
    beaker.pre_train()
    beaker.post_step()  # skipped: pre_train still running
    release.set()
    beaker.post_train()
    beaker.post_step()
    assert calls == ["pre", "end", "step"]


def test_deferred_beaker_callback_bounded_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Description updates run in their own thread; post_train never waits past the bound."""
    import threading
    import time
    from types import SimpleNamespace

    from olmoearth_pretrain.train.callbacks import wandb as wb

    monkeypatch.setattr(wb, "END_OF_RUN_WAIT_S", 0.2)
    monkeypatch.setattr(wb, "get_rank", lambda: 0)
    release = threading.Event()
    updates: list[str] = []

    def set_description(self: Any) -> None:
        updates.append(threading.current_thread().name)

    monkeypatch.setattr(wb.BeakerCallback, "_set_description", set_description)
    # The final update: in its own thread, waited for.
    beaker = wb.DeferredBeakerCallback(enabled=True)
    beaker.trainer = SimpleNamespace()
    beaker.post_train()
    assert updates == ["beaker-update"]
    # A hung pre_train (the workload API): post_train gives up, no final update.
    monkeypatch.setattr(wb.BeakerCallback, "pre_train", lambda self: release.wait(30))
    beaker = wb.DeferredBeakerCallback(enabled=True)
    beaker.trainer = SimpleNamespace()
    beaker.pre_train()
    start = time.monotonic()
    beaker.post_train()
    assert time.monotonic() - start < 5 and updates == ["beaker-update"]
    release.set()
    # A hung description update: post_train waits for it at most the bound.
    hang = threading.Event()
    monkeypatch.setattr(
        wb.BeakerCallback, "_set_description", lambda self: hang.wait(30)
    )
    beaker = wb.DeferredBeakerCallback(enabled=True)
    beaker.trainer = SimpleNamespace()
    start = time.monotonic()
    beaker.post_train()
    assert time.monotonic() - start < 5
    assert beaker._update_thread is not None and beaker._update_thread.is_alive()
    hang.set()


# ------------------------------------------------------------------ cached coordesc configs


class _Kernel:
    """The CachingAutotuner attributes the coordesc recheck reads (no Triton launch)."""

    def __init__(self, configs: list[Any], hook: Any, filename: str) -> None:
        from types import SimpleNamespace

        self.inductor_meta = {"coordinate_descent_tuning": True}
        self.filename = filename
        self.compile_results = [SimpleNamespace(config=c) for c in configs]
        self.save_cache_hook = hook
        self.fn = SimpleNamespace(fn=object())
        self.precompiled: list[Any] = []

    def _precompile_config(self, config: Any) -> Any:
        from types import SimpleNamespace

        self.precompiled.append(config)
        return SimpleNamespace(config=config)


@pytest.mark.parametrize("case", ["same", "other", "missing", "moved"])
def test_cached_coordesc_config_is_applied(
    fresh_compile: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A kernel with one config left gets its saved tuning, wherever it was compiled."""
    pytest.importorskip("triton")
    from torch._inductor.runtime import triton_heuristics as th
    from torch._inductor.runtime.autotune_cache import AutotuneCache
    from torch._inductor.runtime.triton_compat import Config
    from torch.compiler._cache import CacheArtifactManager

    configs = [
        Config({"XBLOCK": 64}, num_warps=4),
        Config({"XBLOCK": 128}, num_warps=4),
    ]
    compiled_in = tmp_path / ("elsewhere" if case == "moved" else "inductor")
    source = compiled_in / "ab" / "cabcdef.py"
    source.parent.mkdir(parents=True)
    meta = {"coordinate_descent_tuning": True, "autotune_local_cache": True}
    cache = AutotuneCache.create(meta, str(source), th.hash_configs(configs))
    assert cache is not None
    best = configs[0] if case == "same" else Config({"XBLOCK": 256}, num_warps=8)
    if case != "missing":
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(compiled_in))
        cache.save(best, 1_000_000, found_by_coordesc=True)
        CacheArtifactManager.clear()
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
        if case == "moved":
            # The entry reached this run's cache dir (e.g. from a mega-cache file).
            (tmp_path / "inductor" / "ab").mkdir(parents=True)
            entry = Path(cache.local_cache[1])
            entry.rename(tmp_path / "inductor" / "ab" / entry.name)
    # recheck_autotune_cache left the cached best's own config (or the only one).
    kernel = _Kernel([configs[0]], cache.save, str(source))
    compile_cache._reroot_autotune_paths(kernel)  # as the patched recheck does
    compile_cache._apply_cached_coordesc(kernel, lambda: None)
    outcome = {"same": "applied", "missing": "no_entry"}.get(case, "applied_recompiled")
    assert kernel._lean_coordesc == outcome
    config = kernel.compile_results[0].config
    if case == "missing":
        assert not getattr(config, "found_by_coordesc", False)
        assert not kernel.precompiled
        return
    assert config.found_by_coordesc
    assert (config.kwargs, config.num_warps) == (best.kwargs, best.num_warps)
    assert kernel.precompiled == ([] if case == "same" else [config])
    recorded = CacheArtifactManager._new_cache_artifacts["autotune"]
    assert [a.key for a in recorded] == [
        os.path.join("ab", Path(cache.local_cache[1]).name)
    ]
    assert Path(cache.local_cache[1]).parent == tmp_path / "inductor" / "ab"


def test_fast_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR_FAST_EXIT: os._exit(0) after training; off by default."""
    from olmoearth_pretrain.internal import experiment

    exits: list[int] = []
    monkeypatch.setattr(os, "_exit", exits.append)
    # Not the test session's logging.
    monkeypatch.setattr(experiment.logging, "shutdown", lambda: None)
    monkeypatch.delenv("FR_FAST_EXIT", raising=False)
    experiment._maybe_fast_exit()
    assert exits == []
    monkeypatch.setenv("FR_FAST_EXIT", "1")
    experiment._maybe_fast_exit()
    assert exits == [0]


def test_torch_patches_skip_other_torch_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a torch other than 2.9 the patches warn and leave torch as it is."""
    from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCache
    from torch._inductor.runtime import triton_heuristics as th

    def stub_save(key: str, entry: Any, remote: bool) -> None:
        pass

    monkeypatch.setattr(AOTAutogradCache, "save", staticmethod(stub_save))
    recheck = th.CachingAutotuner.recheck_autotune_cache
    monkeypatch.setattr(torch, "__version__", "2.10.0")
    assert not compile_cache.save_aot_entries_with_symbolic_views()
    assert AOTAutogradCache.save is stub_save
    assert not compile_cache.reuse_cached_coordesc_configs()
    assert th.CachingAutotuner.recheck_autotune_cache is recheck


def test_aot_entries_saved_without_symbolic_view_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pickled without a symbolic view-replay record; the live entry keeps it."""
    from types import SimpleNamespace

    from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCache
    from torch._functorch._aot_autograd.schemas import OutputAliasInfo, OutputType

    seen: list[list[Any]] = []

    def stub_save(key: str, entry: Any, remote: bool) -> None:
        seen.append([i.view_meta_sequence for i in entry.runtime_metadata.output_info])

    monkeypatch.setattr(AOTAutogradCache, "save", staticmethod(stub_save))
    compile_cache.save_aot_entries_with_symbolic_views()

    def info(symbolic: bool | None) -> OutputAliasInfo:
        views = (
            None
            if symbolic is None
            else SimpleNamespace(
                sequence=[SimpleNamespace(has_symbolic_inputs=symbolic)]
            )
        )
        return OutputAliasInfo(
            output_type=OutputType.alias_of_intermediate,
            raw_type=torch.Tensor,
            base_idx=0,
            dynamic_dims=None,
            requires_grad=True,
            view_meta_sequence=views,  # type: ignore[arg-type]
        )

    outputs = [info(True), info(False), info(None)]
    before = [o.view_meta_sequence for o in outputs]
    entry = SimpleNamespace(runtime_metadata=SimpleNamespace(output_info=outputs))
    AOTAutogradCache.save("k", entry, False)
    assert seen == [[None, before[1], None]]
    assert [o.view_meta_sequence for o in outputs] == before
