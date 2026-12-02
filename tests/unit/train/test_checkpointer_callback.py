"""Unit tests for OlmoEarthCheckpointerCallback."""

import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

from olmo_core.train.callbacks import CheckpointerCallback

from olmoearth_pretrain.train.callbacks import OlmoEarthCheckpointerCallback


class _FakeTrainer:
    """Async saves that finish on another thread, then record a metric slowly.

    Mirrors ``Trainer.save_checkpoint_async``: the trainer registers a done-callback
    on the save future that records a metric.
    """

    def __init__(self) -> None:
        self.global_step = 30000
        self.metric_recorded = False
        self.checkpointer = SimpleNamespace(dir_is_checkpoint=lambda path: True)

    def save_checkpoint_async(self, ephemeral: bool = False) -> tuple[str, Future]:
        future: Future = Future()

        def record_metric(_: Future) -> None:
            time.sleep(0.5)
            self.metric_recorded = True

        future.add_done_callback(record_metric)
        threading.Timer(0.05, future.set_result, args=(None,)).start()
        return "/tmp/step30000", future


def _save_and_await(callback: CheckpointerCallback) -> _FakeTrainer:
    trainer = _FakeTrainer()
    callback.trainer = trainer  # type: ignore[assignment]
    callback._save_checkpoint(save_async=True)
    callback._await_last_checkpoint()
    return trainer


def test_stock_checkpointer_returns_before_save_callbacks_finish() -> None:
    """The race being worked around: awaiting returns before the metric is recorded."""
    trainer = _save_and_await(CheckpointerCallback())
    assert not trainer.metric_recorded


def test_checkpointer_waits_for_save_callbacks() -> None:
    """Awaiting the last checkpoint also waits for the trainer's done-callback."""
    callback = OlmoEarthCheckpointerCallback()
    trainer = _save_and_await(callback)
    assert trainer.metric_recorded
    assert callback._future is None
    assert callback._callbacks_done is None


def test_checkpointer_sync_save_is_unchanged() -> None:
    """Synchronous saves register nothing extra."""
    trainer = _FakeTrainer()
    trainer.save_checkpoint = lambda ephemeral=False: "/tmp/step30000"  # type: ignore[attr-defined]
    callback = OlmoEarthCheckpointerCallback()
    callback.trainer = trainer  # type: ignore[assignment]
    assert callback._save_checkpoint(save_async=False) == "/tmp/step30000"
    assert callback._future is None
    assert callback._callbacks_done is None
    assert callback._await_last_checkpoint() is None
