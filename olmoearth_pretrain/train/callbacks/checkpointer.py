"""Checkpointer callback that waits for async-save bookkeeping before continuing."""

import threading
from concurrent.futures import Future
from dataclasses import dataclass, field

from olmo_core.train.callbacks import CheckpointerCallback


@dataclass
class OlmoEarthCheckpointerCallback(CheckpointerCallback):
    """``CheckpointerCallback`` that also waits for the async save's done-callbacks.

    For an async save, olmo-core's trainer registers a done-callback on the save
    future that records ``checkpoint/save_async_duration_s`` and runs every
    callback's ``post_checkpoint_saved``. ``CheckpointerCallback`` only waits on
    ``future.result()``, which returns before the future's done-callbacks run. When
    the final step is also a checkpoint step, the last save is async, and ranks can
    reach the trainer's shutdown before that metric is recorded. ``_log_metrics``
    returns early on ranks with no metrics while the others enter the metrics
    reduction, and the job hangs after training.

    Done-callbacks run in registration order, so an event set by a callback
    registered after the trainer's is only set once the trainer's has finished.
    Waiting on it whenever the last checkpoint is awaited makes every rank record the
    metric before shutdown.
    """

    _callbacks_done: threading.Event | None = field(
        default=None, init=False, repr=False
    )

    def _save_checkpoint(
        self, save_async: bool | None = None, ephemeral: bool = False
    ) -> str:
        path = super()._save_checkpoint(save_async=save_async, ephemeral=ephemeral)
        future = self._future
        if future is not None:
            done = threading.Event()
            future.add_done_callback(lambda _: done.set())
            self._callbacks_done = done
        return path

    def _await_last_checkpoint(self, blocking: bool = True) -> Future | None:
        done = self._callbacks_done
        future = super()._await_last_checkpoint(blocking=blocking)
        if future is not None:
            if done is not None:
                done.wait()
            self._callbacks_done = None
        return future
