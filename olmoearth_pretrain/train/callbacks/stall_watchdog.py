"""Diagnostic callback: dump stacks on every rank when a training step stalls."""

import faulthandler
import os
import sys
import threading
import time
from dataclasses import dataclass

from olmo_core.distributed.utils import get_rank
from olmo_core.train.callbacks import Callback

from olmoearth_pretrain.data.dataloader import STALL_DUMP_REQUEST


def _read_kb(path: str, key: str) -> float:
    """GiB for a 'key: N kB' line of a /proc file, or -1."""
    try:
        with open(path) as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return -1.0


def _children(pid: int) -> list[int]:
    """Direct child pids of pid (the dataloader workers, for a rank)."""
    out: list[int] = []
    try:
        for tid in os.listdir(f"/proc/{pid}/task"):
            with open(f"/proc/{pid}/task/{tid}/children") as f:
                out.extend(int(p) for p in f.read().split())
    except OSError:
        pass
    return out


@dataclass
class StallWatchdogCallback(Callback):
    """Report where each rank is when a trainer phase takes too long.

    A thread on every rank checks how long the trainer has been in its current
    phase (loading a batch, the step, the optimizer step, ...). After stall_seconds it
    prints the stacks of all the rank's threads, asks the rank's dataloader workers to
    print theirs (by touching a file they poll; see the dataloader's worker init), and prints memory use.
    """

    stall_seconds: float = 20.0
    repeat_seconds: float = 120.0
    memory_log_seconds: float = 600.0

    def _log(self, msg: str) -> None:
        print(
            f"[stall_watchdog rank={self._rank} step={self._step} "
            f"{time.strftime('%H:%M:%S', time.gmtime())}] {msg}",
            file=sys.stderr,
            flush=True,
        )

    def _memory(self) -> str:
        pid = os.getpid()
        kids = _children(pid)
        kid_rss = sum(max(0.0, _read_kb(f"/proc/{k}/status", "VmRSS")) for k in kids)
        return (
            f"rss={_read_kb(f'/proc/{pid}/status', 'VmRSS'):.1f}G "
            f"children={len(kids)} children_rss={kid_rss:.1f}G "
            f"mem_available={_read_kb('/proc/meminfo', 'MemAvailable'):.0f}G "
            f"fds={len(os.listdir(f'/proc/{pid}/fd'))} "
            f"threads={threading.active_count()}"
        )

    def _enter(self, phase: str) -> None:
        now = time.monotonic()
        elapsed = now - self._since
        if self._dumped:
            self._log(f"phase '{self._phase}' ended after {elapsed:.0f}s")
        self._phase, self._since, self._dumped = phase, now, 0

    def _watch(self) -> None:
        last_memory = 0.0
        while not self._stop.wait(5.0):
            now = time.monotonic()
            phase, elapsed = self._phase, now - self._since
            limit = self.stall_seconds + self._dumped * self.repeat_seconds
            if phase != "idle" and elapsed > limit:
                self._dumped += 1
                self._log(
                    f"STALL in phase '{phase}' for {elapsed:.0f}s; {self._memory()}"
                )
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                sys.stderr.flush()
                with open(STALL_DUMP_REQUEST.format(pid=os.getpid()), "w") as f:
                    f.write(str(time.time()))
            if now - last_memory > self.memory_log_seconds:
                last_memory = now
                self._log(f"memory: {self._memory()}")

    def pre_train(self) -> None:
        """Start the watchdog thread."""
        self._rank = get_rank()
        self._step = 0
        self._phase, self._since, self._dumped = "idle", time.monotonic(), 0
        self._stop = threading.Event()
        threading.Thread(target=self._watch, daemon=True, name="stall_watchdog").start()

    def pre_epoch(self) -> None:
        """Mark the phase."""
        self._enter("epoch_start")

    def pre_load_batch(self) -> None:
        """Mark the phase."""
        self._step = self.step
        self._enter("load_batch")

    def pre_step(self, batch) -> None:  # type: ignore[no-untyped-def]
        """Mark the phase."""
        self._enter("train_batch")

    def pre_optim_step(self) -> None:
        """Mark the phase."""
        self._enter("optim_step")

    def post_train_batch(self) -> None:
        """Mark the phase."""
        self._enter("post_train_batch")

    def post_step(self) -> None:
        """Mark the phase."""
        self._enter("post_step")

    def post_epoch(self) -> None:
        """Mark the phase."""
        self._enter("idle")

    def post_train(self) -> None:
        """Stop the watchdog thread."""
        self._stop.set()

    def on_error(self, exc: BaseException) -> None:
        """Stop the watchdog thread."""
        self._stop.set()
