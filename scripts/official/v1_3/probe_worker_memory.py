"""Probe: does a dataloader worker's memory grow from a leak or from malloc fragmentation?

Runs the RC recipe's data loading in one process (num_workers=0: read, crop, fill,
collate and masking all run here, as in a worker) for DURATION seconds and prints a
PROBE line every 20 batches: RSS, glibc's live heap (mallinfo2 uordblks + hblkhd),
and optionally the Python heap (tracemalloc). RSS growing with a flat live heap means
fragmentation; a growing live heap means a real leak. Run several variants at once:

    python probe_worker_memory.py <variant> <seed>   # variant: plain | arena2 | trace
"""

import ctypes
import os
import sys
import time
import tracemalloc
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rc_ld1_pixtgt_offset_pix512 as rc  # noqa: E402

from olmoearth_pretrain.internal.experiment import SubCmd  # noqa: E402

DURATION = float(os.environ.get("PROBE_SECONDS", "540"))


class Mallinfo2(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_size_t)
        for n in (
            "arena",
            "ordblks",
            "smblks",
            "hblks",
            "hblkhd",
            "usmblks",
            "fsmblks",
            "uordblks",
            "fordblks",
            "keepcost",
        )
    ]


libc = ctypes.CDLL("libc.so.6")
libc.mallinfo2.restype = Mallinfo2


def main() -> None:
    variant, seed = sys.argv[1], int(sys.argv[2])
    if variant == "trace":
        tracemalloc.start(1)
    script = str(Path(rc.__file__))
    common = rc.build_common_components(
        script, SubCmd.dry_run, f"probe_{variant}", "local", []
    )
    dataset = rc.build_dataset_config(common)
    dataset.dataset_percentage = 0.2
    ds = dataset.build()
    cfg = rc.build_dataloader_config(common)
    cfg.num_workers = 0
    cfg.global_batch_size = 64
    cfg.reserved_cores_per_rank = 0
    cfg.pin_main_thread = False
    cfg.target_device_type = "cpu"
    cfg.seed = seed
    cfg.work_dir = f"/tmp/probe_work_{variant}"
    dl = cfg.build(ds)
    dl.reshuffle(epoch=1)
    proc = psutil.Process()
    t0 = time.time()
    snap0 = None
    n = 0
    for batch in dl:
        n += 1
        if n == 20 and variant == "trace":
            snap0 = tracemalloc.take_snapshot()
        if n % 20 == 0:
            mi = libc.mallinfo2()
            py = tracemalloc.get_traced_memory()[0] if variant == "trace" else 0
            print(
                f"PROBE {variant} t={time.time() - t0:6.0f}s batches={n} samples={n * 64} "
                f"rss={proc.memory_info().rss / 2**20:8.1f}MiB live_heap={(mi.uordblks + mi.hblkhd) / 2**20:8.1f}MiB "
                f"free_in_heap={mi.fordblks / 2**20:8.1f}MiB py_heap={py / 2**20:7.1f}MiB",
                flush=True,
            )
        if time.time() - t0 > DURATION:
            break
    if variant == "trace" and snap0 is not None:
        for s in tracemalloc.take_snapshot().compare_to(snap0, "lineno")[:8]:
            print(f"PROBE trace top: {s}", flush=True)
    libc.malloc_trim(0)
    print(
        f"PROBE {variant} after malloc_trim rss={proc.memory_info().rss / 2**20:8.1f}MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
