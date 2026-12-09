"""All-reduce bandwidth on one 8-GPU node, at the size of our gradient buffer.

Run under torchrun. Times ``dist.all_reduce`` (sum, NCCL) on flat buffers from 16 MB
up to the training step's gradient buffer (~196M fp32 values, as in
``OlmoEarthTrainModule._all_reduce_grads``), plus the same buffer in bf16. All ranks
start each call together (barrier + device sync), so the time is transfer only, with
no waiting for a slow rank. Rank 0 prints one ``ALLREDUCE`` line per size: median time,
algorithm bandwidth (bytes / time) and bus bandwidth (x 2(n-1)/n, comparable to
nccl-tests). Run with ``NCCL_DEBUG=INFO`` to see the transport NCCL picks (P2P/NVLink,
SHM, ...).

    torchrun --nproc-per-node=8 scripts/official/v1_3/bench_allreduce.py
"""

import os

import torch
import torch.distributed as dist

GRAD_NUMEL = int(os.environ.get("ALLREDUCE_GRAD_NUMEL", str(196_000_000)))


def bench(numel: int, dtype: torch.dtype, iters: int = 20) -> float:
    """Median seconds per all-reduce of ``numel`` values."""
    buf = torch.ones(numel, dtype=dtype, device="cuda")
    for _ in range(5):
        dist.all_reduce(buf)
    times = []
    for _ in range(iters):
        dist.barrier()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        dist.all_reduce(buf)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1e3)
    times.sort()
    return times[len(times) // 2]


def main() -> None:
    """Time each size and print the results on rank 0."""
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    sizes = [
        (4_000_000, torch.float32),
        (16_000_000, torch.float32),
        (64_000_000, torch.float32),
        (GRAD_NUMEL, torch.float32),
        (GRAD_NUMEL, torch.bfloat16),
    ]
    for numel, dtype in sizes:
        t = bench(numel, dtype)
        nbytes = numel * torch.tensor([], dtype=dtype).element_size()
        algbw = nbytes / t / 1e9
        busbw = algbw * 2 * (world - 1) / world
        if rank == 0:
            print(
                f"ALLREDUCE tag={os.environ.get('ALLREDUCE_TAG', 'default')} "
                f"dtype={str(dtype).split('.')[-1]} MB={nbytes / 1e6:.0f} "
                f"ms={t * 1e3:.2f} algbw_GBps={algbw:.1f} busbw_GBps={busbw:.1f}",
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
