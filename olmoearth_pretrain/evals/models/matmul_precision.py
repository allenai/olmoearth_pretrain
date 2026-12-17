"""Keep third-party baselines from changing torch's float32 matmul precision."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch


@contextmanager
def keep_float32_matmul_precision() -> Iterator[None]:
    """Restore torch's float32 matmul precision on exit.

    claymodel and terratorch (through its Clay v1.5 backbone) call
    torch.set_float32_matmul_precision("medium") when imported. That setting is
    global: on GPUs it turns on TF32, and on CPUs with bf16 support (AMX,
    AVX512-BF16) oneDNN runs float32 matmuls in bf16, for everything in the process.
    """
    precision = torch.get_float32_matmul_precision()
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
