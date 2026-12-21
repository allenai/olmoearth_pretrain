"""Run a per-sample model forward in batch chunks without changing the loss.

``chunked_forward`` returns exactly what one full-batch forward returns (the chunk
outputs concatenated along the batch dimension), so every loss downstream is computed
on the whole rank batch with its usual normalization. Only activation memory changes:
the forward runs chunk by chunk without building a graph, and the backward re-runs
each chunk with gradients enabled (same RNG state, same autocast) and backpropagates
that chunk's slice of the output gradients, one chunk at a time. This is reentrant
activation checkpointing of the whole model, recomputed in chunks; parameter gradients
equal the full-batch ones (up to floating-point summation order) because each sample's
outputs depend only on that sample.

The cost is one extra forward pass on the chunked steps.

With ``cast_linear_weights_once`` the Linear weight gradients land on bf16 copies;
pass the caster's ``collect_grads`` as ``after_chunk_backward`` so each chunk's bf16
gradient is moved onto the fp32 masters before the next chunk adds to it (as across
microbatches), instead of the chunks being summed in bf16 (~3e-3 relative error).
"""

from collections.abc import Callable
from typing import Any

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten


def _rng_state(device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return torch.get_rng_state(), cuda


class _ChunkedForward(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        run_chunk: Callable[[int], Any],
        num_chunks: int,
        device: torch.device,
        holder: dict[str, Any],
        after_chunk_backward: Callable[[], None] | None,
        _dummy: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ctx.run_chunk = run_chunk
        ctx.after_chunk_backward = after_chunk_backward
        ctx.num_chunks = num_chunks
        ctx.device = device
        ctx.autocast = (
            torch.is_autocast_enabled(device.type),
            torch.get_autocast_dtype(device.type),
        )
        ctx.rng_states = []
        chunk_leaves: list[list[Any]] = []
        spec = None
        for i in range(num_chunks):
            ctx.rng_states.append(_rng_state(device))
            leaves, chunk_spec = tree_flatten(run_chunk(i))
            if spec is None:
                spec = chunk_spec
            elif chunk_spec != spec:
                raise ValueError(
                    "chunked_forward: chunks returned different structures"
                )
            chunk_leaves.append(leaves)
        tensor_positions = [
            j
            for j, leaf in enumerate(chunk_leaves[0])
            if isinstance(leaf, torch.Tensor)
        ]
        # Per output: its chunk sizes along dim 0. Most outputs hold every sample of
        # the chunk; an output over a subset of the samples (e.g. the fine-patch
        # distillation window tokens) has its own sizes, possibly 0 for a chunk.
        sizes: list[list[int]] = []
        outputs = []
        for j in tensor_positions:
            parts = [leaves[j] for leaves in chunk_leaves]
            if any(p.dim() == 0 for p in parts):
                raise ValueError(
                    f"chunked_forward: output {j} is a scalar, not batch-major"
                )
            sizes.append([p.shape[0] for p in parts])
            outputs.append(torch.cat(parts))
        ctx.sizes = sizes
        ctx.tensor_positions = tensor_positions
        holder["spec"] = spec
        # Non-tensor leaves only: the tensors are the (concatenated) outputs.
        holder["leaves"] = [
            None if isinstance(leaf, torch.Tensor) else leaf for leaf in chunk_leaves[0]
        ]
        del chunk_leaves
        holder["tensor_positions"] = tensor_positions
        ctx.mark_non_differentiable(*[o for o in outputs if not o.is_floating_point()])
        ctx.set_materialize_grads(False)
        return tuple(outputs)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor | None) -> tuple[None, ...]:
        offsets = []
        for output_sizes in ctx.sizes:
            output_offsets = [0]
            for n in output_sizes:
                output_offsets.append(output_offsets[-1] + n)
            offsets.append(output_offsets)
        devices = [ctx.device] if ctx.device.type == "cuda" else []
        enabled, dtype = ctx.autocast
        for i in range(ctx.num_chunks):
            cpu_state, cuda_state = ctx.rng_states[i]
            with torch.random.fork_rng(devices=devices):
                torch.set_rng_state(cpu_state)
                if cuda_state is not None:
                    torch.cuda.set_rng_state(cuda_state, ctx.device)
                with (
                    torch.enable_grad(),
                    torch.autocast(ctx.device.type, dtype=dtype, enabled=enabled),
                ):
                    leaves, _ = tree_flatten(ctx.run_chunk(i))
            roots, root_grads = [], []
            for k, j in enumerate(ctx.tensor_positions):
                grad, leaf = grads[k], leaves[j]
                if grad is None or not leaf.requires_grad:
                    continue
                roots.append(leaf)
                root_grads.append(grad[offsets[k][i] : offsets[k][i + 1]])
            if roots:
                torch.autograd.backward(roots, root_grads)
            del leaves, roots, root_grads
            if ctx.after_chunk_backward is not None:
                ctx.after_chunk_backward()
        return (None, None, None, None, None, None)


def chunked_forward(
    run_chunk: Callable[[int], Any],
    num_chunks: int,
    device: torch.device,
    after_chunk_backward: Callable[[], None] | None = None,
) -> Any:
    """``run_chunk(i)`` for every chunk, concatenated, with chunk-wise recompute in backward.

    Args:
        run_chunk: Runs the model on chunk ``i`` and returns a pytree (tuples, named
            tuples, dicts, None) whose tensors are all batch-major. It must depend on
            the chunk's samples only, and draw any randomness from the torch RNG (the
            backward replays each chunk's RNG state).
        num_chunks: Number of chunks (1 still works, at the cost of the recompute).
        device: Device the model runs on (its CUDA RNG state is replayed).
        after_chunk_backward: Called after each chunk's backward (e.g. the cast-once
            caster's ``collect_grads``).

    Returns:
        The pytree of one full-batch forward: each tensor is the concatenation of its
        chunk tensors along dim 0; non-tensor leaves come from chunk 0.
    """
    holder: dict[str, Any] = {}
    dummy = torch.empty(0, requires_grad=True)
    outputs = _ChunkedForward.apply(
        run_chunk, num_chunks, device, holder, after_chunk_backward, dummy
    )
    leaves = list(holder["leaves"])
    for k, j in enumerate(holder["tensor_positions"]):
        leaves[j] = outputs[k]
    return tree_unflatten(leaves, holder["spec"])
