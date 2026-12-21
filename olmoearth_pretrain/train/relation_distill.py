"""TinyMIM-style relation distillation from a frozen wider teacher encoder.

TinyMIM (arXiv 2301.01296) distills a masked-image-modelling teacher into a smaller
ViT by matching token-token relations instead of features: the Q-K relation
``softmax(Q K^T / sqrt(d))`` and the V-V relation ``softmax(V V^T / sqrt(d))`` of the
student's last block against those of a mid-to-late teacher block, with a KL loss, on
the UNMASKED input.

Here the student (e.g. d384, 6 heads) and the teacher (d768, 12 heads) differ in both
width and head count, so the relations are head-agnostic as in MiniLMv2: each token's
per-head q / k / v are concatenated and re-split into ``num_relation_heads`` relation
heads (teacher 768 = 6 x 128, student 384 = 6 x 64), and each relation is a dot
product in its own relation-head width scaled by ``1 / sqrt(width)``. A relation
matrix is ``[tokens, tokens]`` whatever the width, so no projector is needed. With
``num_relation_heads`` equal to the student's head count, the student's Q-K relation
is exactly its attention distribution; the teacher's is the attention of its head
pairs with their logits summed (and scaled by ``1 / sqrt(2)``).

q and k are read inside the attention after the q/k norm and RoPE, so the Q-K
relation carries each model's own position encoding; v is the value projection.

Cost control: the extra unmasked student forward and the teacher forward run on one
random ``W x W`` pixel window of the first ``n`` samples of each microbatch (``n`` from
a token budget), and each sample's relations are computed for a random subset of at
most ``max_rows`` row tokens against ALL of the sample's tokens (the softmax is over
every token, so each kept row is the full distribution).
"""

import contextlib
import logging
from collections.abc import Generator
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


def load_frozen_relation_teacher(
    checkpoint_dir: str | Path, device: torch.device | None, block: int
) -> torch.nn.Module:
    """The first ``block`` encoder blocks of a pretraining checkpoint, frozen.

    The relations are read from block ``block`` (1-indexed), so the later blocks and
    the AttentionPooler are dropped: they would be wasted work and memory.
    """
    from olmoearth_pretrain.model_loader import load_pretrain_checkpoint

    model = load_pretrain_checkpoint(checkpoint_dir)
    encoder = model.encoder
    del model
    depth = len(encoder.blocks)
    if not 1 <= block <= depth:
        raise ValueError(f"teacher block {block} is outside 1..{depth}")
    encoder.blocks = encoder.blocks[:block]
    encoder.attention_pooler = None
    if device is not None:
        encoder.to(device)
    encoder.eval()
    # An eval-mode encoder passes no key mask to its (padded) attention, which is
    # only right when no sample has missing tokens. Training samples do (a sample
    # without Landsat is padded), so the teacher always masks the padding.
    encoder._maybe_get_attn_mask = lambda new_mask, fast_pass: new_mask
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder


@contextlib.contextmanager
def capture_qkv(attn: torch.nn.Module) -> Generator[dict[str, Any], None, None]:
    """Record the q, k, v of ``attn``'s forwards run inside the context."""
    captured: dict[str, Any] = {}
    attn.qkv_capture = captured
    try:
        yield captured
    finally:
        attn.qkv_capture = None


def num_relation_samples(
    batch_size: int, tokens_per_sample: int, token_budget: int
) -> int:
    """How many samples get the relation loss: ``budget // tokens``, at least 1."""
    if tokens_per_sample <= 0:
        return 0
    return max(1, min(batch_size, token_budget // tokens_per_sample))


def packed_qkv(captured: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(q, k, v, cu_seqlens)`` with q/k/v as packed ``[tokens, heads, head_dim]``.

    The flash-attention path already holds packed tokens; the padded path
    (``[B, heads, N, head_dim]``) is packed with its key mask.
    """
    q, k, v = captured["q"], captured["k"], captured["v"]
    cu_seqlens = captured["cu_seqlens"]
    if q.dim() == 3:
        if cu_seqlens is None:
            raise ValueError("packed q/k/v need cu_seqlens")
        return q, k, v, cu_seqlens.long()
    b, _, n, _ = q.shape
    mask = captured["attn_mask"]
    if mask is None:
        mask = torch.ones(b, n, dtype=torch.bool, device=q.device)
    if mask.dim() != 2:
        raise ValueError("relation distillation needs a per-token key mask")
    mask = mask.bool()
    q, k, v = (t.transpose(1, 2)[mask] for t in (q, k, v))
    lengths = mask.sum(dim=1)
    cu_seqlens = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
    return q, k, v, cu_seqlens


def _relation_heads(x: Tensor, num_relation_heads: int) -> Tensor:
    """``[tokens, heads, head_dim]`` -> float32 ``[tokens, relation heads, width]``."""
    x = x.flatten(1)
    if x.shape[1] % num_relation_heads:
        raise ValueError(
            f"attention width {x.shape[1]} is not divisible by "
            f"{num_relation_heads} relation heads"
        )
    return x.unflatten(1, (num_relation_heads, -1)).float()


def _relation_kl(
    student_a: Tensor, student_b: Tensor, teacher_a: Tensor, teacher_b: Tensor
) -> Tensor:
    """Mean over (relation head, row) of ``KL(teacher row || student row)``.

    ``a`` holds the row tokens ``[rows, R, d]`` and ``b`` all tokens ``[N, R, d]``.
    """
    student_logits = torch.einsum("qrd,krd->rqk", student_a, student_b) / (
        student_a.shape[-1] ** 0.5
    )
    teacher_logits = torch.einsum("qrd,krd->rqk", teacher_a, teacher_b) / (
        teacher_a.shape[-1] ** 0.5
    )
    student_logp = F.log_softmax(student_logits, dim=-1)
    teacher_logp = F.log_softmax(teacher_logits, dim=-1)
    return (teacher_logp.exp() * (teacher_logp - student_logp)).sum(-1).mean()


def relation_distill_loss(
    student: tuple[Tensor, Tensor, Tensor, Tensor],
    teacher: tuple[Tensor, Tensor, Tensor, Tensor],
    num_relation_heads: int,
    max_rows: int,
) -> tuple[Tensor, Tensor]:
    """``(Q-K relation KL, V-V relation KL)``, each averaged over the samples.

    ``student`` and ``teacher`` are :func:`packed_qkv` outputs for the same tokens in
    the same order. Computed in float32; no gradient reaches the teacher's tensors.
    """
    s_q, s_k, s_v, s_cu = student
    t_q, t_k, t_v, t_cu = teacher
    if not torch.equal(s_cu, t_cu.to(s_cu.device)):
        raise ValueError("student and teacher saw different token sequences")
    qk_loss = s_q.new_zeros((), dtype=torch.float32)
    vv_loss = s_q.new_zeros((), dtype=torch.float32)
    num_samples = s_cu.shape[0] - 1
    for i in range(num_samples):
        start, end = int(s_cu[i]), int(s_cu[i + 1])
        n = end - start
        if n == 0:
            continue
        rows = None
        if n > max_rows:
            rows = torch.randperm(n, device=s_q.device)[:max_rows]

        def heads(x: Tensor, detach: bool) -> tuple[Tensor, Tensor]:
            x = _relation_heads(x[start:end], num_relation_heads)
            if detach:
                x = x.detach()
            return (x if rows is None else x[rows]), x

        s_qa, _ = heads(s_q, False)
        _, s_kb = heads(s_k, False)
        t_qa, _ = heads(t_q, True)
        _, t_kb = heads(t_k, True)
        qk_loss = qk_loss + _relation_kl(s_qa, s_kb, t_qa, t_kb)
        s_va, s_vb = heads(s_v, False)
        t_va, t_vb = heads(t_v, True)
        vv_loss = vv_loss + _relation_kl(s_va, s_vb, t_va, t_vb)
    denom = max(num_samples, 1)
    return qk_loss / denom, vv_loss / denom
