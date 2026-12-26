"""Attention Components for OlmoEarth Pretrain."""

from functools import partial
from logging import getLogger
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.distributed.fsdp import fully_shard
from torch.jit import Final

from olmoearth_pretrain.nn.encodings import (
    PositionEncoding,
    apply_2d_mixed_rope,
    apply_3d_axial_rope,
    apply_rope_cos_sin,
    axial_2d_rope_cos_sin,
    axial_3d_dim_split,
    init_2d_mixed_rope_freqs,
    init_3d_mixed_rope_freqs,
    mixed_3d_rope_cos_sin,
    resolve_position_encoding,
)

try:
    import flash_attn
except ImportError:
    flash_attn = None

try:
    # FlashAttention-3 (Hopper), the ``flash_attn_3`` wheel; opt-in per Attention module
    # (``Attention.fa3``), see :func:`fa3_attention`.
    import flash_attn_interface as flash_attn_3
except ImportError:
    flash_attn_3 = None

logger = getLogger(__name__)


@torch._dynamo.disable()
def dispatch_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """Dispatch flash attention.

    Modeled after olmo core but doesnt flatten internally
    """
    if flash_attn is None:
        raise RuntimeError("flash-attn is required!")

    if cu_seqlens is not None:
        if cu_seqlens_q is None:
            cu_seqlens_q = cu_seqlens
        if cu_seqlens_k is None:
            cu_seqlens_k = cu_seqlens
    if max_seqlen is not None:
        if max_seqlen_q is None:
            max_seqlen_q = max_seqlen
        if max_seqlen_k is None:
            max_seqlen_k = max_seqlen

    varlen = all(
        x is not None for x in (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
    )

    if varlen:
        assert q.ndim == 3, "q must be pre-packed"
        logger.debug("using varlen")

        return flash_attn.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
        )
    else:
        return flash_attn.flash_attn_func(
            q,
            k,
            v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
        )


# (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k) of padded_varlen_attention.
VarlenSegments = tuple[torch.Tensor, torch.Tensor, int, int]


def padded_segments(mask: torch.Tensor) -> torch.Tensor:
    """Flash-attn varlen offsets for padded rows whose valid tokens come first.

    ``mask``: bool ``[B, N]``, each row a prefix of True (valid) then False (padding),
    as the encoder's sorted token masks are. The ``B * N`` flattened rows are cut into
    ``2B`` segments: row ``i``'s valid prefix, then its padding (either may be empty).

    Returns:
        int32 ``[2B + 1]`` cumulative offsets.
    """
    b, n = mask.shape
    lengths = mask.sum(-1, dtype=torch.int32)
    starts = torch.arange(b, device=mask.device, dtype=torch.int32) * n
    offsets = torch.stack([starts, starts + lengths], dim=1).reshape(-1)
    return torch.cat([offsets, offsets.new_full((1,), b * n)])


def full_segments(b: int, n: int, device: torch.device) -> torch.Tensor:
    """Offsets for ``B`` unpadded rows of ``n`` tokens in :func:`padded_segments`' layout.

    Row ``i`` is segment ``2i``; segment ``2i + 1`` is empty, so these pair with
    :func:`padded_segments` of the other side of a cross-attention.
    """
    starts = torch.arange(b, device=device, dtype=torch.int32) * n
    offsets = torch.stack([starts, starts + n], dim=1).reshape(-1)
    return torch.cat([offsets, offsets.new_full((1,), b * n)])


def padded_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    dropout_p: float = 0.0,
    fa3: bool = False,
) -> torch.Tensor:
    """Attention over padded ``[B, H, N, d]`` tensors, run as flash-attn varlen segments.

    The rows are flattened to ``[B * N, H, d]`` and attend within the segments that
    ``cu_seqlens_q`` / ``cu_seqlens_k`` delimit (:func:`padded_segments`,
    :func:`full_segments`), so no mask is needed: with padding segments of their own,
    the padded rows attend only to each other. For a valid row that is exactly what a
    key-padding mask gives it (up to float rounding); a padded row's output differs
    from the masked one, which is harmless when, as in the encoder, padded rows never
    reach a valid row or a loss (then they get zero gradient either way, and pass none
    on). Under autocast the inputs are cast to the autocast dtype, as SDPA's are.
    ``fa3``: run FlashAttention-3's varlen kernel instead of flash-attn 2's (the same
    segments, so the same result up to float rounding; no dropout).

    Returns:
        ``[B, H, Nq, d]`` (a transposed view of a ``[B, Nq, H, d]`` tensor).
    """
    b, h, nq, d = q.shape
    nk = k.shape[2]
    dtype = q.dtype
    if torch.is_autocast_enabled(q.device.type):
        dtype = torch.get_autocast_dtype(q.device.type)
    if not q.is_cuda or dtype not in (torch.float16, torch.bfloat16):
        # flash-attn runs fp16/bf16 on CUDA only: the masked reference elsewhere.
        return _segment_masked_attention(
            q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale, dropout_p
        )

    def flat(t: torch.Tensor, n: int) -> torch.Tensor:
        return t.transpose(1, 2).reshape(b * n, h, d).to(dtype)

    if fa3:
        if flash_attn_3 is None:
            raise RuntimeError(
                "fa3 needs the flash_attn_3 wheel (flash_attn_interface)"
            )
        if dropout_p != 0.0:
            raise ValueError("fa3 attention has no dropout")
        out = flash_attn_3.flash_attn_varlen_func(
            flat(q, nq),
            flat(k, nk),
            flat(v, nk),
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=False,
        )
        return out.view(b, nq, h, d).transpose(1, 2)
    if flash_attn is None:
        raise RuntimeError("padded varlen attention needs flash-attn")

    out = flash_attn.flash_attn_varlen_func(
        flat(q, nq),
        flat(k, nk),
        flat(v, nk),
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=False,
    )
    return out.view(b, nq, h, d).transpose(1, 2)


def flat_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    dropout_p: float = 0.0,
    fa3: bool = False,
) -> torch.Tensor:
    """:func:`padded_varlen_attention` on flattened ``[B * N, H, d]`` rows (CUDA).

    Returns ``[B * Nq, H, d]``. Under autocast the inputs are cast to its dtype.
    """
    dtype = q.dtype
    if torch.is_autocast_enabled(q.device.type):
        dtype = torch.get_autocast_dtype(q.device.type)
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    if fa3:
        if flash_attn_3 is None:
            raise RuntimeError(
                "fa3 needs the flash_attn_3 wheel (flash_attn_interface)"
            )
        if dropout_p != 0.0:
            raise ValueError("fa3 attention has no dropout")
        return flash_attn_3.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=False,
        )
    if flash_attn is None:
        raise RuntimeError("flat varlen attention needs flash-attn")
    return flash_attn.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=False,
    )


def fa3_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    """Unmasked attention over ``[B, H, N, d]`` tensors with FlashAttention-3.

    What ``F.scaled_dot_product_attention(q, k, v)`` computes (scale ``1/sqrt(d)``),
    up to float rounding. Under autocast the inputs are cast to the autocast dtype, as
    SDPA's are.

    Returns:
        ``[B, H, Nq, d]`` (a transposed view of a ``[B, Nq, H, d]`` tensor).
    """
    if flash_attn_3 is None:
        raise RuntimeError("fa3 needs the flash_attn_3 wheel (flash_attn_interface)")
    dtype = q.dtype
    if torch.is_autocast_enabled(q.device.type):
        dtype = torch.get_autocast_dtype(q.device.type)
    out = flash_attn_3.flash_attn_func(
        q.transpose(1, 2).to(dtype),
        k.transpose(1, 2).to(dtype),
        v.transpose(1, 2).to(dtype),
        softmax_scale=softmax_scale,
        causal=False,
    )
    if isinstance(out, tuple):
        out = out[0]
    return out.transpose(1, 2)


def _segment_masked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    softmax_scale: float,
    dropout_p: float,
) -> torch.Tensor:
    """:func:`padded_varlen_attention`'s result with SDPA and a segment mask (CPU tests).

    A query row attends to the key rows of its own segment. Rows of an empty-keyed
    segment get zeros, as flash-attn gives them.
    """
    b, _, nq, _ = q.shape
    nk = k.shape[2]
    rows_q = torch.arange(b * nq, device=q.device)
    rows_k = torch.arange(b * nk, device=k.device)
    seg_q = torch.searchsorted(cu_seqlens_q.long(), rows_q, right=True).view(b, nq)
    seg_k = torch.searchsorted(cu_seqlens_k.long(), rows_k, right=True).view(b, nk)
    mask = seg_q[:, None, :, None] == seg_k[:, None, None, :]
    scores = (q @ k.transpose(-2, -1)) * softmax_scale
    # A finite fill keeps empty rows finite (then zeroed), forward and backward.
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    probs = F.dropout(scores.softmax(dim=-1), p=dropout_p)
    out = probs @ v
    return torch.where(mask.any(-1, keepdim=True), out, torch.zeros_like(out))


class Attention(nn.Module):
    """Multi-head attention module with optional cross-attention support.

    Args:
        dim: Input dimension
        num_heads: Number of attention heads. Defaults to 8.
        qkv_bias: Enable bias for QKV projections. Defaults to False.
        qk_norm: Apply normalization to Q and K. Defaults to False.
        attn_drop: Attention dropout rate. Defaults to 0.0.
        proj_drop: Output projection dropout rate. Defaults to 0.0.
        norm_layer: Normalization layer. Defaults to nn.LayerNorm.
        cross_attn: Enable cross-attention. Defaults to False.
    """

    fast_attn: Final[bool]

    fa3: bool = False
    """Opt-in (set on the instance): FlashAttention-3 for the unmasked SDPA calls and the
    padded varlen segments (:func:`fa3_attention`). Same math up to float rounding; no
    dropout."""

    fused_qkv: bool = False
    """Opt-in (set on the instance): one GEMM for q, k, v (self-attention) or k, v
    (cross-attention) with the concatenated weights (:meth:`_fused_qkv`); the same
    parameters and state dict, the same math up to float rounding."""

    rope_kernel: bool = False
    """Opt-in (set on the instance): the padded varlen self-attention with 3D
    RoPE-Mixed (the encoder's) runs :meth:`_forward_rope_kernel`: the fused Triton
    rotation (:func:`~olmoearth_pretrain.nn.rope_kernels.rope_mixed_3d_qk`) on the
    flattened ``[B * N, H, D]`` rows flash attention reads, instead of ``[B, H, N, D]``
    tables, permutes and copies. Same math up to float rounding."""

    def _forward_rope_kernel(
        self,
        x: torch.Tensor,
        rope_positions: torch.Tensor,
        varlen_segments: VarlenSegments,
    ) -> torch.Tensor:
        """:meth:`forward` for ``rope_kernel`` (self-attention, varlen segments)."""
        from olmoearth_pretrain.nn.rope_kernels import rope_mixed_3d_qk

        b, n, _ = x.shape
        h, d = self.num_heads, self.head_dim
        if self.fused_qkv:
            q, k, v = self._fused_qkv(x, None)
        else:
            q, k, v = self.q(x), self.k(x), self.v(x)
        m = b * n
        q_rot, k_rot = rope_mixed_3d_qk(
            q.reshape(m, h, d),
            k.reshape(m, h, d),
            rope_positions.reshape(m, 3),
            self.rope_mixed_freqs,  # type: ignore[arg-type]
        )
        out = flat_varlen_attention(
            q_rot,
            k_rot,
            v.reshape(m, h, d),
            *varlen_segments,
            softmax_scale=self.scale,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            fa3=self.fa3,
        )
        x = self.proj(out.reshape(b, n, h * d))
        return self.proj_drop(x)

    def _fused_qkv(
        self, x: torch.Tensor, y: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """q, k, v from concatenated projections (``fused_qkv``)."""

        def cat_bias(*linears: nn.Linear) -> torch.Tensor | None:
            if any(lin.bias is None for lin in linears):
                return None
            return torch.cat([lin.bias for lin in linears])  # type: ignore[misc]

        width = self.q.out_features
        if y is None:
            assert not self.cross_attn
            qkv = F.linear(
                x,
                torch.cat([self.q.weight, self.k.weight, self.v.weight]),
                cat_bias(self.q, self.k, self.v),
            )
            q, k, v = qkv.split(width, dim=-1)
            return q, k, v
        assert self.cross_attn
        kv = F.linear(
            y, torch.cat([self.k.weight, self.v.weight]), cat_bias(self.k, self.v)
        )
        k, v = kv.split(width, dim=-1)
        return self.q(x), k, v

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        cross_attn: bool = False,
        use_flash_attn: bool = False,
        position_encoding: str = PositionEncoding.ABSOLUTE,
        rope_base: float = 10000.0,
        rope_mixed_base: float = 10.0,
        temporal_rope_dim_frac: float = 0.25,
        rope_temporal_base: float | None = None,
        spatial_pos_encoding: str | None = None,
        attn_dim: int | None = None,
        kv_in_dim: int | None = None,
    ) -> None:
        """Initialize the attention module.

        Args:
            dim: Input dimension
            num_heads: Number of attention heads
            qkv_bias: Enable bias for QKV projections
            qk_norm: Apply normalization to Q and K
            attn_drop: Attention dropout rate
            proj_drop: Output projection dropout rate
            norm_layer: Normalization layer
            cross_attn: Enable cross-attention
            use_flash_attn: Use flash attention
            position_encoding: Position encoding mode. RoPE is applied
                to queries/keys for the ``rope``, ``rope_mixed``, ``rope_3d``, and
                ``rope_3d_mixed`` modes; other modes leave q/k unrotated.
            rope_base: RoPE frequency base (axial; spatial axes for 3D)
            rope_mixed_base: Frequency base used to initialize the learnable
                RoPE-Mixed frequencies.
            temporal_rope_dim_frac: Fraction of head_dim allocated to the
                temporal chunk in axial 3D RoPE (default 0.25, matching the
                additive 1/4 split used by absolute encodings).
            rope_temporal_base: Optional separate frequency base for the
                temporal axis in axial 3D RoPE. ``None`` reuses ``rope_base``.
            spatial_pos_encoding: Deprecated alias for ``position_encoding``.
            attn_dim: Internal width the attention runs at (q/k/v projected to
                this, output projected back to ``dim``). If ``None`` (default)
                attn_dim is set to ``dim``
            kv_in_dim: Input width of the key/value source ``y`` when it differs
                from ``dim`` (cross-attention over a wider stream). ``None``
                (default) ties it to ``dim``.
        """
        super().__init__()
        position_encoding = resolve_position_encoding(
            position_encoding, spatial_pos_encoding
        )
        attn_dim = attn_dim if attn_dim is not None else dim
        kv_in_dim = kv_in_dim if kv_in_dim is not None else dim
        assert attn_dim % num_heads == 0, "attn_dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        if PositionEncoding.is_2d_rope(position_encoding) and self.head_dim % 4 != 0:
            raise ValueError(
                f"2D RoPE / RoPE-Mixed require head_dim divisible by 4, "
                f"got {self.head_dim}"
            )
        if position_encoding == PositionEncoding.AXIAL_3D_ROPE:
            # Validate the split is feasible at construction time.
            axial_3d_dim_split(self.head_dim, temporal_rope_dim_frac)
        if (
            position_encoding == PositionEncoding.MIXED_3D_ROPE
            and self.head_dim % 4 != 0
        ):
            raise ValueError(
                f"3D RoPE-Mixed requires head_dim divisible by 4, got {self.head_dim}"
            )
        self.scale = self.head_dim**-0.5

        self.cross_attn = cross_attn
        self.use_flash_attn = use_flash_attn
        self.position_encoding = position_encoding
        self.rope_base = rope_base
        self.rope_mixed_base = rope_mixed_base
        self.temporal_rope_dim_frac = temporal_rope_dim_frac
        self.rope_temporal_base = rope_temporal_base
        self.rope_mixed_freqs: nn.Parameter | None = None
        if position_encoding == PositionEncoding.MIXED_2D_ROPE:
            self.rope_mixed_freqs = nn.Parameter(
                init_2d_mixed_rope_freqs(
                    head_dim=self.head_dim,
                    num_heads=self.num_heads,
                    base=self.rope_mixed_base,
                )
            )
        elif position_encoding == PositionEncoding.MIXED_3D_ROPE:
            self.rope_mixed_freqs = nn.Parameter(
                init_3d_mixed_rope_freqs(
                    head_dim=self.head_dim,
                    num_heads=self.num_heads,
                    base=self.rope_mixed_base,
                )
            )
        self.fast_attn = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        self.q = nn.Linear(dim, attn_dim, bias=qkv_bias)
        self.k = nn.Linear(kv_in_dim, attn_dim, bias=qkv_bias)
        self.v = nn.Linear(kv_in_dim, attn_dim, bias=qkv_bias)

        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(attn_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        n: int,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_k: int | None = None,
        attn_mask: torch.Tensor | None = None,
        varlen_segments: VarlenSegments | None = None,
    ) -> torch.Tensor:
        """Compute scaled dot product attention.

        Args:
            q: Query tensor of shape (B, H, N, D)
            k: Key tensor of shape (B, H, N, D)
            v: Value tensor of shape (B, H, N, D)
            n: Number of tokens
            attn_mask: Attention mask. Defaults to None.
            cu_seqlens: Optional cumulative sequence lengths for the input tensor needed for varlen flash attention
            cu_seqlens_q: Optional cumulative sequence lengths for the query tensor, needed for cross varlen flash attention
            cu_seqlens_k: Optional cumulative sequence lengths for the key tensor, needed for cross varlen flash attention
            max_seqlen: Optional maximum sequence length for the input tensor, needed for varlen flash attention
            max_seqlen_q: Optional maximum sequence length for the query tensor, needed for cross varlen flash attention
            max_seqlen_k: Optional maximum sequence length for the key tensor, needed for cross varlen flash attention
            varlen_segments: Instead of ``attn_mask``, padded rows as flash-attn varlen
                segments ``(cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)``
                (see :func:`padded_varlen_attention`).

        Returns:
            Output tensor of shape (B, H, N, D)
        """
        if varlen_segments is not None:
            # Padded [B, H, N, d] rows cut into flash-attn varlen segments instead of
            # a key-padding mask (see padded_varlen_attention).
            x = padded_varlen_attention(
                q,
                k,
                v,
                *varlen_segments,
                softmax_scale=self.scale,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                fa3=self.fa3,
            )
        elif (
            self.fa3
            and attn_mask is None
            and q.is_cuda
            and not self.use_flash_attn
            and self.attn_drop.p == 0.0
        ):
            x = fa3_attention(q, k, v, self.scale)
        elif self.use_flash_attn:
            x = dispatch_flash_attn(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen=max_seqlen,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                softmax_scale=self.scale,
                causal=False,
            )
            # Output is (B, Nq, H, D), transpose back to (B, H, Nq, D)
            # matching the transpose of the other attention implementations that need to be transposed back
            x = x.transpose(1, 2)
        elif self.fast_attn:
            if attn_mask is not None and attn_mask.dim() == 2:
                # A 1D-per-sample key mask (B, Nk): add head/query dims and let SDPA
                # broadcast over them. We deliberately do NOT materialize a dense
                # (B, H, N, Nk) mask -- that ~N^2 tensor forces SDPA onto the math
                # backend (full score materialization -> O(N^2) memory + slow). The
                # broadcastable (B, 1, 1, Nk) mask lets the fused mem-efficient kernel
                # handle padding instead.
                attn_mask = attn_mask[:, None, None]
            # A precomputed (B, 1, Nq, Nk) / (B, H, Nq, Nk) mask is passed straight
            # through and broadcast over heads.
            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                # a value of True indicates that the element should take part in attention
                attn_mask=attn_mask,
                dropout_p=self.attn_drop.p,
            )
        else:
            # Backward Compatible for older PyTorch versions
            if attn_mask is not None:
                raise NotImplementedError
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        return x

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_k: int | None = None,
        attn_mask: torch.Tensor | None = None,
        rope_positions: torch.Tensor | None = None,
        rope_positions_y: torch.Tensor | None = None,
        varlen_segments: VarlenSegments | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, N, C) or (B* N , C) if packed
            y: Second input for cross-attention. Defaults to None.
            attn_mask: Attention mask. Defaults to None.
            cu_seqlens: Optional cumulative sequence lengths for the input tensor needed for varlen flash attention
            cu_seqlens_q: Optional cumulative sequence lengths for the query tensor, needed for cross varlen flash attention
            cu_seqlens_k: Optional cumulative sequence lengths for the key tensor, needed for cross varlen flash attention
            max_seqlen: Optional maximum sequence length for the input tensor, needed for varlen flash attention
            max_seqlen_q: Optional maximum sequence length for the query tensor, needed for cross varlen flash attention
            max_seqlen_k: Optional maximum sequence length for the key tensor, needed for cross varlen flash attention
            rope_positions: Optional RoPE coordinates for x/query tokens:
                ``(row, col)`` for 2D modes or ``(t, row, col)`` for 3D modes
            rope_positions_y: Optional RoPE coordinates for y/key tokens:
                ``(row, col)`` for 2D modes or ``(t, row, col)`` for 3D modes
            varlen_segments: Padded rows as flash-attn varlen segments, instead of
                ``attn_mask`` (see :func:`padded_varlen_attention`).

        Returns:
            Output tensor of shape (B, N, C) or (B* N , C) if packed
        """
        original_shape = x.shape
        if (
            self.rope_kernel
            and y is None
            and varlen_segments is not None
            and self.position_encoding == PositionEncoding.MIXED_3D_ROPE
            and x.is_cuda
            and not self.use_flash_attn
            and isinstance(self.q_norm, nn.Identity)
            and rope_positions is not None
        ):
            return self._forward_rope_kernel(x, rope_positions, varlen_segments)

        if self.fused_qkv:
            q, k, v = self._fused_qkv(x, y)
        else:
            q = self.q(x)

            if y is None:
                assert not self.cross_attn
                k = self.k(x)
                v = self.v(x)
            else:
                assert self.cross_attn
                k = self.k(y)
                v = self.v(y)
        if not self.use_flash_attn:
            q = rearrange(q, "b n (h d) -> b h n d", h=self.num_heads)
            k = rearrange(k, "b n (h d) -> b h n d", h=self.num_heads)
            v = rearrange(v, "b n (h d) -> b h n d", h=self.num_heads)
        else:
            q = rearrange(q, "bn (h d) -> bn h d", h=self.num_heads)
            # Flash attention only supports k v heads that divide the number of query heads
            k = rearrange(k, "bn (h d) -> bn h d", h=self.num_heads)
            v = rearrange(v, "bn (h d) -> bn h d", h=self.num_heads)
        # logger.info(f"q shape: {q.shape} k shape: {k.shape} v shape: {v.shape}")

        q, k = self.q_norm(q), self.k_norm(k)
        if PositionEncoding.is_rope(self.position_encoding):
            if rope_positions is None:
                raise ValueError("rope_positions must be provided when RoPE is enabled")
            k_positions = rope_positions if y is None else rope_positions_y
            if k_positions is None:
                raise ValueError(
                    "rope_positions_y must be provided for cross attention with RoPE"
                )
            # In self-attention q and k share positions, so the (cos, sin) tables
            # are built once and applied to both: identical results, about half
            # the RoPE kernels.
            rope_cos_sin = None
            if self.position_encoding == PositionEncoding.AXIAL_2D_ROPE:
                rope_cos_sin = partial(axial_2d_rope_cos_sin, base=self.rope_base)
            elif self.position_encoding == PositionEncoding.MIXED_3D_ROPE:
                rope_cos_sin = partial(
                    mixed_3d_rope_cos_sin, freqs=self.rope_mixed_freqs
                )
            if rope_cos_sin is not None:
                q_tables = rope_cos_sin(q, rope_positions)
                k_tables = q_tables if y is None else rope_cos_sin(k, k_positions)
                q = apply_rope_cos_sin(q, *q_tables)
                k = apply_rope_cos_sin(k, *k_tables)
            elif self.position_encoding == PositionEncoding.MIXED_2D_ROPE:
                q = apply_2d_mixed_rope(q, rope_positions, self.rope_mixed_freqs)
                k = apply_2d_mixed_rope(k, k_positions, self.rope_mixed_freqs)
            elif self.position_encoding == PositionEncoding.AXIAL_3D_ROPE:
                q = apply_3d_axial_rope(
                    q,
                    rope_positions,
                    base=self.rope_base,
                    temporal_dim_frac=self.temporal_rope_dim_frac,
                    temporal_base=self.rope_temporal_base,
                )
                k = apply_3d_axial_rope(
                    k,
                    k_positions,
                    base=self.rope_base,
                    temporal_dim_frac=self.temporal_rope_dim_frac,
                    temporal_base=self.rope_temporal_base,
                )
        x = self.sdpa(
            q,
            k,
            v,
            n=original_shape[
                -2
            ],  # supposed to be the number of tokens in each sample with padding
            cu_seqlens=cu_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen=max_seqlen,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            attn_mask=attn_mask,
            varlen_segments=varlen_segments,
        )
        # The attention output is at the internal attention width (== the input width
        # unless attn_dim decouples them); proj maps it back to the input width.
        x = x.transpose(1, 2).reshape(
            *original_shape[:-1], self.num_heads * self.head_dim
        )
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    """MLP module used in Vision Transformer, MLP-Mixer and related networks.

    Args:
        in_features: Number of input features
        hidden_features: Hidden dimension. Defaults to None.
        out_features: Output dimension. Defaults to None.
        act_layer: Activation layer. Defaults to nn.GELU.
        bias: Enable bias in linear layers. Defaults to True.
        drop: Dropout rate. Defaults to 0.0.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: nn.Module = nn.GELU,
        bias: bool = True,
        drop: float = 0.0,
    ) -> None:
        """Initialize the MLP module.

        Args:
            in_features: Number of input features
            hidden_features: Hidden dimension. Defaults to None.
            out_features: Output dimension. Defaults to None.
            act_layer: Activation layer. Defaults to nn.GELU.
            bias: Enable bias in linear layers. Defaults to True.
            drop: Dropout rate. Defaults to 0.0.
        """
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor

        Returns:
            Output tensor
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class ReLUSquared(nn.Module):
    """Squared ReLU, ``relu(x) ** 2`` (So et al. 2021, *Primer*; modded-nanogpt's MLP)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the activation."""
        return torch.relu(x).square()


# Transformer-MLP activations by config name; "gelu" is the default everywhere.
MLP_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "gelu": nn.GELU,
    "relu2": ReLUSquared,
}


def mlp_act_layer(name: str) -> type[nn.Module]:
    """The activation class for a ``mlp_activation`` config value."""
    if name not in MLP_ACTIVATIONS:
        raise ValueError(
            f"unknown mlp_activation {name!r}, expected one of {sorted(MLP_ACTIVATIONS)}"
        )
    return MLP_ACTIVATIONS[name]


class LayerScale(nn.Module):
    """Learnable scaling layer.

    Args:
        dim: Input dimension
        init_values: Initial scaling value. Defaults to 1e-5.
        inplace: Perform scaling operation in-place. Defaults to False.
    """

    def __init__(
        self, dim: int, init_values: float = 1e-5, inplace: bool = False
    ) -> None:
        """Initialize the LayerScale module.

        Args:
            dim: Input dimension
            init_values: Initial scaling value
            inplace: Perform scaling operation in-place
        """
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor

        Returns:
            Scaled output tensor
        """
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


# ``zero_init_proj`` modes (see :func:`zero_init_residual_branches`).
ZERO_INIT_PROJ_MODES = ("none", "self_attn", "all")


def resolve_zero_init_proj(mode: str | bool) -> str:
    """A ``zero_init_proj`` value as a mode name (a bool: ``True`` is ``"all"``)."""
    if isinstance(mode, bool):
        return "all" if mode else "none"
    if mode not in ZERO_INIT_PROJ_MODES:
        raise ValueError(
            f"unknown zero_init_proj {mode!r}, expected one of {ZERO_INIT_PROJ_MODES}"
        )
    return mode


def zero_init_residual_branches(module: nn.Module, mode: str | bool = "all") -> int:
    """Zero-init the residual branches' last linears of every ``Block`` in ``module``.

    ``"self_attn"``: every block's MLP ``fc2``, and the attention output projection of
    the self-attention blocks; a cross-attention block keeps its ``attn.proj`` init,
    because cross-attention is how a stream that starts without the sample's content
    (the AttentionPooler's location queries, the decoder's mask tokens) reads it: zeroed,
    the stream would carry no content at init (identical location tokens, and no
    gradient into the encoder on the first step). ``"all"``: every block's
    ``attn.proj`` too, so every block starts as the identity. ``"none"``: nothing.

    Returns the number of linears zeroed.
    """
    mode = resolve_zero_init_proj(mode)
    if mode == "none":
        return 0
    count = 0
    for block in (m for m in module.modules() if isinstance(m, Block)):
        attn = mode == "all" or not block.attn.cross_attn
        block.zero_init_residual_branches(attn=attn)
        count += 2 if attn else 1
    return count


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample when applied in main path of residual blocks.

    This is a regularization technique that randomly drops entire layers/paths during training
    to prevent overfitting. During inference, all paths are kept.

    Args:
        drop_prob: Probability of dropping the path. Defaults to None.

    References:
        Deep Networks with Stochastic Depth (https://arxiv.org/abs/1603.09382)
    """

    def __init__(self, drop_prob: float) -> None:
        """Initialize the DropPath module.

        Args:
            drop_prob: Probability of dropping the path. Defaults to None.
        """
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass applying stochastic depth to input tensor.

        Args:
            x: Input tensor of any shape (B, ...)

        Returns:
            Tensor with same shape as input, with paths randomly dropped during training
        """
        if self.drop_prob is None or self.drop_prob == 0.0 or not self.training:
            return x

        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # (B, 1, 1, ...)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binarize
        return x.div(keep_prob) * random_tensor


class Block(nn.Module):
    """Transformer block with self/cross attention and MLP.

    Args:
        dim: Input dimension
        num_heads: Number of attention heads
        mlp_ratio: Ratio of mlp hidden dim to input dim. Default: 4.0
        qkv_bias: Add bias to qkv projections. Default: False
        qk_norm: Apply normalization to q,k. Default: False
        drop: Dropout rate. Default: 0.0
        attn_drop: Attention dropout rate. Default: 0.0
        drop_path: Drop path rate. Default: 0.0
        init_values: Layer scale initialization value. Default: None
        act_layer: Activation layer. Default: nn.GELU
        norm_layer: Normalization layer. Default: nn.LayerNorm
        cross_attn: Whether to use cross attention. Default: False
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        init_values: float | None = None,
        act_layer: nn.Module = nn.GELU,
        norm_layer: nn.Module = nn.LayerNorm,
        cross_attn: bool = False,
        use_flash_attn: bool = False,
        position_encoding: str = PositionEncoding.ABSOLUTE,
        rope_base: float = 10000.0,
        rope_mixed_base: float = 10.0,
        temporal_rope_dim_frac: float = 0.25,
        rope_temporal_base: float | None = None,
        spatial_pos_encoding: str | None = None,
        attn_dim: int | None = None,
        kv_in_dim: int | None = None,
    ) -> None:
        """Initialize the Transformer block.

        Args:
            dim: Input dimension
            num_heads: Number of attention heads
            mlp_ratio: Ratio of mlp hidden dim to input dim
            qkv_bias: Add bias to qkv projections
            qk_norm: Apply normalization to q,k
            drop: Dropout rate
            attn_drop: Attention dropout rate
            drop_path: Drop path rate
            init_values: Layer scale initialization value
            act_layer: Activation layer
            norm_layer: Normalization layer
            cross_attn: Whether to use cross attention
            use_flash_attn: Whether to use flash attention
            position_encoding: Position encoding mode passed through
                to attention, which applies the matching RoPE variant to q/k.
            rope_base: RoPE frequency base (axial)
            rope_mixed_base: Frequency base for RoPE-Mixed initialization.
            temporal_rope_dim_frac: Fraction of head_dim allocated to the
                temporal chunk in axial 3D RoPE.
            rope_temporal_base: Optional separate frequency base for the
                temporal axis in axial 3D RoPE. ``None`` reuses ``rope_base``.
            spatial_pos_encoding: Deprecated alias for ``position_encoding``.
            attn_dim: Optional internal attention width decoupled from ``dim``
                (see :class:`Attention`). The residual stream and MLP stay at
                ``dim``. NOTE: the cross-attention ``y`` context is NOT normed
                by this block, so a ``kv_in_dim`` source must be normalized by
                the caller.
            kv_in_dim: Optional key/value source width for cross-attention when
                the context ``y`` is wider than ``dim`` (see :class:`Attention`).
        """
        super().__init__()
        position_encoding = resolve_position_encoding(
            position_encoding, spatial_pos_encoding
        )
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=drop,
            norm_layer=norm_layer,
            cross_attn=cross_attn,
            use_flash_attn=use_flash_attn,
            position_encoding=position_encoding,
            rope_base=rope_base,
            rope_mixed_base=rope_mixed_base,
            temporal_rope_dim_frac=temporal_rope_dim_frac,
            rope_temporal_base=rope_temporal_base,
            attn_dim=attn_dim,
            kv_in_dim=kv_in_dim,
        )
        self.ls1 = (
            LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )
        self.ls2 = (
            LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_k: int | None = None,
        attn_mask: torch.Tensor | None = None,
        rope_positions: torch.Tensor | None = None,
        rope_positions_y: torch.Tensor | None = None,
        varlen_segments: VarlenSegments | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, N, C)
            y: Optional context tensor for cross attention of shape (B, M, C)
            attn_mask: Optional attention mask tensor
            cu_seqlens: Optional cumulative sequence lengths for the input tensor needed for varlen flash attention
            cu_seqlens_q: Optional cumulative sequence lengths for the query tensor, needed for cross varlen flash attention
            cu_seqlens_k: Optional cumulative sequence lengths for the key tensor, needed for cross varlen flash attention
            max_seqlen: Optional maximum sequence length for the input tensor, needed for varlen flash attention
            max_seqlen_q: Optional maximum sequence length for the query tensor, needed for cross varlen flash attention
            max_seqlen_k: Optional maximum sequence length for the key tensor, needed for cross varlen flash attention
            rope_positions: Optional RoPE coordinates for x/query tokens:
                ``(row, col)`` for 2D modes or ``(t, row, col)`` for 3D modes
            rope_positions_y: Optional RoPE coordinates for y/key tokens:
                ``(row, col)`` for 2D modes or ``(t, row, col)`` for 3D modes
            varlen_segments: Padded rows as flash-attn varlen segments, instead of
                ``attn_mask`` (see :func:`padded_varlen_attention`).

        Returns:
            Output tensor of shape (B, N, C)
        """
        x = x + self.drop_path(
            self.ls1(
                self.attn(
                    x=self.norm1(x),
                    y=y,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    max_seqlen=max_seqlen,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                    attn_mask=attn_mask,
                    rope_positions=rope_positions,
                    rope_positions_y=rope_positions_y,
                    varlen_segments=varlen_segments,
                )
            )
        )

        x = x + self.drop_path(self.ls2(self.mlp(self.norm2(x))))
        return x

    @torch.no_grad()
    def zero_init_residual_branches(self, attn: bool = True) -> None:
        """Zero the MLP's second linear and (``attn``) the attention output projection.

        A zeroed branch outputs zero, so with both the block starts as the identity
        (modded-nanogpt's zero-init projections). The weights behind a zeroed linear
        get gradients once it has moved off zero.
        """
        linears = (self.attn.proj, self.mlp.fc2) if attn else (self.mlp.fc2,)
        for linear in linears:
            linear.weight.zero_()
            if linear.bias is not None:
                linear.bias.zero_()

    def apply_fsdp(self, **fsdp_kwargs: Any) -> None:
        """Apply FSDP to the model."""
        fully_shard(self, **fsdp_kwargs)

    def apply_compile(self) -> None:
        """Apply torch.compile to the model."""
        self.compile(dynamic=True)
