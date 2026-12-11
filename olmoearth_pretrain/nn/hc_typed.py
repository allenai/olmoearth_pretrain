"""Stage-A blocks with per-type weights for the two-stage CLS encoder (FT-efficient arm HCRLM, 2026-12-11).

favyen 2026-12-11: "a variant that uses different weights for each modality for the 4 layers at the
beginning, based on HCRL". Each token type (one per encoder input modality, plus the per-patch CLS
tokens as their own type) has its own copy of every block parameter: both LayerNorms, q / k / v,
the attention output projection and the MLP. Inside a block each token is normed and projected with
its own type's weights, the attention runs jointly over the packed per-patch sequence exactly as in
arm HCRL (same mask), and the output projection and MLP again use the token's type (MMDiT-style
joint attention with per-type projections). The RoPE-Mixed frequencies are shared by all types
within a block, so query and key rotations stay comparable across types.

The last stage-A block only feeds its CLS outputs forward (stage B reads the CLS tokens; the
patch tokens are dropped), so there the modality types are keys / values only: built with
``last=True`` they keep ``norm1`` / ``k`` / ``v`` and drop ``q``, the out-projection, ``norm2`` and
the MLP (which would get no gradient), and the block computes queries for the CLS rows only.

Two equivalent code paths. ``forward`` (reference, used by the unit tests) routes every op through
a sort / unsort of the ``[B, S]`` packed layout. ``forward_sorted`` (what the encoder runs) keeps the
residual stream in type-sorted order for the whole stage, so the per-type norms / projections /
MLPs act on contiguous slices with no gathers, and gathers into the packed per-patch layout only
for the attention (one gather of q / k / v in, one of the output back per block). Padding slots of
the packed layout form their own segment that is never computed (zero q / k / v; their outputs are
never read). No per-token Python loop.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import fully_shard

from olmoearth_pretrain.nn.attention import Block
from olmoearth_pretrain.nn.encodings import (
    PositionEncoding,
    apply_2d_mixed_rope,
    apply_3d_axial_rope,
    apply_3d_mixed_rope,
)

# Rotate exactly as this code base's Attention does: newer branches build cos / sin tables
# (axial 2D, mixed 3D); older ones (the FT harness branches) apply the rotation directly.
try:
    from olmoearth_pretrain.nn.encodings import (
        apply_rope_cos_sin,
        axial_2d_rope_cos_sin,
        mixed_3d_rope_cos_sin,
    )

    _ROPE_TABLES = True
except ImportError:  # pragma: no cover - FT harness branches
    from olmoearth_pretrain.nn.encodings import apply_2d_axial_rope

    _ROPE_TABLES = False


class TypeRouting:
    """Sort order of a flat token list by type: ``perm`` groups the types, ``inv`` undoes it."""

    def __init__(self, types: torch.Tensor, num_types: int) -> None:
        """``types``: ``[N]`` long in ``[0, num_types)``."""
        self.perm = torch.argsort(types, stable=True)
        self.inv = torch.argsort(self.perm)
        # host sync once per forward (not per block / per layer)
        self.counts = torch.bincount(types, minlength=num_types).tolist()

    def apply(self, x: torch.Tensor, modules: list[nn.Module]) -> torch.Tensor:
        """Apply ``modules[t]`` to the rows of type ``t`` of ``x`` (``[N, ...]``); same row order out."""
        xs = x.index_select(0, self.perm).split(self.counts, dim=0)
        outs = [m(chunk) for m, chunk, c in zip(modules, xs, self.counts) if c > 0]
        return torch.cat(outs, dim=0).index_select(0, self.inv)


class SortedLayout:
    """A packed ``[G, S]`` layout whose flat tokens are kept sorted by type (``forward_sorted``).

    ``slot_type``: ``[G, S]`` long; ``0 .. num_types - 1`` are computed types (the last of them
    the CLS type), ``num_types`` marks padding (never computed). The CLS rows are the last
    ``num_cls`` slots of every sequence.
    """

    def __init__(self, slot_type: torch.Tensor, num_types: int, num_cls: int) -> None:
        """Build the sort order once per forward pass (one host sync for the counts)."""
        g, s = slot_type.shape
        flat = slot_type.flatten()
        self.g, self.s, self.num_cls, self.num_types = g, s, num_cls, num_types
        self.perm = torch.argsort(flat, stable=True)
        self.inv = torch.argsort(self.perm)
        self.counts = torch.bincount(flat, minlength=num_types + 1).tolist()
        self.group = torch.div(
            self.perm, s, rounding_mode="floor"
        )  # sorted row -> sequence
        slot = torch.arange(s - num_cls, s, device=flat.device)
        cls_flat = (torch.arange(g, device=flat.device)[:, None] * s + slot).flatten()
        self.cls_sorted = self.inv[
            cls_flat
        ]  # [G * num_cls] sorted rows of the CLS slots

    def to_sorted(self, x: torch.Tensor) -> torch.Tensor:
        """``[G, S, ...]`` -> ``[N, ...]`` in sorted order."""
        return x.reshape(self.g * self.s, *x.shape[2:]).index_select(0, self.perm)

    def to_layout(self, x: torch.Tensor) -> torch.Tensor:
        """``[N, ...]`` sorted -> ``[G, S, ...]``."""
        return x.index_select(0, self.inv).reshape(self.g, self.s, *x.shape[1:])

    def per_type(self, x: torch.Tensor, fns: list, out_dim: int) -> torch.Tensor:
        """``fns[t]`` on each type's contiguous slice of ``x`` (``[N, ...]``).

        Zeros for the padding segment and ``None`` entries.
        """
        outs, start = [], 0
        for t, c in enumerate(self.counts):
            if c:
                fn = fns[t] if t < len(fns) else None
                chunk = x[start : start + c]
                outs.append(
                    fn(chunk) if fn is not None else chunk.new_zeros(c, out_dim)
                )
            start += c
        return torch.cat(outs, dim=0)

    def drop_path_scale(self, p: float, x: torch.Tensor) -> torch.Tensor | None:
        """DropPath per sequence (as Block's DropPath over the packed ``[G, S, D]``), sorted rows."""
        keep = (torch.rand(self.g, device=x.device) >= p).to(x.dtype) / (1.0 - p)
        return keep.index_select(0, self.group)[:, None]


class TypedBlock(nn.Module):
    """A pre-norm transformer block with one weight set per token type (self-attention only)."""

    def __init__(self, num_types: int, last: bool = False, **block_kwargs: Any) -> None:
        """``block_kwargs`` are :class:`Block`'s (no cross attention, no flash attention).

        The last type is the CLS type. ``last``: only the CLS rows are updated (see module doc).
        """
        super().__init__()
        if block_kwargs.get("cross_attn") or block_kwargs.get("use_flash_attn"):
            raise NotImplementedError("TypedBlock: self-attention with SDPA only")
        self.num_types = num_types
        self.last = last
        self.types = nn.ModuleList([Block(**block_kwargs) for _ in range(num_types)])
        attn0 = self.types[0].attn
        self.num_heads = attn0.num_heads
        self.head_dim = attn0.head_dim
        self.position_encoding = attn0.position_encoding
        self.rope_base = attn0.rope_base
        self.temporal_rope_dim_frac = attn0.temporal_rope_dim_frac
        self.rope_temporal_base = attn0.rope_temporal_base
        # One RoPE-Mixed frequency table per block, shared by every type.
        self.rope_mixed_freqs: nn.Parameter | None = None
        if attn0.rope_mixed_freqs is not None:
            self.rope_mixed_freqs = nn.Parameter(
                attn0.rope_mixed_freqs.detach().clone()
            )
            for blk in self.types:
                blk.attn.rope_mixed_freqs = None
        if last:
            for blk in self.types[:-1]:
                del blk.attn.q, blk.attn.proj, blk.norm2, blk.mlp
        # DropPath / LayerScale have no per-type meaning; one of each for the whole block.
        self.drop_path = self.types[0].drop_path
        self.ls1 = self.types[0].ls1
        self.ls2 = self.types[0].ls2

    def _rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Rotate ``x`` (``[B, H, S, D]``) at ``positions`` (``[B, S, P]``) as :class:`Attention` does."""
        pe = self.position_encoding
        if pe == PositionEncoding.AXIAL_2D_ROPE:
            if not _ROPE_TABLES:
                return apply_2d_axial_rope(x, positions, base=self.rope_base)
            return apply_rope_cos_sin(
                x, *axial_2d_rope_cos_sin(x, positions, self.rope_base)
            )
        if pe == PositionEncoding.MIXED_3D_ROPE and _ROPE_TABLES:
            return apply_rope_cos_sin(
                x, *mixed_3d_rope_cos_sin(x, positions, self.rope_mixed_freqs)
            )
        if pe == PositionEncoding.MIXED_2D_ROPE:
            return apply_2d_mixed_rope(x, positions, self.rope_mixed_freqs)
        if pe == PositionEncoding.AXIAL_3D_ROPE:
            return apply_3d_axial_rope(
                x,
                positions,
                base=self.rope_base,
                temporal_dim_frac=self.temporal_rope_dim_frac,
                temporal_base=self.rope_temporal_base,
            )
        return apply_3d_mixed_rope(x, positions, self.rope_mixed_freqs)

    def forward(
        self,
        x: torch.Tensor,
        routing: TypeRouting,
        attn_mask: torch.Tensor | None = None,
        rope_positions: torch.Tensor | None = None,
        num_cls: int = 0,
    ) -> torch.Tensor:
        """``x`` ``[B, S, D]``; ``routing`` over the flattened ``B * S`` tokens.

        ``attn_mask``: ``[B, 1, S, S]`` bool (True = attend). With ``last``, the ``num_cls``
        CLS rows are the last ``num_cls`` slots of every sequence and only they are updated
        (the other rows are returned unchanged).
        """
        b, s, d = x.shape
        blocks = list(self.types)
        hd, nh = self.head_dim, self.num_heads
        rope = PositionEncoding.is_rope(self.position_encoding)
        if rope and rope_positions is None:
            raise ValueError("rope_positions must be provided when RoPE is enabled")
        h = routing.apply(x.reshape(b * s, d), [blk.norm1 for blk in blocks])
        k = routing.apply(h, [blk.attn.k for blk in blocks])
        v = routing.apply(h, [blk.attn.v for blk in blocks])
        k = routing.apply(k.reshape(b * s, nh, hd), [blk.attn.k_norm for blk in blocks])
        k, v = (t.reshape(b, s, nh, hd).transpose(1, 2) for t in (k, v))
        if rope:
            k = self._rope(k, rope_positions)
        if self.last:
            if num_cls <= 0:
                raise ValueError("a last TypedBlock needs num_cls > 0")
            cls_blk = blocks[-1]
            x_q = x[:, s - num_cls :]
            q = cls_blk.attn.q(h.reshape(b, s, d)[:, s - num_cls :])
            q = cls_blk.attn.q_norm(q.reshape(b, num_cls, nh, hd)).transpose(1, 2)
            if rope:
                q = self._rope(q, rope_positions[:, s - num_cls :])
            mask = attn_mask[:, :, s - num_cls :] if attn_mask is not None else None
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            o = cls_blk.attn.proj(o.transpose(1, 2).reshape(b, num_cls, nh * hd))
            x_q = x_q + self.drop_path(self.ls1(o))
            x_q = x_q + self.drop_path(self.ls2(cls_blk.mlp(cls_blk.norm2(x_q))))
            return torch.cat([x[:, : s - num_cls], x_q], dim=1)
        q = routing.apply(h, [blk.attn.q for blk in blocks])
        q = routing.apply(q.reshape(b * s, nh, hd), [blk.attn.q_norm for blk in blocks])
        q = q.reshape(b, s, nh, hd).transpose(1, 2)
        if rope:
            q = self._rope(q, rope_positions)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = o.transpose(1, 2).reshape(b * s, nh * hd)
        o = routing.apply(o, [blk.attn.proj for blk in blocks]).reshape(b, s, d)
        x = x + self.drop_path(self.ls1(o))
        h = routing.apply(x.reshape(b * s, d), [blk.norm2 for blk in blocks])
        m = routing.apply(h, [blk.mlp for blk in blocks]).reshape(b, s, d)
        return x + self.drop_path(self.ls2(m))

    def _drop(self, y: torch.Tensor, layout: "SortedLayout") -> torch.Tensor:
        p = getattr(self.drop_path, "drop_prob", 0.0) or 0.0
        if not self.training or p == 0.0:
            return y
        return y * layout.drop_path_scale(p, y)

    def forward_sorted(
        self,
        xs: torch.Tensor,
        layout: SortedLayout,
        attn_mask: torch.Tensor | None,
        rope_positions: torch.Tensor | None,
    ) -> torch.Tensor:
        """One block on the type-sorted residual ``xs`` (``[N, D]``).

        Returns the new sorted residual, or for a ``last`` block the CLS outputs
        ``[G, num_cls, D]``. Equal to :meth:`forward` on the packed layout (padding rows aside).
        """
        d = xs.shape[-1]
        hd, nh = self.head_dim, self.num_heads
        blocks = list(self.types)
        rope = PositionEncoding.is_rope(self.position_encoding)
        if rope and rope_positions is None:
            raise ValueError("rope_positions must be provided when RoPE is enabled")

        def qkv_fn(blk: Block, with_q: bool):
            def fn(chunk: torch.Tensor) -> torch.Tensor:
                h = blk.norm1(chunk)
                n = chunk.shape[0]
                k = blk.attn.k_norm(blk.attn.k(h).view(n, nh, hd)).reshape(n, d)
                q = (
                    blk.attn.q_norm(blk.attn.q(h).view(n, nh, hd)).reshape(n, d)
                    if with_q
                    else h.new_zeros(n, d)
                )
                return torch.cat([q, k, blk.attn.v(h)], dim=-1)

            return fn

        fns = [
            qkv_fn(blk, with_q=not self.last or t == self.num_types - 1)
            for t, blk in enumerate(blocks)
        ]
        qkv = layout.to_layout(layout.per_type(xs, fns, 3 * d))  # [G, S, 3D]
        g, s = layout.g, layout.s
        q, k, v = qkv.view(g, s, 3, nh, hd).permute(2, 0, 3, 1, 4)
        if rope:
            k = self._rope(k, rope_positions)
        if self.last:
            nc = layout.num_cls
            cls_blk = blocks[-1]
            q = q[:, :, s - nc :]
            if rope:
                q = self._rope(q, rope_positions[:, s - nc :])
            mask = attn_mask[:, :, s - nc :] if attn_mask is not None else None
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            o = cls_blk.attn.proj(o.transpose(1, 2).reshape(g, nc, d))
            x_q = xs.index_select(0, layout.cls_sorted).view(g, nc, d)
            x_q = x_q + self.drop_path(self.ls1(o))
            return x_q + self.drop_path(self.ls2(cls_blk.mlp(cls_blk.norm2(x_q))))
        if rope:
            q = self._rope(q, rope_positions)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = layout.to_sorted(o.transpose(1, 2).reshape(g, s, d))
        y = layout.per_type(o, [blk.attn.proj for blk in blocks], d)
        xs = xs + self._drop(self.ls1(y), layout)
        y = layout.per_type(
            xs, [lambda c, blk=blk: blk.mlp(blk.norm2(c)) for blk in blocks], d
        )
        return xs + self._drop(self.ls2(y), layout)

    def apply_fsdp(self, **fsdp_kwargs: Any) -> None:
        """Apply FSDP to the block."""
        fully_shard(self, **fsdp_kwargs)

    def apply_compile(self) -> None:
        """Compile the block."""
        self.compile(dynamic=True)
