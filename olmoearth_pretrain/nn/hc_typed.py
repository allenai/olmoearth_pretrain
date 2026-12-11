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

Tokens are routed with one permutation per forward pass: the flat token list is sorted by type,
each type's slice goes through its own ``nn.Linear`` / ``nn.LayerNorm`` / ``Mlp``, and the inverse
permutation restores the order. No per-token Python loop.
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
    apply_rope_cos_sin,
    axial_2d_rope_cos_sin,
    mixed_3d_rope_cos_sin,
)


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
            return apply_rope_cos_sin(
                x, *axial_2d_rope_cos_sin(x, positions, self.rope_base)
            )
        if pe == PositionEncoding.MIXED_3D_ROPE:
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

    def apply_fsdp(self, **fsdp_kwargs: Any) -> None:
        """Apply FSDP to the block."""
        fully_shard(self, **fsdp_kwargs)

    def apply_compile(self) -> None:
        """Compile the block."""
        self.compile(dynamic=True)
