"""Token merging (ToMe-style bipartite soft matching) inside the encoder.

Bolya et al., "Token Merging: Your ViT But Faster" (ICLR 2023), adapted to the
OlmoEarth encoder: the sequence may be padded (MISSING tokens removed per sample and
the rest padded to the batch maximum, with a boolean key mask), it carries per-token
RoPE coordinates, and register tokens sit at the front.

Before each of the first ``layers`` encoder blocks, ``floor(ratio * n)`` of the ``n``
non-register tokens are merged: tokens alternate into sets A (even index) and B (odd
index), every A token picks its most similar B token (cosine of the token features),
and the ``r`` best-matched A tokens are averaged into their B partner (weighted by how
many original tokens each already represents). RoPE coordinates are averaged with the
same weights. Padding tokens carry weight 0: they never move a real token, and a real
token merged into a padding slot takes it over (the slot becomes valid).

``unmerge`` copies every merged token back to all of its source positions, so after
the blocks the encoder output has the original layout and everything downstream
(norm, re-inserting removed tokens, the AttentionPooler, the per-modality split) runs
unchanged. ``ratio=0`` (or ``layers=0``) reproduces the stock forward.

With ``proportional`` (ToMe's proportional attention) the key mask becomes an additive
float bias ``log(size)``, so a merged token gets the attention mass of all the tokens
it stands for; padding stays at -inf.

Not supported with packed (flash-attention) sequences.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class ToMeSettings:
    """Merge ``ratio`` of the remaining tokens before each of the first ``layers`` blocks.

    ``proportional``: ToMe proportional attention (log-size key bias).
    ``pooler_merged``: the AttentionPooler reads the merged tokens (fewer keys, at their
    merged positions, with the same key bias) instead of the unmerged full set.
    """

    ratio: float
    layers: int
    proportional: bool = True
    pooler_merged: bool = False


class TokenMerger:
    """Tracks merges of one forward pass so they can be undone at the end."""

    def __init__(self, num_tokens: int, n_protect: int, valid: Tensor | None, device):
        """``num_tokens`` includes the ``n_protect`` leading (register) tokens."""
        self.n_protect = n_protect
        n_body = num_tokens - n_protect
        self.batch_size = valid.shape[0] if valid is not None else None
        # src[b, i]: current index (in the body) of original body token i.
        self._src: Tensor | None = None
        self._n_body0 = n_body
        self._device = device
        # size[b, i]: original tokens represented by current body token i (0 = padding).
        self._size: Tensor | None = None
        self._valid0 = valid

    def _init_state(self, batch_size: int) -> None:
        if self._src is not None:
            return
        n = self._n_body0
        self._src = (
            torch.arange(n, device=self._device)
            .unsqueeze(0)
            .expand(batch_size, n)
            .contiguous()
        )
        if self._valid0 is not None:
            body_valid = self._valid0[:, self.n_protect :]
            self._size = body_valid.to(torch.float32)
        else:
            self._size = torch.ones(
                batch_size, n, device=self._device, dtype=torch.float32
            )

    @property
    def size(self) -> Tensor:
        """Per current body token: number of original tokens it stands for."""
        assert self._size is not None
        return self._size

    def merge(
        self,
        x: Tensor,
        positions: Tensor | None,
        attn_mask: Tensor | None,
        ratio: float,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Merge ``floor(ratio * n_body)`` tokens. Returns (x, positions, attn_mask)."""
        b = x.shape[0]
        self._init_state(b)
        p = self.n_protect
        reg_x, body = x[:, :p], x[:, p:]
        n = body.shape[1]
        r = min(int(ratio * n), n // 2)
        if r <= 0:
            return x, positions, attn_mask
        size = self._size
        assert size is not None
        valid = size > 0

        a_idx = torch.arange(0, n, 2, device=x.device)
        b_idx = torch.arange(1, n, 2, device=x.device)
        na, nb = a_idx.numel(), b_idx.numel()

        with torch.no_grad():
            metric = body.float()
            metric = metric / metric.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            ma, mb = metric[:, a_idx], metric[:, b_idx]
            scores = ma @ mb.transpose(1, 2)  # [B, na, nb]
            va, vb = valid[:, a_idx], valid[:, b_idx]
            # Padding never attracts a real token and a padding A token is never chosen
            # over a real merge (it is left in place, still padding).
            scores = scores.masked_fill(~vb[:, None, :], -1e4)
            node_max, node_idx = scores.max(dim=-1)  # [B, na]
            node_max = node_max.masked_fill(~va, -2e4)
            edge_idx = node_max.argsort(dim=-1, descending=True)  # [B, na]
            src_sel = edge_idx[:, :r]  # A positions (within A) merged away
            unm_sel = edge_idx[:, r:]  # A positions kept
            dst_sel = node_idx.gather(1, src_sel)  # their B partners (within B)

        def merge_tensor(t: Tensor, w: Tensor) -> Tensor:
            """Size-weighted merge of per-token tensor t [B, n, C] -> [B, n - r, C]."""
            c = t.shape[-1]
            tw = t.float() * w[..., None]
            ta, tb = tw[:, a_idx], tw[:, b_idx]
            unm = ta.gather(1, unm_sel[..., None].expand(-1, -1, c))
            src = ta.gather(1, src_sel[..., None].expand(-1, -1, c))
            tb = tb.scatter_add(1, dst_sel[..., None].expand(-1, -1, c), src)
            return torch.cat([unm, tb], dim=1)

        size_a, size_b = size[:, a_idx], size[:, b_idx]
        new_size_b = size_b.scatter_add(1, dst_sel, size_a.gather(1, src_sel))
        new_size = torch.cat([size_a.gather(1, unm_sel), new_size_b], dim=1)
        denom = new_size.clamp_min(1e-6)[..., None]

        new_body = (merge_tensor(body, size) / denom).to(body.dtype)
        new_pos = None
        if positions is not None:
            reg_pos, body_pos = positions[:, :p], positions[:, p:]
            merged_pos = (merge_tensor(body_pos, size) / denom).to(body_pos.dtype)
            new_pos = torch.cat([reg_pos, merged_pos], dim=1)

        # old body index -> new body index
        old2new = torch.empty(b, n, dtype=torch.long, device=x.device)
        n_unm = na - r
        ar_unm = torch.arange(n_unm, device=x.device).unsqueeze(0).expand(b, -1)
        old2new.scatter_(1, a_idx[unm_sel], ar_unm)
        old2new.scatter_(1, a_idx[src_sel], n_unm + dst_sel)
        old2new[:, b_idx] = n_unm + torch.arange(nb, device=x.device).unsqueeze(0)
        self._src = old2new.gather(1, self._src)
        self._size = new_size

        new_x = torch.cat([reg_x, new_body], dim=1)
        new_mask = None
        if attn_mask is not None:
            new_mask = torch.cat([attn_mask[:, :p], new_size > 0], dim=1)
        return new_x, new_pos, new_mask

    def unmerge(self, x: Tensor) -> Tensor:
        """[B, p + n_cur, D] -> [B, p + n_orig, D]: each original token gets its merged value."""
        if self._src is None:
            return x
        p = self.n_protect
        reg, body = x[:, :p], x[:, p:]
        full = body.gather(1, self._src[..., None].expand(-1, -1, body.shape[-1]))
        return torch.cat([reg, full], dim=1)

    def attn_bias(self, attn_mask: Tensor | None, dtype: torch.dtype) -> Tensor | None:
        """Additive float key bias [B, p + n_cur]: log(size), -inf at padding, 0 at registers."""
        if self._size is None:
            return attn_mask
        p = self.n_protect
        b = self._size.shape[0]
        body = (
            self._size.clamp_min(1e-30)
            .log()
            .masked_fill(self._size <= 0, float("-inf"))
        )
        reg = torch.zeros(b, p, device=body.device, dtype=body.dtype)
        if attn_mask is not None:
            reg = reg.masked_fill(~attn_mask[:, :p], float("-inf"))
        return torch.cat([reg, body], dim=1).to(dtype)

    def body_valid(self) -> Tensor | None:
        """Bool [B, n_cur]: current body tokens that hold at least one real token."""
        if self._size is None:
            return None
        return self._size > 0
