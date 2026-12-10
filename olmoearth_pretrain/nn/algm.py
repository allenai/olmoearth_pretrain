"""Trained-in adaptive token merging (ALGM-style) for the encoder.

After the first ``merge_after_block + 1`` blocks run on all tokens, every 2x2 cell of
tokens with the same modality, timestep and band set is a merge candidate if all four
of its tokens exist and are visible. Candidates are scored by the mean pairwise cosine
similarity of their four tokens, and per sample the ``floor(f * num_candidates)`` most
similar cells are merged: the cell's top-left token is replaced by the mean of the four
tokens (RoPE position: the cell centre) and the other three are removed from attention.
The remaining blocks run on the reduced sequence. Afterwards every removed token gets a
copy of its cell's output (unmerge), so the norm, the AttentionPooler and the decoder
see the full token grid as usual.

The fraction ``f`` is drawn per batch from ``train_fraction_range`` in training and is
``eval_fraction`` in eval mode; ``fraction_override`` (set by fine-tuning harnesses,
which run in train mode) replaces both. Because every sample merges the same fraction
of its candidates, fine-tuning batches with all tokens present have the same number of
tokens per sample (no padding).

Visibility: masked or missing tokens never merge (their cell is not a candidate), so
masked content never reaches the encoder. In the inference fast pass (no visibility),
every full cell is a candidate. ALGM ref: Norouzi et al., "ALGM: Adaptive Local-then-
Global Token Merging for Efficient Semantic Segmentation with Plain Vision Transformers"
(CVPR 2024).
"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from olmoearth_pretrain.config import Config


@dataclass
class _AlgmPlan:
    """Static cell plan for one set of per-modality token shapes."""

    slot_src: Tensor  # [G, S] fine index of every cell slot (N = absent)
    full: Tensor  # [G] bool, all S slots present
    group_of: Tensor  # [N] cell id of every fine token (G = no cell)
    slot_of: Tensor  # [N] slot of every fine token in its cell (0 = no cell)
    num_tokens: int


class Algm(nn.Module):
    """Cell plans and the merge/unmerge ops (module docstring). Has no parameters."""

    def __init__(
        self,
        merge_after_block: int = 0,
        factor: int = 2,
        train_fraction_range: tuple[float, float] = (0.5, 0.9),
        eval_fraction: float = 0.75,
    ):
        """See :class:`AlgmConfig`."""
        super().__init__()
        self.merge_after_block = merge_after_block
        self.factor = factor
        self.train_fraction_range = tuple(train_fraction_range)
        self.eval_fraction = eval_fraction
        # set by fine-tuning / benchmarks; replaces the train draw and eval_fraction
        self.fraction_override: float | None = None
        self._plans: dict = {}

    def fraction(self) -> float:
        """Merge fraction for this forward."""
        if self.fraction_override is not None:
            return float(self.fraction_override)
        if self.training:
            lo, hi = self.train_fraction_range
            return lo + (hi - lo) * torch.rand(()).item()
        return self.eval_fraction

    def _build_plan(self, dims: dict[str, tuple], device: torch.device) -> _AlgmPlan:
        f = self.factor
        s = f * f
        offset = 0
        g_count = 0
        srcs: list[Tensor] = []
        dsts: list[Tensor] = []
        for _, shape in dims.items():
            n = math.prod(shape[1:-1])
            if len(shape) == 6:
                _, h, w, t, bs, _ = shape
                wc = math.ceil(w / f)
                hc = math.ceil(h / f)
                idx = torch.arange(n).view(h, w, t, bs) + offset
                ii = torch.arange(h).view(h, 1, 1, 1).expand(h, w, t, bs)
                jj = torch.arange(w).view(1, w, 1, 1).expand(h, w, t, bs)
                tt = torch.arange(t).view(1, 1, t, 1).expand(h, w, t, bs)
                bb = torch.arange(bs).view(1, 1, 1, bs).expand(h, w, t, bs)
                gid = (((ii // f) * wc + jj // f) * t + tt) * bs + bb + g_count
                slot = (ii % f) * f + (jj % f)
                srcs.append(idx.reshape(-1))
                dsts.append((gid * s + slot).reshape(-1))
                g_count += hc * wc * t * bs
            offset += n
        n_tok = offset
        slot_src = torch.full((g_count * s,), n_tok, dtype=torch.long)
        group_of = torch.full((n_tok,), g_count, dtype=torch.long)
        slot_of = torch.zeros(n_tok, dtype=torch.long)
        if srcs:
            src, dst = torch.cat(srcs), torch.cat(dsts)
            slot_src[dst] = src
            group_of[src] = dst // s
            slot_of[src] = dst % s
        slot_src = slot_src.view(g_count, s)
        return _AlgmPlan(
            slot_src=slot_src.to(device),
            full=(slot_src < n_tok).all(-1).to(device),
            group_of=group_of.to(device),
            slot_of=slot_of.to(device),
            num_tokens=n_tok,
        )

    def plan(self, dims: dict[str, tuple], device: torch.device) -> _AlgmPlan:
        """Cached :meth:`_build_plan` (keyed on the per-modality token shapes)."""
        key = (tuple((k, tuple(v[1:-1])) for k, v in dims.items()), str(device))
        p = self._plans.get(key)
        if p is None:
            p = self._build_plan(dims, device)
            self._plans[key] = p
        return p

    @staticmethod
    def _slots(x: Tensor, p: _AlgmPlan) -> Tensor:
        """``[B, N, ...]`` -> ``[B, G, S, ...]`` (absent slots zero / False)."""
        b = x.shape[0]
        ext = torch.cat([x, x.new_zeros(b, 1, *x.shape[2:])], dim=1)
        g, s = p.slot_src.shape
        return ext.index_select(1, p.slot_src.reshape(-1)).view(b, g, s, *x.shape[2:])

    def select(
        self, tokens: Tensor, visible: Tensor | None, p: _AlgmPlan, fraction: float
    ) -> Tensor:
        """``[B, G]`` bool: the cells to merge (top ``floor(f * candidates)`` per sample)."""
        b = tokens.shape[0]
        g, s = p.slot_src.shape
        eligible = p.full.unsqueeze(0).expand(b, g)
        if visible is not None:
            eligible = eligible & self._slots(visible, p).all(-1)
        if g == 0 or fraction <= 0:
            return torch.zeros_like(eligible)
        with torch.no_grad():
            xn = F.normalize(self._slots(tokens, p).float(), dim=-1)
            tot = xn.sum(2)
            # mean pairwise cosine of the S children: (|sum|^2 - S) / (S (S - 1))
            score = ((tot * tot).sum(-1) - s) / (s * (s - 1))
            score = score.masked_fill(~eligible, float("-inf"))
            k = torch.floor(eligible.sum(1).float() * fraction).long()
            order = torch.argsort(score, dim=1, descending=True)
            rank = torch.empty_like(order).scatter_(
                1, order, torch.arange(g, device=order.device).expand(b, g)
            )
            return (rank < k.unsqueeze(1)) & eligible

    def merge(
        self,
        tokens: Tensor,
        positions: Tensor | None,
        merged: Tensor,
        p: _AlgmPlan,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        """Write each merged cell's mean into its slot-0 token.

        Returns ``(tokens, positions, dropped [B, N])``: ``dropped`` marks the other
        children of merged cells, to be removed from attention.
        """
        slot0 = p.slot_src[:, 0]  # every cell has a top-left token
        m = merged.unsqueeze(-1)
        mean = self._slots(tokens, p).mean(2)
        tokens = tokens.index_copy(
            1,
            slot0,
            torch.where(m, mean.to(tokens.dtype), tokens.index_select(1, slot0)),
        )
        if positions is not None:
            pmean = self._slots(positions, p).mean(2)
            positions = positions.index_copy(
                1,
                slot0,
                torch.where(
                    m, pmean.to(positions.dtype), positions.index_select(1, slot0)
                ),
            )
        merged_ext = torch.cat([merged, merged.new_zeros(merged.shape[0], 1)], dim=1)
        dropped = merged_ext.index_select(1, p.group_of) & (p.slot_of > 0)
        return tokens, positions, dropped

    @staticmethod
    def unmerge(tokens: Tensor, dropped: Tensor, p: _AlgmPlan) -> Tensor:
        """Copy every merged cell's slot-0 output to its dropped children."""
        b, _, d = tokens.shape
        o0 = tokens.index_select(1, p.slot_src[:, 0])
        o0 = torch.cat([o0, o0.new_zeros(b, 1, d)], dim=1).index_select(1, p.group_of)
        return torch.where(dropped.unsqueeze(-1), o0, tokens)


@dataclass
class AlgmConfig(Config):
    """Configuration for :class:`Algm` (see the module docstring)."""

    # merge after this block (0: block 0 runs on all tokens, blocks 1.. on the merged set)
    merge_after_block: int = 0
    factor: int = 2
    # merge fraction f ~ U[lo, hi] per training batch
    train_fraction_range: list[float] = field(default_factory=lambda: [0.5, 0.9])
    eval_fraction: float = 0.75

    def validate(self) -> None:
        """Validate the configuration."""
        if self.factor < 2:
            raise ValueError(f"factor must be >= 2, got {self.factor}")
        lo, hi = self.train_fraction_range
        if not 0.0 <= lo <= hi <= 1.0:
            raise ValueError(f"bad train_fraction_range {self.train_fraction_range}")
        if not 0.0 <= self.eval_fraction <= 1.0:
            raise ValueError(f"bad eval_fraction {self.eval_fraction}")

    def build(self, depth: int) -> Algm:
        """Build the module."""
        self.validate()
        if not 0 <= self.merge_after_block < depth - 1:
            raise ValueError(
                f"merge_after_block {self.merge_after_block} out of range for depth {depth}"
            )
        return Algm(
            merge_after_block=self.merge_after_block,
            factor=self.factor,
            train_fraction_range=tuple(self.train_fraction_range),
            eval_fraction=self.eval_fraction,
        )


__all__ = ["Algm", "AlgmConfig"]
