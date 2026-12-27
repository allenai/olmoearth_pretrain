"""Trained-in adaptive temporal token merging for the encoder (arm TM).

The temporal counterpart of ``nn/algm.py`` (spatial 2x2 cell merging). After the first
``merge_after_block + 1`` blocks run on all tokens, every pair of temporally adjacent
tokens ``(t, t + 1)`` with the same spatial cell, modality and band set is a merge
candidate (an *edge*) if both tokens exist and are visible. Edges are scored by the
cosine similarity of the two tokens, and per sample the ``k`` most similar edges are
selected, ``k = floor(f * num_visible_tokens)`` capped at the number of candidate edges.
Each selected edge removes exactly one token: the selected edges of a line (one cell,
modality and band set across time) form runs of consecutive timesteps, and every run
becomes one token, the mean of its members, held by the run's first member (RoPE
position: the members' mean, so the temporal coordinate is their mean time and the
spatial coordinates are unchanged). The other members are removed from attention, and
the remaining blocks run on the reduced sequence. Afterwards every removed token gets a
copy of its run's output (unmerge), so the norm, the AttentionPooler and the decoder see
the full token set as usual.

The fraction ``f`` is drawn per batch from ``train_fraction_range`` in training and is
``eval_fraction`` in eval mode; ``fraction_override`` (set by fine-tuning harnesses,
which run in train mode) replaces both. When every sample has at least ``k`` candidate
edges (fine-tuning batches with all tokens present and T >= 2), every sample keeps the
same number of tokens (no padding). Samples with one timestep have no edges and are not
reduced.

Visibility: masked or missing tokens never merge (their edges are not candidates), so
masked content never reaches the encoder. In the inference fast pass (no visibility),
every edge between present tokens is a candidate.
"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from olmoearth_pretrain.config import Config


@dataclass
class _TmergePlan:
    """Static line plan for one set of per-modality token shapes."""

    line_src: Tensor  # [L, T] fine index of every line slot (N = absent)
    edge_ok: Tensor  # [L, T - 1] bool, both ends of the edge present
    num_tokens: int


class Tmerge(nn.Module):
    """Line plans and the merge/unmerge ops (module docstring). Has no parameters."""

    def __init__(
        self,
        merge_after_block: int = 0,
        train_fraction_range: tuple[float, float] = (0.4, 0.6),
        eval_fraction: float = 0.5,
    ):
        """See :class:`TmergeConfig`."""
        super().__init__()
        self.merge_after_block = merge_after_block
        self.train_fraction_range = tuple(train_fraction_range)
        self.eval_fraction = eval_fraction
        # set by fine-tuning / benchmarks; replaces the train draw and eval_fraction
        self.fraction_override: float | None = None
        self._plans: dict = {}

    def fraction(self) -> float:
        """Merge fraction (target share of visible tokens removed) for this forward."""
        if self.fraction_override is not None:
            return float(self.fraction_override)
        if self.training:
            lo, hi = self.train_fraction_range
            return lo + (hi - lo) * torch.rand(()).item()
        return self.eval_fraction

    def _build_plan(self, dims: dict[str, tuple], device: torch.device) -> _TmergePlan:
        offset = 0
        lines: list[Tensor] = []
        for _, shape in dims.items():
            n = math.prod(shape[1:-1])
            if len(shape) == 6:
                _, h, w, t, bs, _ = shape
                idx = torch.arange(n).view(h, w, t, bs) + offset
                lines.append(idx.permute(0, 1, 3, 2).reshape(h * w * bs, t))
            offset += n
        n_tok = offset
        t_max = max((x.shape[1] for x in lines), default=1)
        if lines:
            line_src = torch.cat(
                [F.pad(x, (0, t_max - x.shape[1]), value=n_tok) for x in lines]
            )
        else:
            line_src = torch.zeros((0, t_max), dtype=torch.long)
        present = line_src < n_tok
        edge_ok = present[:, :-1] & present[:, 1:]
        return _TmergePlan(
            line_src=line_src.to(device), edge_ok=edge_ok.to(device), num_tokens=n_tok
        )

    def plan(self, dims: dict[str, tuple], device: torch.device) -> _TmergePlan:
        """Cached :meth:`_build_plan` (keyed on the per-modality token shapes)."""
        key = (tuple((k, tuple(v[1:-1])) for k, v in dims.items()), str(device))
        p = self._plans.get(key)
        if p is None:
            p = self._build_plan(dims, device)
            self._plans[key] = p
        return p

    @staticmethod
    def _lines(x: Tensor, p: _TmergePlan) -> Tensor:
        """``[B, N, ...]`` -> ``[B, L, T, ...]`` (absent slots zero / False)."""
        b = x.shape[0]
        ext = torch.cat([x, x.new_zeros(b, 1, *x.shape[2:])], dim=1)
        nl, t = p.line_src.shape
        return ext.index_select(1, p.line_src.reshape(-1)).view(b, nl, t, *x.shape[2:])

    def select(
        self, tokens: Tensor, visible: Tensor | None, p: _TmergePlan, fraction: float
    ) -> Tensor:
        """``[B, L, T - 1]`` bool: the edges to merge (top ``k`` per sample)."""
        b = tokens.shape[0]
        nl, t = p.line_src.shape
        eligible = p.edge_ok.unsqueeze(0).expand(b, nl, t - 1)
        if visible is not None:
            vl = self._lines(visible, p)
            eligible = eligible & vl[:, :, :-1] & vl[:, :, 1:]
            n_vis = visible.sum(1)
        else:
            n_vis = torch.full((b,), p.num_tokens, device=tokens.device)
        eligible = eligible.reshape(b, -1)
        e = eligible.shape[1]
        if e == 0 or fraction <= 0:
            return torch.zeros_like(eligible).view(b, nl, t - 1)
        with torch.no_grad():
            xn = F.normalize(self._lines(tokens, p).float(), dim=-1)
            score = (xn[:, :, :-1] * xn[:, :, 1:]).sum(-1).reshape(b, -1)
            score = score.masked_fill(~eligible, float("-inf"))
            k = torch.minimum(
                torch.floor(n_vis.float() * fraction).long(), eligible.sum(1)
            )
            order = torch.argsort(score, dim=1, descending=True)
            rank = torch.empty_like(order).scatter_(
                1, order, torch.arange(e, device=order.device).expand(b, e)
            )
            return ((rank < k.unsqueeze(1)) & eligible).view(b, nl, t - 1)

    def roots(self, merged: Tensor, p: _TmergePlan) -> Tensor:
        """``[B, N]``: the token holding each token's run (itself if not merged)."""
        b, nl, _ = merged.shape
        t = p.line_src.shape[1]
        n = p.num_tokens
        start = torch.ones(b, nl, t, dtype=torch.bool, device=merged.device)
        start[:, :, 1:] = ~merged
        tpos = torch.arange(t, device=merged.device).expand(b, nl, t)
        rootpos = torch.cummax(torch.where(start, tpos, 0), dim=-1).values
        src = p.line_src.unsqueeze(0).expand(b, nl, t)
        root_tok = torch.gather(src, 2, rootpos)
        root_of = torch.arange(n + 1, device=merged.device).expand(b, n + 1).clone()
        root_of.scatter_(1, src.reshape(b, -1), root_tok.reshape(b, -1))
        return root_of[:, :n]

    @staticmethod
    def _run_mean(x: Tensor, root_of: Tensor) -> tuple[Tensor, Tensor]:
        """Per-run mean written at each run's root, and the run sizes ``[B, N]``."""
        xf = x.float()
        idx = root_of.unsqueeze(-1).expand_as(xf)
        sums = torch.zeros_like(xf).scatter_add_(1, idx, xf)
        cnt = torch.zeros(root_of.shape, device=x.device).scatter_add_(
            1, root_of, torch.ones(root_of.shape, device=x.device)
        )
        return sums / cnt.clamp(min=1).unsqueeze(-1), cnt

    def merge(
        self,
        tokens: Tensor,
        positions: Tensor | None,
        merged: Tensor,
        p: _TmergePlan,
    ) -> tuple[Tensor, Tensor | None, Tensor, Tensor]:
        """Write each run's mean into its first member.

        Returns ``(tokens, positions, dropped [B, N], root_of [B, N])``: ``dropped``
        marks the other members of merged runs, to be removed from attention.
        """
        root_of = self.roots(merged, p)
        n = p.num_tokens
        dropped = root_of != torch.arange(n, device=root_of.device)
        mean, cnt = self._run_mean(tokens, root_of)
        multi = (cnt > 1).unsqueeze(-1)
        tokens = torch.where(multi, mean.to(tokens.dtype), tokens)
        if positions is not None:
            pmean, _ = self._run_mean(positions, root_of)
            positions = torch.where(multi, pmean.to(positions.dtype), positions)
        return tokens, positions, dropped, root_of

    @staticmethod
    def unmerge(tokens: Tensor, dropped: Tensor, root_of: Tensor) -> Tensor:
        """Copy every run's output (at its root) to its dropped members."""
        src = torch.gather(
            tokens, 1, root_of.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
        )
        return torch.where(dropped.unsqueeze(-1), src, tokens)


@dataclass
class TmergeConfig(Config):
    """Configuration for :class:`Tmerge` (see the module docstring)."""

    # merge after this block (0: block 0 runs on all tokens, blocks 1.. on the merged set)
    merge_after_block: int = 0
    # target share of visible tokens removed, f ~ U[lo, hi] per training batch
    train_fraction_range: list[float] = field(default_factory=lambda: [0.4, 0.6])
    eval_fraction: float = 0.5

    def validate(self) -> None:
        """Validate the configuration."""
        lo, hi = self.train_fraction_range
        if not 0.0 <= lo <= hi <= 1.0:
            raise ValueError(f"bad train_fraction_range {self.train_fraction_range}")
        if not 0.0 <= self.eval_fraction <= 1.0:
            raise ValueError(f"bad eval_fraction {self.eval_fraction}")

    def build(self, depth: int) -> Tmerge:
        """Build the module."""
        self.validate()
        if not 0 <= self.merge_after_block < depth - 1:
            raise ValueError(
                f"merge_after_block {self.merge_after_block} out of range for depth {depth}"
            )
        return Tmerge(
            merge_after_block=self.merge_after_block,
            train_fraction_range=tuple(self.train_fraction_range),
            eval_fraction=self.eval_fraction,
        )


__all__ = ["Tmerge", "TmergeConfig"]
