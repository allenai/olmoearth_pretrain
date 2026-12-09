"""Sandwich (hierarchical fine/coarse) encoder blocks.

The patch embedding runs at the fine patch size (e.g. 4). Inside ``Encoder.apply_attn``
the transformer blocks are split into fine blocks, which run on the fine tokens, and
runs of consecutive coarse blocks, which run on a 2x2-merged grid (patch size 8 for a
fine patch size 4). Before each coarse run, a Swin-style patch merge turns every 2x2
cell of fine tokens (same modality, timestep and band set) into one coarse token:
LayerNorm over the concatenated children, then a linear map to the embedding size.
After the run, a linear map of the coarse run's update (output minus input) is split
into one vector per child (Swin "patch expanding") and added to the fine tokens, whose
residual stream is the skip path. The next fine block starts from those tokens, and
the final fine tokens feed the norm and the AttentionPooler as usual.

``coarse_block_ids = [1, 2, 3, 5, 6, 7, 9, 10, 11]`` on a 12-block encoder gives three
sections of [1 fine block, 3 coarse blocks].

Visibility: a coarse token is visible to the encoder iff at least one child is;
invisible children are zeroed before the merge, so masked content never reaches the
encoder. Pretraining should still mask whole 2x2 cells (``cell_grouped`` masking in
``train/masking.py``): with per-token masking most cells would be partial (zero slots)
in pretraining but full in fine-tuning, and the decoder would get a masked token's
visible cell siblings for free.

Grids with an odd number of rows or columns get partial cells at the bottom/right edge
(missing slots are zero). Modalities without a spatial grid pass through the coarse
runs as their own coarse tokens (they continue through the coarse blocks unchanged).

RoPE positions of a coarse token: the mean of its children's positions (the cell
centre in the same coordinate frame; the time coordinate is shared).
"""

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from olmoearth_pretrain.config import Config


@dataclass
class _Plan:
    """Static index plan for one set of per-modality token shapes."""

    child_src: Tensor  # [M] fine index of every grouped child
    child_dst: Tensor  # [M] g * S + slot: its slot in the dense [G, S] child grid
    num_groups: int
    single_src: Tensor  # [P] fine index of every pass-through token
    present: Tensor  # [G, S] bool, slot holds a child
    num_children: Tensor  # [G] number of children per group
    # every spatial modality has whole cells and nothing passes through: merge and
    # expand are plain reshapes; per modality (num tokens, h, w, t, band sets)
    even: bool = False
    mod_dims: list = field(default_factory=list)


@dataclass
class _WindowPlan:
    """Fine-block attention windows: ``fine_window`` x ``fine_window`` token squares."""

    idx: Tensor  # [nW, L] fine index of every window slot (N = padding)
    valid: Tensor  # [nW, L] bool, slot holds a token
    inv: Tensor  # [N] flat window slot (w * L + r) of every fine token
    full: bool  # no padding slots


class SandwichMerge(nn.Module):
    """Patch merge (fine -> coarse) and patch expand (coarse update -> fine) for one run."""

    def __init__(self, embedding_size: int, factor: int = 2):
        """Swin-style merge: LayerNorm(S*D) + Linear(S*D -> D); expand: Linear(D -> S*D)."""
        super().__init__()
        s = factor * factor
        self.norm = nn.LayerNorm(s * embedding_size)
        self.down = nn.Linear(s * embedding_size, embedding_size, bias=False)
        self.up = nn.Linear(embedding_size, s * embedding_size)


class Sandwich(nn.Module):
    """Index plans and merge layers for the fine/coarse block schedule (module docstring)."""

    def __init__(
        self,
        embedding_size: int,
        depth: int,
        coarse_block_ids: list[int],
        factor: int = 2,
        fine_window: int | None = None,
    ):
        """Split ``depth`` blocks into fine blocks and runs of coarse blocks.

        ``fine_window``: if set, the fine blocks attend only within square windows of
        ``fine_window`` x ``fine_window`` fine tokens (all timesteps and modalities of
        those cells); the coarse blocks stay global.
        """
        super().__init__()
        ids = sorted(set(coarse_block_ids))
        if not ids or ids[0] < 0 or ids[-1] >= depth:
            raise ValueError(f"coarse_block_ids {coarse_block_ids} out of range")
        if factor < 2:
            raise ValueError(f"factor must be >= 2, got {factor}")
        # schedule: list of ("fine" | "coarse", [block ids])
        schedule: list[tuple[str, list[int]]] = []
        for i in range(depth):
            kind = "coarse" if i in ids else "fine"
            if schedule and schedule[-1][0] == kind:
                schedule[-1][1].append(i)
            else:
                schedule.append((kind, [i]))
        self.schedule = schedule
        self.factor = factor
        if fine_window is not None and fine_window < 1:
            raise ValueError(f"fine_window must be >= 1, got {fine_window}")
        self.fine_window = fine_window
        self.embedding_size = embedding_size
        n_runs = sum(1 for k, _ in schedule if k == "coarse")
        self.merges = nn.ModuleList(
            [SandwichMerge(embedding_size, factor) for _ in range(n_runs)]
        )
        self._plans: dict = {}
        self._window_plans: dict = {}

    # ------------------------------------------------------------------ planning
    def _build_plan(self, dims: dict[str, tuple], device: torch.device) -> _Plan:
        f = self.factor
        s = f * f
        offset = 0
        child_src: list[Tensor] = []
        child_dst: list[Tensor] = []
        single: list[Tensor] = []
        g_count = 0
        even = True
        mod_dims = []
        for _, shape in dims.items():
            n = math.prod(shape[1:-1])
            if len(shape) == 6:
                _, h, w, t, bs, _ = shape
                hc, wc = math.ceil(h / f), math.ceil(w / f)
                idx = torch.arange(n).view(h, w, t, bs) + offset
                ii = torch.arange(h).view(h, 1, 1, 1).expand(h, w, t, bs)
                jj = torch.arange(w).view(1, w, 1, 1).expand(h, w, t, bs)
                tt = torch.arange(t).view(1, 1, t, 1).expand(h, w, t, bs)
                bb = torch.arange(bs).view(1, 1, 1, bs).expand(h, w, t, bs)
                # coarse tokens keep the fine layout order: (cell row, cell col, t, band set)
                gid = (((ii // f) * wc + jj // f) * t + tt) * bs + bb + g_count
                slot = (ii % f) * f + (jj % f)
                child_src.append(idx.reshape(-1))
                child_dst.append((gid * s + slot).reshape(-1))
                g_count += hc * wc * t * bs
                even = even and h % f == 0 and w % f == 0
                mod_dims.append((n, h, w, t, bs))
            else:
                single.append(torch.arange(n) + offset)
                even = False
            offset += n
        src = torch.cat(child_src) if child_src else torch.zeros(0, dtype=torch.long)
        dst = torch.cat(child_dst) if child_dst else torch.zeros(0, dtype=torch.long)
        present = torch.zeros(g_count * s, dtype=torch.bool)
        present[dst] = True
        present = present.view(g_count, s)
        return _Plan(
            child_src=src.to(device),
            child_dst=dst.to(device),
            num_groups=g_count,
            single_src=(
                torch.cat(single) if single else torch.zeros(0, dtype=torch.long)
            ).to(device),
            present=present.to(device),
            num_children=present.sum(-1).to(device),
            even=even,
            mod_dims=mod_dims,
        )

    def plan(self, dims: dict[str, tuple], device: torch.device) -> _Plan:
        """Cached :meth:`_build_plan` (keyed on the per-modality token shapes)."""
        key = (tuple((k, tuple(v[1:-1])) for k, v in dims.items()), str(device))
        p = self._plans.get(key)
        if p is None:
            p = self._build_plan(dims, device)
            self._plans[key] = p
        return p

    def window_plan(
        self, dims: dict[str, tuple], device: torch.device
    ) -> _WindowPlan | None:
        """Cached fine-block attention windows (None if ``fine_window`` is unset)."""
        if self.fine_window is None:
            return None
        key = (tuple((k, tuple(v[1:-1])) for k, v in dims.items()), str(device))
        wp = self._window_plans.get(key)
        if wp is None:
            wp = self._build_window_plan(dims, device)
            self._window_plans[key] = wp
        return wp

    def _build_window_plan(
        self, dims: dict[str, tuple], device: torch.device
    ) -> _WindowPlan:
        k = self.fine_window
        assert k is not None
        grids = {(sh[1], sh[2]) for sh in dims.values() if len(sh) == 6}
        if len(grids) != 1 or any(len(sh) != 6 for sh in dims.values()):
            raise NotImplementedError(
                "fine_window needs every modality on one spatial token grid"
            )
        h, w = grids.pop()
        nww = math.ceil(w / k)
        nw = math.ceil(h / k) * nww
        wids = []
        for _, shape in dims.items():
            _, _, _, t, bs, _ = shape
            ii = torch.arange(h).view(h, 1, 1, 1).expand(h, w, t, bs)
            jj = torch.arange(w).view(1, w, 1, 1).expand(h, w, t, bs)
            wids.append(((ii // k) * nww + jj // k).reshape(-1))
        wid = torch.cat(wids)
        n = wid.numel()
        order = torch.sort(wid, stable=True).indices
        counts = torch.bincount(wid, minlength=nw)
        length = int(counts.max())
        start = torch.cumsum(counts, 0) - counts
        rank = torch.arange(n) - start[wid[order]]
        flat = wid[order] * length + rank
        idx = torch.full((nw * length,), n, dtype=torch.long)
        idx[flat] = order
        inv = torch.empty(n, dtype=torch.long)
        inv[order] = flat
        valid = idx < n
        return _WindowPlan(
            idx=idx.view(nw, length).to(device),
            valid=valid.view(nw, length).to(device),
            inv=inv.to(device),
            full=bool(valid.all()),
        )

    @staticmethod
    def to_windows(x: Tensor, wp: _WindowPlan) -> Tensor:
        """``[B, N, ...]`` -> ``[B * nW, L, ...]`` (padding slots zero / False)."""
        b, n = x.shape[:2]
        ext = torch.cat([x, x.new_zeros(b, 1, *x.shape[2:])], dim=1)
        nw, length = wp.idx.shape
        out = ext.index_select(1, wp.idx.reshape(-1))
        return out.reshape(b * nw, length, *x.shape[2:])

    @staticmethod
    def from_windows(xw: Tensor, wp: _WindowPlan, b: int) -> Tensor:
        """``[B * nW, L, D]`` -> ``[B, N, D]``."""
        nw, length = wp.idx.shape
        return xw.reshape(b, nw * length, *xw.shape[2:]).index_select(1, wp.inv)

    # ------------------------------------------------------------------ helpers
    def _to_slots(self, x: Tensor, p: _Plan) -> Tensor:
        """``[B, N, ...]`` fine values -> ``[B, G, S, ...]`` (empty slots zero)."""
        b = x.shape[0]
        s = self.factor * self.factor
        out = x.new_zeros(b, p.num_groups * s, *x.shape[2:])
        out = out.index_copy(1, p.child_dst, x.index_select(1, p.child_src))
        return out.view(b, p.num_groups, s, *x.shape[2:])

    def _children_by_reshape(self, tokens: Tensor, p: _Plan) -> Tensor:
        """Whole-cell fast path of :meth:`_to_slots`: ``[B, N, D]`` -> ``[B, G, S * D]``."""
        f = self.factor
        b, _, d = tokens.shape
        outs = []
        offset = 0
        for n, h, w, t, bs in p.mod_dims:
            x = tokens[:, offset : offset + n].view(b, h // f, f, w // f, f, t, bs, d)
            x = x.permute(0, 1, 3, 5, 6, 2, 4, 7)  # b hc wc t bs fi fj d
            outs.append(x.reshape(b, -1, f * f * d))
            offset += n
        return torch.cat(outs, dim=1)

    def _fine_by_reshape(self, per_child: Tensor, p: _Plan) -> Tensor:
        """Inverse of :meth:`_children_by_reshape`: ``[B, G, S * D]`` -> ``[B, N, D]``."""
        f = self.factor
        b = per_child.shape[0]
        d = per_child.shape[-1] // (f * f)
        outs = []
        offset = 0
        for n, h, w, t, bs in p.mod_dims:
            g = n // (f * f)
            x = per_child[:, offset : offset + g]
            x = x.view(b, h // f, w // f, t, bs, f, f, d)
            x = x.permute(0, 1, 5, 2, 6, 3, 4, 7)  # b hc fi wc fj t bs d
            outs.append(x.reshape(b, n, d))
            offset += g
        return torch.cat(outs, dim=1)

    def coarse_visibility(self, visible: Tensor, p: _Plan) -> Tensor:
        """``[B, N]`` fine visibility -> ``[B, G + P]`` coarse (any child visible)."""
        vg = self._to_slots(visible, p).any(-1)
        return torch.cat([vg, visible.index_select(1, p.single_src)], dim=1)

    def coarse_positions(self, positions: Tensor, p: _Plan) -> Tensor:
        """Mean of the children's positions (cell centre); pass-through tokens unchanged."""
        pm = self._to_slots(positions, p).sum(2) / p.num_children.view(1, -1, 1).to(
            positions.dtype
        )
        return torch.cat([pm, positions.index_select(1, p.single_src)], dim=1)

    def merge(
        self, run: int, tokens: Tensor, visible: Tensor | None, p: _Plan
    ) -> Tensor:
        """Fine ``[B, N, D]`` -> coarse ``[B, G + P, D]`` (invisible children zeroed)."""
        if visible is not None:
            tokens = tokens * visible.unsqueeze(-1).to(tokens.dtype)
        m = self.merges[run]
        b, _, d = tokens.shape
        if p.even:
            children = self._children_by_reshape(tokens, p)
        else:
            children = self._to_slots(tokens, p).reshape(b, p.num_groups, -1)
        # autocast runs the linear layers in bf16; keep the residual stream's dtype
        coarse = m.down(m.norm(children)).to(tokens.dtype)
        return torch.cat([coarse, tokens.index_select(1, p.single_src)], dim=1)

    def expand(self, run: int, fine: Tensor, update: Tensor, p: _Plan) -> Tensor:
        """Add the coarse run's ``update [B, G + P, D]`` back to the fine tokens."""
        m = self.merges[run]
        b, n, d = fine.shape
        s = self.factor * self.factor
        g = p.num_groups
        per_child = m.up(update[:, :g]).to(fine.dtype)
        if p.even:
            return fine + self._fine_by_reshape(per_child, p)
        per_child = per_child.view(b, g * s, d)
        add = fine.new_zeros(b, n, d)
        add = add.index_copy(1, p.child_src, per_child.index_select(1, p.child_dst))
        if p.single_src.numel() > 0:
            add = add.index_copy(1, p.single_src, update[:, g:].to(fine.dtype))
        return fine + add


@dataclass
class SandwichConfig(Config):
    """Configuration for :class:`Sandwich` (see the module docstring)."""

    coarse_block_ids: list[int] = field(
        default_factory=lambda: [1, 2, 3, 5, 6, 7, 9, 10, 11]
    )
    factor: int = 2
    # fine blocks attend within fine_window x fine_window token windows; None = global
    fine_window: int | None = None

    def validate(self) -> None:
        """Validate the configuration."""
        if not self.coarse_block_ids:
            raise ValueError("coarse_block_ids must be non-empty")
        if self.factor < 2:
            raise ValueError(f"factor must be >= 2, got {self.factor}")

    def build(self, embedding_size: int, depth: int) -> Sandwich:
        """Build the module."""
        self.validate()
        return Sandwich(
            embedding_size=embedding_size,
            depth=depth,
            coarse_block_ids=self.coarse_block_ids,
            factor=self.factor,
            fine_window=self.fine_window,
        )


__all__ = ["Sandwich", "SandwichConfig", "SandwichMerge"]
