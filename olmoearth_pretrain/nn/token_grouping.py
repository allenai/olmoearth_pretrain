"""Encoder-side token grouping: fewer encoder tokens for time and modality.

The patch embedding still makes one token per (modality, cell, timestep, band set)
(``MultiModalPatchEmbeddings``, so the projection-only targets, which skip the
encoder's attention, stay per original token). Inside ``Encoder.apply_attn``, after
the composite encodings, a :class:`TokenGrouper` merges those tokens into fewer
encoder tokens, the transformer blocks and the AttentionPooler run on the merged
sequence, and every original token then gets back the output of the merged token it
belongs to (so ``tokens_and_masks`` keeps its per-modality layout; the decoder reads
only the location tokens).

Modes (``TokenGroupingConfig.mode``):

* ``"tstack"``: temporal stacking, constant factor. Each block of ``group_size``
  consecutive timesteps of one (modality, cell, band set) becomes one token: a linear
  map of the concatenated member tokens and their visibility flags (zero for a member
  the encoder may not see), added to the masked mean of the visible members. The
  linear map is zero-initialized, so the run starts from mean pooling. A partial last
  block is allowed; one timestep gives one token.
* ``"txattn"``: temporal cross-attention, constant count. Each (modality, cell, band
  set) gets ``min(T, group_size)`` tokens: learned queries cross-attend its visible
  per-timestep tokens; the output (zero-initialized projection) is added to the masked
  mean of the visible members.
* ``"modfuse"``: early modality fusion. The tokens of ``fuse_modalities`` (Sentinel-2,
  Sentinel-1, Landsat by default) at the same (cell, timestep) become one token, the
  same concat-and-linear map as ``"tstack"`` over the modality slots (a zero member
  plus its zero flag stands for a missing modality, and the learned weights on the
  flags act as missing-modality embeddings).

Every merged token is visible to the encoder iff at least one member is
(``MaskValue.ONLINE_ENCODER``); members the encoder may not see contribute nothing
(zeroed token and flag, excluded from the mean and the attention), so masked inputs
never reach the encoder. Tokens outside any group (static, temporal-only or non-fused
modalities, or decode-only maps) pass through unchanged.

RoPE positions of a merged token: its cell's (row, col), and as time the mean of its
visible members' times (``"tstack"``, ``"modfuse"``; the mean over all members if none
is visible) or, for ``"txattn"``, each query's attention-weighted member time (no
gradient).
"""

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskValue

GROUPING_MODES = ("tstack", "txattn", "modfuse")
DEFAULT_FUSE_MODALITIES = (
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
)


@dataclass
class _Plan:
    """Static index plan for one set of per-modality token shapes."""

    member_src: Tensor  # [M] original token index of every grouped member
    member_dst: Tensor  # [M] g * S + s, its slot in the dense [G, S] member grid
    num_groups: int
    num_slots: int
    single_src: Tensor  # [P] original token index of every pass-through token
    # txattn: per group, its number of output tokens (min(T, group_size)) and the
    # member count T (slots >= T are padding)
    group_num_queries: Tensor | None
    group_num_members: Tensor | None
    expand_idx: Tensor  # [N] output index of every original token
    num_out: int


class TokenGrouper(nn.Module):
    """Merge per-(modality, timestep) tokens into fewer encoder tokens (module docstring)."""

    def __init__(
        self,
        mode: str,
        embedding_size: int,
        group_size: int = 4,
        fuse_modalities: list[str] | None = None,
        num_heads: int = 8,
    ):
        """Build the merge layers for ``mode``."""
        super().__init__()
        if mode not in GROUPING_MODES:
            raise ValueError(f"mode must be one of {GROUPING_MODES}, got {mode!r}")
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        self.mode = mode
        self.group_size = group_size
        self.fuse_modalities = list(fuse_modalities or DEFAULT_FUSE_MODALITIES)
        self.embedding_size = embedding_size
        d = embedding_size
        if mode in ("tstack", "modfuse"):
            slots = group_size if mode == "tstack" else len(self.fuse_modalities)
            self.merge = nn.Linear(slots * (d + 1), d)
            self.merge._skip_custom_init = True  # type: ignore[attr-defined]
            nn.init.zeros_(self.merge.weight)
            nn.init.zeros_(self.merge.bias)
        else:
            if d % num_heads != 0:
                raise ValueError(f"num_heads {num_heads} must divide {d}")
            self.num_heads = num_heads
            self.queries = nn.Parameter(torch.randn(group_size, d) * 0.02)
            self.norm_kv = nn.LayerNorm(d)
            self.q_proj = nn.Linear(d, d)
            self.k_proj = nn.Linear(d, d)
            self.v_proj = nn.Linear(d, d)
            self.out_proj = nn.Linear(d, d)
            for lin in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
                lin._skip_custom_init = True  # type: ignore[attr-defined]
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        self._plans: dict = {}

    # ------------------------------------------------------------------ planning
    def _build_plan(self, dims: dict[str, tuple], device: torch.device) -> _Plan:
        """Index plan for per-modality token shapes ``dims`` (``x.shape`` per modality)."""
        offsets: dict[str, int] = {}
        n = 0
        for name, shape in dims.items():
            offsets[name] = n
            n += math.prod(shape[1:-1])
        total = n
        member_src: list[Tensor] = []
        member_dst: list[Tensor] = []
        group_count = 0
        gq: list[Tensor] = []
        gm: list[Tensor] = []
        grouped = torch.zeros(total, dtype=torch.bool)
        # out index for grouped members, filled per mode
        expand = torch.full((total,), -1, dtype=torch.long)
        s_total = 0

        if self.mode in ("tstack", "txattn"):
            k = self.group_size
            spatiotemporal = [nm for nm, sh in dims.items() if len(sh) == 6]
            s_total = (
                k
                if self.mode == "tstack"
                else max([dims[nm][3] for nm in spatiotemporal], default=1)
            )
            out_cursor = 0
            for nm in spatiotemporal:
                _, h, w, t, bs, _ = dims[nm]
                idx = torch.arange(h * w * t * bs).view(h, w, t, bs) + offsets[nm]
                tt = torch.arange(t).view(1, 1, t, 1).expand(h, w, t, bs)
                if self.mode == "tstack":
                    nblk = math.ceil(t / k)
                    # group id within modality: ((i * w + j) * nblk + t // k) * bs + b
                    cell = torch.arange(h * w).view(h, w, 1, 1).expand(h, w, t, bs)
                    b = torch.arange(bs).view(1, 1, 1, bs).expand(h, w, t, bs)
                    gid = (cell * nblk + tt // k) * bs + b + group_count
                    slot = tt % k
                    member_src.append(idx.reshape(-1))
                    member_dst.append((gid * s_total + slot).reshape(-1))
                    expand[idx.reshape(-1)] = gid.reshape(-1)
                    group_count += h * w * nblk * bs
                else:
                    q = min(t, k)
                    cell = torch.arange(h * w).view(h, w, 1, 1).expand(h, w, t, bs)
                    b = torch.arange(bs).view(1, 1, 1, bs).expand(h, w, t, bs)
                    gid = cell * bs + b + group_count  # one group per (cell, band set)
                    member_src.append(idx.reshape(-1))
                    member_dst.append((gid * s_total + tt).reshape(-1))
                    ng = h * w * bs
                    gq.append(torch.full((ng,), q, dtype=torch.long))
                    gm.append(torch.full((ng,), t, dtype=torch.long))
                    # member at time t reads query floor(t * q / t_total)
                    qi = (tt * q) // t
                    expand[idx.reshape(-1)] = (
                        out_cursor + (gid - group_count) * q + qi
                    ).reshape(-1)
                    out_cursor += ng * q
                    group_count += ng
                grouped[idx.reshape(-1)] = True
            num_group_out = group_count if self.mode == "tstack" else out_cursor
        else:  # modfuse
            fused = [
                nm for nm in self.fuse_modalities if nm in dims and len(dims[nm]) == 6
            ]
            ref = None
            usable = []
            for nm in fused:
                _, h, w, t, bs, _ = dims[nm]
                if ref is None:
                    ref = (h, w, t)
                if (h, w, t) == ref:
                    usable.append(nm)
            s_total = len(self.fuse_modalities)
            if len(usable) >= 1 and ref is not None:
                h, w, t = ref
                num_cells_t = h * w * t
                # one group per (cell, timestep); slot = modality position in
                # fuse_modalities; band sets beyond the first stay pass-through
                for nm in usable:
                    bs = dims[nm][4]
                    idx = torch.arange(h * w * t * bs).view(h, w, t, bs) + offsets[nm]
                    first = idx[..., 0].reshape(-1)
                    gid = torch.arange(num_cells_t)
                    slot = self.fuse_modalities.index(nm)
                    member_src.append(first)
                    member_dst.append(gid * s_total + slot)
                    expand[first] = gid
                    grouped[first] = True
                group_count = num_cells_t
            num_group_out = group_count

        single = torch.nonzero(~grouped).flatten()
        expand[single] = num_group_out + torch.arange(single.numel())
        assert bool((expand >= 0).all())
        plan = _Plan(
            member_src=(
                torch.cat(member_src)
                if member_src
                else torch.zeros(0, dtype=torch.long)
            ).to(device),
            member_dst=(
                torch.cat(member_dst)
                if member_dst
                else torch.zeros(0, dtype=torch.long)
            ).to(device),
            num_groups=group_count,
            num_slots=max(s_total, 1),
            single_src=single.to(device),
            group_num_queries=torch.cat(gq).to(device) if gq else None,
            group_num_members=torch.cat(gm).to(device) if gm else None,
            expand_idx=expand.to(device),
            num_out=num_group_out + single.numel(),
        )
        return plan

    def plan(self, dims: dict[str, tuple], device: torch.device) -> _Plan:
        """Cached :meth:`_build_plan`."""
        key = (tuple((k, tuple(v[1:-1])) for k, v in dims.items()), str(device))
        p = self._plans.get(key)
        if p is None:
            p = self._build_plan(dims, device)
            self._plans[key] = p
        return p

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        tokens: Tensor,
        mask: Tensor,
        positions: Tensor | None,
        dims: dict[str, tuple],
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
        """Merge ``tokens [B, N, D]`` (collapsed in ``dims`` order).

        Returns merged ``tokens [B, N', D]``, ``mask [B, N']`` (ONLINE_ENCODER iff any
        member is), ``positions [B, N', P]`` (or None) and ``expand_idx [N]``, the
        merged index of every original token.
        """
        p = self.plan(dims, tokens.device)
        b, _, d = tokens.shape
        g, s = p.num_groups, p.num_slots
        visible = mask == MaskValue.ONLINE_ENCODER.value  # [B, N]

        outs: list[Tensor] = []
        out_mask: list[Tensor] = []
        out_pos: list[Tensor] = []
        if g > 0:
            members = tokens.new_zeros(b, g * s, d)
            members[:, p.member_dst] = tokens[:, p.member_src]
            members = members.view(b, g, s, d)
            vis = torch.zeros(b, g * s, dtype=torch.bool, device=tokens.device)
            vis[:, p.member_dst] = visible[:, p.member_src]
            vis = vis.view(b, g, s)
            present = torch.zeros(g * s, dtype=torch.bool, device=tokens.device)
            present[p.member_dst] = True
            present = present.view(g, s)
            visf = vis.to(tokens.dtype).unsqueeze(-1)  # [B, G, S, 1]
            members = members * visf
            count = visf.sum(2)  # [B, G, 1]
            mean = members.sum(2) / count.clamp(min=1)
            any_vis = vis.any(-1)  # [B, G]
            pos_members = None
            if positions is not None:
                pm = positions.new_zeros(b, g * s, positions.shape[-1])
                pm[:, p.member_dst] = positions[:, p.member_src]
                pos_members = pm.view(b, g, s, -1)
            if self.mode in ("tstack", "modfuse"):
                merged = mean + self.merge(
                    torch.cat([members, visf], dim=-1).reshape(b, g, s * (d + 1))
                )
                outs.append(merged)
                out_mask.append(any_vis)
                if pos_members is not None:
                    w = vis.to(pos_members.dtype)
                    w = torch.where(
                        any_vis.unsqueeze(-1), w, present.to(w.dtype).expand_as(w)
                    )
                    w = w / w.sum(-1, keepdim=True).clamp(min=1)
                    out_pos.append((pos_members * w.unsqueeze(-1)).sum(2))
            else:
                merged, mpos = self._cross_attend(
                    members, vis, present, any_vis, mean, pos_members, p
                )
                outs.append(merged)
                q_counts = p.group_num_queries
                assert q_counts is not None
                out_mask.append(any_vis.repeat_interleave(q_counts, dim=1))
                if mpos is not None:
                    out_pos.append(mpos)
        if p.single_src.numel() > 0:
            outs.append(tokens[:, p.single_src])
            out_mask.append(visible[:, p.single_src])
            if positions is not None:
                out_pos.append(positions[:, p.single_src])
        new_tokens = torch.cat(outs, dim=1)
        new_vis = torch.cat(out_mask, dim=1)
        new_mask = torch.where(
            new_vis,
            torch.full_like(new_vis, MaskValue.ONLINE_ENCODER.value, dtype=mask.dtype),
            torch.full_like(new_vis, MaskValue.MISSING.value, dtype=mask.dtype),
        )
        new_pos = torch.cat(out_pos, dim=1) if positions is not None else None
        return new_tokens, new_mask, new_pos, p.expand_idx

    def _cross_attend(
        self,
        members: Tensor,
        vis: Tensor,
        present: Tensor,
        any_vis: Tensor,
        mean: Tensor,
        pos_members: Tensor | None,
        p: _Plan,
    ) -> tuple[Tensor, Tensor | None]:
        """``txattn``: ``min(T, group_size)`` queries per group over its visible members."""
        b, g, s, d = members.shape
        h = self.num_heads
        k = self.group_size
        kv = self.norm_kv(members)
        keys = self.k_proj(kv).view(b, g, s, h, d // h).permute(0, 1, 3, 2, 4)
        vals = self.v_proj(kv).view(b, g, s, h, d // h).permute(0, 1, 3, 2, 4)
        q = self.q_proj(self.queries).view(k, h, d // h).permute(1, 0, 2)  # [H, k, dh]
        # attend over visible members; a group with none visible attends over its
        # present members instead (its output is dropped by the mask, this only keeps
        # the softmax finite)
        allowed = torch.where(any_vis.unsqueeze(-1), vis, present.unsqueeze(0))
        logits = torch.einsum("hqe,bghse->bghqs", q, keys) / math.sqrt(d // h)
        logits = logits.masked_fill(~allowed[:, :, None, None, :], float("-inf"))
        attn = logits.softmax(-1)  # [B, G, H, k, S]
        out = torch.einsum("bghqs,bghse->bgqhe", attn, vals).reshape(b, g, k, d)
        out = mean.unsqueeze(2) + self.out_proj(out)  # [B, G, k, D]
        q_counts = p.group_num_queries
        assert q_counts is not None
        keep = torch.arange(k, device=members.device)[None, :] < q_counts[:, None]
        merged = out[:, keep]  # [B, sum_g q_g, D] in group-major order
        mpos = None
        if pos_members is not None:
            a = attn.detach().mean(2).to(pos_members.dtype)  # [B, G, k, S]
            qpos = torch.einsum("bgqs,bgsp->bgqp", a, pos_members)
            mpos = qpos[:, keep]
        return merged, mpos


@dataclass
class TokenGroupingConfig(Config):
    """Configuration for :class:`TokenGrouper` (see the module docstring)."""

    mode: str = "tstack"
    group_size: int = 4
    fuse_modalities: list[str] = field(
        default_factory=lambda: list(DEFAULT_FUSE_MODALITIES)
    )
    num_heads: int = 8

    def validate(self) -> None:
        """Validate the configuration."""
        if self.mode not in GROUPING_MODES:
            raise ValueError(f"mode must be one of {GROUPING_MODES}, got {self.mode!r}")
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}")

    def build(self, embedding_size: int) -> TokenGrouper:
        """Build the module."""
        self.validate()
        return TokenGrouper(
            mode=self.mode,
            embedding_size=embedding_size,
            group_size=self.group_size,
            fuse_modalities=self.fuse_modalities,
            num_heads=self.num_heads,
        )


__all__ = ["TokenGrouper", "TokenGroupingConfig", "GROUPING_MODES"]
