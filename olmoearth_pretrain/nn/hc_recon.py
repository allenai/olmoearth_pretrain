"""Per-patch capture reconstructor for the two-stage HC encoder (arms HCR / HCRL, 2026-12-11).

A training-only compression branch: it reads the HC encoder's raw stage-A CLS outputs
(``Encoder.forward(..., return_hc_cls=True)`` -> ``hc_cls_tokens``, ``num_cls * stage_a_dim``
per patch cell) and reconstructs every capture present at that patch, so stage A is pushed
to summarise all of a patch's captures in its CLS tokens.

Modelled on olmoearth_compress's patch compressor (run e4w384):

* ``z = LayerNorm(Linear(concat(CLS_1, ..., CLS_k)))`` per patch cell (its own projection,
  separate from stage B's ``hc_cls_norm``);
* one query per capture present at the cell, i.e. per (timestep, modality) with at least
  one non-missing pixel there, whether the encoder saw it or not:
  ``q = Linear(z) + Linear(fourier(day of year, relative time)) + modality embedding``
  (additive conditioning; no z token in the sequence);
* ``depth`` pre-norm self-attention blocks over one cell's queries only (key padding for
  absent captures; no attention across cells). With ``per_modality`` (arms HCRLM4 /
  HCRLM4d, 2026-12-12) every block parameter (both LayerNorms, q / k / v, the attention
  out-projection, the MLP) has one copy per modality, as stage A in arm HCRLM
  (``nn/hc_typed.py``): each query is normed and projected with its own modality's weights,
  the attention runs jointly over the cell's queries, and the out-projection and MLP again
  use the query's modality. Absent captures are not computed there (padding segment);
* per modality, a ``FlexiPatchReconstruction`` head from each query to its ``p x p x C``
  pixels at the batch's patch size;
* L1 on the normalized pixel values over every non-missing pixel and band of every
  reconstructed capture (pooled over modalities), plus per-modality seen / held L1 for
  logging (seen: pixels the online encoder saw; held: masked or target-only pixels).
"""

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributed.fsdp import fully_shard

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.encodings import (
    _DAYS_BEFORE_MONTH,
    PositionEncoding,
    timestamps_to_days,
)
from olmoearth_pretrain.nn.flexi_patch_embed import FlexiPatchReconstruction
from olmoearth_pretrain.nn.hc_typed import SortedLayout, TypedBlock
from olmoearth_pretrain.nn.tokenization import TokenizationConfig

HC_RECON_KEY = "_hc_recon"
NUM_HARMONICS = 4


def time_features(timestamps: Tensor, present: Tensor) -> Tensor:
    """Fourier features of day of year and of time relative to the sample's mean capture time.

    Args:
        timestamps: ``[B, T, 3]`` ``(day, month - 1, year)``.
        present: ``[B, T]`` bool, timesteps with at least one capture (they set the mean).

    Returns:
        ``[B, T, 4 * NUM_HARMONICS + 1]`` float32 features.
    """
    month = timestamps[..., 1].long().clamp(0, 11)
    doy = (
        _DAYS_BEFORE_MONTH.to(timestamps.device)[month]
        + timestamps[..., 0].float()
        - 1.0
    ) / 365.25
    days = timestamps_to_days(timestamps)
    w = present.float()
    mean = (days * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1.0)
    rel = (days - mean) / 365.25
    k = torch.arange(
        1, NUM_HARMONICS + 1, device=timestamps.device, dtype=torch.float32
    )
    a = 2 * math.pi * doy[..., None] * k
    b = math.pi * rel[..., None] * k
    return torch.cat([a.sin(), a.cos(), b.sin(), b.cos(), rel[..., None]], dim=-1)


class _ReconBlock(nn.Module):
    """Pre-norm self-attention block with a key-padding mask."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, x: Tensor, keep: Tensor) -> Tensor:
        """X ``[N, L, D]``, keep ``[N, L]`` bool (valid keys)."""
        n, length, dim = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(n, length, 3, self.num_heads, dim // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None])
        x = x + self.proj(a.transpose(1, 2).reshape(n, length, dim))
        return x + self.mlp(self.norm2(x))


class HcCaptureReconstructor(nn.Module):
    """Reconstructs every capture of a patch from the patch's stage-A CLS tokens."""

    def __init__(
        self,
        cls_dim: int,
        z_dim: int,
        dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        modality_names: list[str],
        max_patch_size: int,
        tokenization_config: TokenizationConfig | None = None,
        per_modality: bool = False,
    ):
        """Build the reconstructor (see the module docstring)."""
        super().__init__()
        self.modality_names = list(modality_names)
        self.per_modality = per_modality
        self.tokenization_config = tokenization_config or TokenizationConfig()
        self.z_proj = nn.Linear(cls_dim, z_dim)
        self.z_norm = nn.LayerNorm(z_dim)
        self.query_z = nn.Linear(z_dim, dim)
        self.query_time = nn.Linear(4 * NUM_HARMONICS + 1, dim)
        self.modality_embed = nn.Parameter(torch.zeros(len(self.modality_names), dim))
        if per_modality:
            self.blocks = nn.ModuleList(
                [
                    TypedBlock(
                        len(self.modality_names),
                        dim=dim,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=True,
                        norm_layer=nn.LayerNorm,
                        position_encoding=PositionEncoding.NONE,
                    )
                    for _ in range(depth)
                ]
            )
        else:
            self.blocks = nn.ModuleList(
                [_ReconBlock(dim, num_heads, mlp_ratio) for _ in range(depth)]
            )
        self.out_norm = nn.LayerNorm(dim)
        self.heads = nn.ModuleDict(
            {
                name: FlexiPatchReconstruction(
                    max_patch_size=max_patch_size,
                    out_chans=Modality.get(name).num_bands,
                    embedding_size=dim,
                )
                for name in self.modality_names
            }
        )
        # band -> its band set (mask channel) per modality, in the data's band order
        for name in self.modality_names:
            band_to_set = torch.zeros(Modality.get(name).num_bands, dtype=torch.long)
            for idx, bands in enumerate(
                self.tokenization_config.get_bandset_indices(name)
            ):
                band_to_set[torch.as_tensor(bands, dtype=torch.long)] = idx
            self.register_buffer(f"_band_to_set_{name}", band_to_set, persistent=False)
        self.apply(self._init_weights)
        nn.init.trunc_normal_(self.modality_embed, std=0.02)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def apply_fsdp(self, **fsdp_kwargs: Any) -> None:
        """Shard each block; the small layers stay with the root module."""
        for block in self.blocks:
            fully_shard(block, **fsdp_kwargs)

    def forward(
        self, cls_tokens: Tensor, x: MaskedOlmoEarthSample, patch_size: int
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Predict the pixels of every capture present at each cell.

        Args:
            cls_tokens: ``[B, n_h, n_w, cls_dim]`` raw stage-A CLS outputs.
            x: the masked sample (pixel values, masks and timestamps).
            patch_size: the batch's patch size.

        Returns:
            ``preds`` ``{modality: [B, H, W, T, C]}`` and ``present``
            ``{modality: [B, n_h, n_w, T]}`` (bool, captures that got a query).
        """
        batch_size, n_h, n_w, _ = cls_tokens.shape
        names = [n for n in self.modality_names if getattr(x, n, None) is not None]
        if not names:
            return {}, {}
        present = {}
        num_t = None
        for name in names:
            mask = getattr(x, x.get_masked_modality_name(name))
            b, h, w, t, s = mask.shape
            if h != n_h * patch_size or w != n_w * patch_size:
                raise ValueError(
                    f"{name} is {h}x{w} px but the CLS grid is {n_h}x{n_w} at ps {patch_size}"
                )
            if num_t is None:
                num_t = t
            elif t != num_t:
                raise ValueError("reconstructed modalities must share the time axis")
            m = (mask != MaskValue.MISSING.value).view(
                b, n_h, patch_size, n_w, patch_size, t, s
            )
            present[name] = m.any(dim=6).any(dim=4).any(dim=2)  # [B, n_h, n_w, T]
        assert num_t is not None
        num_m = len(names)
        keep = torch.stack([present[n] for n in names], dim=-1)  # [B, n_h, n_w, T, M]
        tf = time_features(x.timestamps, keep.any(-1).any(2).any(1))  # [B, T]

        z = self.z_norm(self.z_proj(cls_tokens))  # [B, n_h, n_w, z]
        mod_idx = torch.tensor(
            [self.modality_names.index(n) for n in names], device=z.device
        )
        q = (
            self.query_z(z)[:, :, :, None, None]
            + self.query_time(tf.to(z.dtype))[:, None, None, :, None]
            + self.modality_embed[mod_idx].to(z.dtype)[None, None, None, None]
        )  # [B, n_h, n_w, T, M, dim]
        dim = q.shape[-1]
        q = q.reshape(-1, num_t * num_m, dim)
        k = keep.reshape(-1, num_t * num_m)
        rows = k.any(1).nonzero().squeeze(1)  # cells with at least one capture
        h_out = q.new_zeros(q.shape)
        if rows.numel():
            qs, ks = q[rows], k[rows]
            if self.per_modality:
                # slot (t, m) -> its modality's type; absent captures = padding type
                slot_type = torch.where(
                    ks, mod_idx.repeat(num_t)[None], len(self.modality_names)
                )
                layout = SortedLayout(slot_type, len(self.modality_names), num_cls=0)
                xs = layout.to_sorted(qs)
                for blk in self.blocks:
                    xs = blk.forward_sorted(xs, layout, ks[:, None, None], None)
                qs = layout.to_layout(xs)
            else:
                for blk in self.blocks:
                    qs = blk(qs, ks)
            h_out = h_out.index_copy(0, rows, self.out_norm(qs).to(h_out.dtype))
        h_out = h_out.view(batch_size, n_h, n_w, num_t, num_m, dim)
        preds = {
            name: self.heads[name](h_out[..., i, :], patch_size=patch_size)
            for i, name in enumerate(names)
        }
        return preds, present

    def loss(
        self, preds: dict[str, Tensor], x: MaskedOlmoEarthSample
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """L1 over every non-missing pixel and band of the reconstructed captures.

        Returns the pooled mean (float32) and per-modality ``{m}_l1_seen`` / ``{m}_l1_held``
        metrics (detached; NaN-free: 0 when a part is empty).
        """
        total = None
        count = None
        metrics: dict[str, Tensor] = {}
        for name, pred in preds.items():
            mask = getattr(x, x.get_masked_modality_name(name))
            band_to_set = getattr(self, f"_band_to_set_{name}")
            mask_c = mask[..., band_to_set]  # [B, H, W, T, C]
            valid = mask_c != MaskValue.MISSING.value
            seen = mask_c == MaskValue.ONLINE_ENCODER.value
            target = getattr(x, name).float()
            err = torch.where(valid, (pred.float() - target).abs(), 0.0)
            s, c = err.sum(), valid.sum()
            total = s if total is None else total + s
            count = c if count is None else count + c
            with torch.no_grad():
                for part, sel in (("seen", seen), ("held", valid & ~seen)):
                    metrics[f"{name}_l1_{part}"] = (
                        torch.where(sel, err, 0.0).sum() / sel.sum().clamp(min=1)
                    ).detach()
        assert total is not None and count is not None
        return total / count.clamp(min=1), metrics


@dataclass
class HcReconConfig(Config):
    """Config for :class:`HcCaptureReconstructor` (arms HCR / HCRL / HCRLM, and their ps4 versions)."""

    cls_dim: int = 768
    z_dim: int = 768
    dim: int = 512
    depth: int = 8
    num_heads: int = 8
    mlp_ratio: float = 4.0
    modality_names: list[str] = field(
        default_factory=lambda: [
            Modality.SENTINEL2_L2A.name,
            Modality.SENTINEL1.name,
            Modality.LANDSAT.name,
        ]
    )
    max_patch_size: int = 8
    tokenization_config: TokenizationConfig | None = None
    # per-modality decoder block weights (arms HCRLM4 / HCRLM4d)
    per_modality: bool = False

    def __post_init__(self) -> None:
        """Coerce raw dicts to TokenizationConfig for checkpoint configs."""
        if isinstance(self.tokenization_config, dict):
            self.tokenization_config = TokenizationConfig(
                **{
                    k: v
                    for k, v in self.tokenization_config.items()
                    if k != Config.CLASS_NAME_FIELD
                }
            )

    def build(self) -> HcCaptureReconstructor:
        """Build the reconstructor."""
        if self.dim % self.num_heads:
            raise ValueError("dim must be divisible by num_heads")
        return HcCaptureReconstructor(
            cls_dim=self.cls_dim,
            z_dim=self.z_dim,
            dim=self.dim,
            depth=self.depth,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
            modality_names=self.modality_names,
            max_patch_size=self.max_patch_size,
            tokenization_config=self.tokenization_config,
            per_modality=self.per_modality,
        )
