"""Mixed-resolution tokens ("split where complex") for the OlmoEarth encoder.

The input is tokenized at patch size ``P`` (8) everywhere, and the top ``fraction`` of
the encoder-visible ``P x P`` cells ranked by pixel heterogeneity are replaced by their
four ``P/2`` tokens. Both token sets come from the same FlexiViT patch embedding
(kernel resized to each size), carry the usual channel/time encodings, and sit in the
same RoPE frame at their own centres; the encoder blocks see one sequence of both.

How it maps onto the stock encoder path:

* Both token grids are built as usual. Encoder-visible coarse tokens of split cells and
  every fine token of an unsplit cell are marked MISSING for the encoder (only), so the
  standard masked-token removal packs exactly the mixed set into the sequence.
* Fine-token RoPE coordinates are moved into the coarse frame: a token's coordinate is
  its index times its own pixel pitch, i.e. its top-left pixel, while a coarse token's
  centre sits ``P/2`` pixels from its top-left. Shifting the fine coordinates by
  ``-P/4`` pixels puts every token at ``centre - (P/2 - 1/2)`` in both sets.
* The AttentionPooler reads the packed mixed sequence (keys at their own positions)
  with the location-query grid of patch size ``P``; the decoder only reads location
  tokens, so it is unchanged.
* The per-modality patch-token output keeps the ``P`` grid and the original masks; a
  split cell's coarse token is the mean of its four fine tokens.

Heterogeneity score (deterministic, cheap): per cell, the within-cell pixel variance
over each band and timestep, averaged over the encoder-visible (band, timestep) pairs,
divided by the sample's mean over cells per modality, and summed over the image
modalities. Only encoder-visible pixels contribute, and only cells with at least one
encoder-visible token are ranked; ``fraction`` counts those cells.

Supports RoPE position encodings and padded (non-flash) attention, without token exit,
searchlight or block capture.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from einops import reduce
from torch import Tensor

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue

if TYPE_CHECKING:
    from olmoearth_pretrain.nn.flexi_vit import Encoder

# Image modalities whose pixels drive the split score (others are maps/labels).
SCORE_MODALITIES = ("sentinel2_l2a", "sentinel1", "landsat")
_ONLINE = MaskValue.ONLINE_ENCODER.value
_MISSING = MaskValue.MISSING.value
# Module switch (for profiling): pass no attention mask when no sample is padded.
DROP_MASK_WHEN_UNPADDED = True


def cell_heterogeneity(x: MaskedOlmoEarthSample, patch_size: int) -> Tensor | None:
    """Per-cell split score ``[B, h, w]`` (higher = more heterogeneous); None if no image data.

    Cells with no encoder-visible pixels in any scored modality get ``-inf``.
    """
    total: Tensor | None = None
    any_visible: Tensor | None = None
    for name in SCORE_MODALITIES:
        data = getattr(x, name, None)
        mask = getattr(x, MaskedOlmoEarthSample.get_masked_modality_name(name), None)
        if data is None or mask is None:
            continue
        b, hh, ww = data.shape[:3]
        h, w = hh // patch_size, ww // patch_size
        data = data[:, : h * patch_size, : w * patch_size].float()
        # pixel visible at (t) if any band set of it is encoder-visible
        vis = (mask[:, : h * patch_size, : w * patch_size] == _ONLINE).any(-1)
        vis = vis.float()  # [B, H, W, T]
        d = data.reshape(b, h, patch_size, w, patch_size, *data.shape[3:])
        v = vis.reshape(b, h, patch_size, w, patch_size, vis.shape[-1])
        n = v.sum(dim=(2, 4))  # [B, h, w, T]
        vw = v[..., None]
        mean = (d * vw).sum(dim=(2, 4)) / n.clamp_min(1)[..., None]
        sq = ((d - mean[:, :, None, :, None]) ** 2 * vw).sum(dim=(2, 4))
        var = sq / n.clamp_min(1)[..., None]  # [B, h, w, T, C]
        ok = (n >= 2).float()  # [B, h, w, T]
        cnt = ok.sum(-1)  # [B, h, w]
        score = (var.mean(-1) * ok).sum(-1) / cnt.clamp_min(1)
        has = cnt > 0
        denom = (score * has).sum(dim=(1, 2)) / has.sum(dim=(1, 2)).clamp_min(1)
        score = score / denom.clamp_min(1e-12)[:, None, None]
        total = score if total is None else total + score
        any_visible = has if any_visible is None else any_visible | has
    if total is None or any_visible is None:
        return None
    return total.masked_fill(~any_visible, float("-inf"))


def select_split_cells(
    score: Tensor, fraction: float, eligible: Tensor | None = None
) -> Tensor:
    """Bool ``[B, h, w]``: the top ``fraction`` of each sample's eligible cells by score."""
    b, h, w = score.shape
    if eligible is None:
        eligible = torch.isfinite(score)
    flat = score.reshape(b, -1).masked_fill(~eligible.reshape(b, -1), float("-inf"))
    k = torch.round(eligible.reshape(b, -1).sum(-1).float() * fraction).long()  # [B]
    order = flat.argsort(dim=-1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(h * w, device=score.device).expand(b, -1))
    return (rank < k[:, None]).reshape(b, h, w) & eligible


def _gather(x: Tensor, idx: Tensor) -> Tensor:
    """X [B, N, C] at idx [B, M] -> [B, M, C]."""
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))


def _expand_cells(cells: Tensor, like: Tensor) -> Tensor:
    """[B, h, w] -> broadcastable against a [B, h, w, ...] mask."""
    return cells.reshape(*cells.shape, *([1] * (like.ndim - 3)))


def mixres_apply_attn(
    enc: Encoder,
    x: MaskedOlmoEarthSample,
    patch_size: int,
    input_res: int,
    fraction: float,
    location_query_patch_size: int | None = None,
    skip_attention_pooler: bool = False,
    split: Tensor | None = None,
) -> tuple[dict[str, Tensor], dict[str, Any] | None, dict[str, Any] | None]:
    """Patch-embed + encoder blocks + AttentionPooler with mixed ``P`` / ``P/2`` tokens.

    Returns the same triple as ``Encoder.apply_attn``. ``split`` overrides the scored
    cell selection (bool ``[B, h, w]``).
    """
    # Late import: flexi_vit imports this module.
    from olmoearth_pretrain.nn.encodings import PositionEncoding
    from olmoearth_pretrain.nn.flexi_vit import CompositeEncodings

    if patch_size % 2:
        raise ValueError(f"mixed-res needs an even patch size, got {patch_size}")
    if not PositionEncoding.is_rope(enc.position_encoding):
        raise NotImplementedError("mixed-res tokens need a RoPE position encoding")
    if enc.use_flash_attn:
        raise NotImplementedError("mixed-res tokens need padded (non-flash) attention")
    fine = patch_size // 2
    is_3d = PositionEncoding.is_3d_rope(enc.position_encoding)

    x8 = enc.patch_embeddings.forward(x, patch_size)
    x4 = enc.patch_embeddings.forward(x, fine)
    tok8, masks8, dims8 = enc.split_tokens_masks_and_dims(x8)
    tok4, masks4, dims4 = enc.split_tokens_masks_and_dims(x4)
    grid = enc._patch_grid_hw(tok8)

    if split is None:
        score = cell_heterogeneity(x, patch_size)
        if score is None:
            split = torch.zeros(
                x.batch_size, *grid, dtype=torch.bool, device=x.timestamps.device
            )
        else:
            split = select_split_cells(score[:, : grid[0], : grid[1]], fraction)
    split4 = split.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)

    enc_masks8: dict[str, Tensor] = {}
    enc_masks4: dict[str, Tensor] = {}
    for name in tok8:
        mname = MaskedOlmoEarthSample.get_masked_modality_name(name)
        m8, m4 = masks8[mname], masks4[mname]
        if Modality.get(name).is_spatial:
            s8 = _expand_cells(split, m8)
            enc_masks8[mname] = torch.where(
                s8 & (m8 == _ONLINE), torch.full_like(m8, _MISSING), m8
            )
            enc_masks4[mname] = torch.where(
                _expand_cells(split4, m4), m4, torch.full_like(m4, _MISSING)
            )
        else:
            enc_masks8[mname] = m8
            enc_masks4[mname] = torch.full_like(m4, _MISSING)

    timestamps = x.timestamps
    enc8 = enc.composite_encodings.forward(tok8, timestamps, patch_size, input_res)
    enc4 = enc.composite_encodings.forward(tok4, timestamps, fine, input_res)
    pos8 = enc.build_rope_positions(
        tok8, enc_masks8, patch_size, input_res, timestamps=timestamps
    )
    pos4 = enc.build_rope_positions(
        tok4, enc_masks4, fine, input_res, timestamps=timestamps
    )
    assert pos8 is not None and pos4 is not None
    # Fine tokens into the coarse frame (see module docstring).
    shift = -(patch_size / 4) * input_res / 10.0 * enc.rope_coordinate_scale
    pos4 = pos4.clone()
    pos4[..., -2:] += shift

    enc8.update(enc_masks8)
    enc4.update(enc_masks4)
    t8, m8 = enc.collapse_and_combine_hwtc(enc8)
    t4, m4 = enc.collapse_and_combine_hwtc(enc4)
    n8 = t8.shape[1]
    tokens = torch.cat([t8, t4], dim=1)
    mask = torch.cat([m8, m4], dim=1)
    positions = torch.cat([pos8, pos4], dim=1)
    pooler_positions = positions[..., 1:] if is_3d else positions

    # Pack the encoder-visible tokens to the front (stable, so in sequence order),
    # cutting the index list before gathering: only kept tokens are moved.
    keep = mask == _ONLINE
    sorted_keep, order = torch.sort(
        keep.to(torch.int8), dim=1, descending=True, stable=True
    )
    max_seqlen = sorted_keep.sum(-1).max()
    idx = order[:, :max_seqlen]
    new_mask = sorted_keep[:, :max_seqlen].bool()
    tokens = _gather(tokens, idx)
    positions = _gather(positions, idx)
    pooler_positions = _gather(pooler_positions, idx)
    attn_mask = enc._maybe_get_attn_mask(new_mask, fast_pass=False)
    # Equal-length samples (e.g. inference with no missing inputs: every sample splits
    # the same number of cells) have no padding, so drop the mask and let SDPA use its
    # flash kernel.
    key_mask: Tensor | None = new_mask
    if DROP_MASK_WHEN_UNPADDED and bool(new_mask.all()):
        attn_mask = key_mask = None
    if enc.has_register_tokens:
        tokens, attn_mask = enc.add_register_tokens_and_masks(tokens, attn_mask)
        positions = enc.add_register_positions(positions)
    for blk in enc.blocks:
        tokens = blk(
            x=tokens,
            cu_seqlens=None,
            max_seqlen=max_seqlen,
            attn_mask=attn_mask,
            rope_positions=positions,
        )
    enc._captured_block_outputs = []
    token_norm_stats = None
    if enc.has_register_tokens:
        tokens, register_tokens = enc.pop_register_tokens(tokens)
        if enc.log_token_norm_stats:
            token_norm_stats = enc.get_token_norm_stats(tokens, register_tokens)
    tokens = enc.norm(tokens)

    location_token_output = None
    if enc.attention_pooler is not None and not skip_attention_pooler:
        # Packed keys: only the mixed visible set, at its own positions.
        location_tokens, location_query_positions, student = enc.attention_pooler(
            patch_tokens=tokens,
            patch_positions=pooler_positions,
            visible_mask=key_mask,
            spatial_grid=grid,
            patch_size=patch_size,
            gsd_ratio=CompositeEncodings.calculate_gsd_ratio(input_res, patch_size)
            * enc.rope_coordinate_scale,
            location_query_patch_size=location_query_patch_size,
        )
        location_token_output = {
            "location_tokens": location_tokens,
            "location_query_positions": location_query_positions,
        }
        if student is not None:
            location_token_output["student_location_tokens"] = student

    full = tokens.new_zeros(tokens.shape[0], mask.shape[1], tokens.shape[-1])
    full.scatter_(
        1,
        idx[..., None].expand(-1, -1, tokens.shape[-1]),
        tokens * new_mask[..., None].to(tokens.dtype),
    )
    out8 = enc.split_and_expand_per_modality(full[:, :n8], dims8)
    out4 = enc.split_and_expand_per_modality(full[:, n8:], dims4)
    for name in tok8:
        if not Modality.get(name).is_spatial:
            continue
        pooled = reduce(
            out4[name], "b (h i) (w j) ... d -> b h w ... d", "mean", i=2, j=2
        )
        out8[name] = torch.where(
            _expand_cells(split, out8[name]), pooled.to(out8[name].dtype), out8[name]
        )
    out8.update(masks8)
    enc._last_mixres_split = split
    return out8, token_norm_stats, location_token_output
