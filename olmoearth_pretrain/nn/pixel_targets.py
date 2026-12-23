"""Pixel-resolution MIM targets, subsampled to one pixel per token cell.

With per-pixel location queries (``Encoder.forward(location_query_patch_size=...)``) the
location queries can sit at pixel resolution while the MIM decode queries and targets sit at the sampled
patch size. These helpers move the queries and targets to pixel resolution WITHOUT
changing the number of decode queries: every token cell draws one pixel uniformly at
random, the decoder query of each masked token in that cell is placed at that pixel's
center (the decoder's only spatial signal is RoPE), and the target is the frozen
projection of that single pixel (the projection-only target applied at
``patch_size=1``).

The draw is per (sample, token cell) and shared across modalities, timesteps and
band sets, so all queries of a cell predict the same pixel. The decoder has no
self-attention between queries, so decoding this subset is exact for the drawn
pixels: only which pixel each masked token is scored on changes.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample


def spatial_token_grid(
    sample: MaskedOlmoEarthSample, patch_size: int
) -> tuple[int, int]:
    """``(h_p, w_p)`` token grid shared by every spatial modality of ``sample``.

    A modality stored on a finer pixel grid (``image_tile_size_factor = f > 1``, e.g.
    ``naip_10``) tokenizes ``p * f`` of its own pixels per token, so it shares the base
    grid. A fixed-input modality (``token_pixels`` set, e.g. ``highres``) holds
    ``token_pixels`` pixels per token at every patch size; its grid may be an integer
    multiple of the shared (base) grid, so it only defines the grid when it is the
    only kind of spatial modality. Raises if a spatial modality is on a coarser grid
    (``f < 1``) or if the spatial modalities disagree.
    """
    grid: tuple[int, int] | None = None
    spatial = [n for n in sample.modalities if Modality.get(n).is_spatial]
    has_base = any(Modality.get(n).token_pixels is None for n in spatial)
    for name in spatial:
        spec = Modality.get(name)
        if has_base and spec.token_pixels is not None:
            # May sit on a finer grid nested in the base grid; see gather_pixels.
            continue
        factor = spec.image_tile_size_factor
        if factor < 1:
            raise ValueError(
                f"pixel targets need image_tile_size_factor >= 1; {name} has {factor}"
            )
        token_px = spec.patch_pixels(patch_size)
        height, width = getattr(sample, name).shape[1:3]
        if height % token_px or width % token_px:
            raise ValueError(
                f"{name} is {height}x{width}, not a multiple of patch_size * "
                f"image_tile_size_factor = {token_px}"
            )
        modality_grid = (height // token_px, width // token_px)
        if grid is not None and modality_grid != grid:
            raise ValueError(
                f"spatial modalities disagree on the token grid: {grid} vs "
                f"{modality_grid} ({name})"
            )
        grid = modality_grid
    if grid is None:
        raise ValueError("pixel targets need at least one spatial modality")
    return grid


def sample_pixel_offsets(
    batch_size: int,
    grid: tuple[int, int],
    patch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Draw one pixel per token cell, uniformly: ``[B, h_p, w_p, 2]`` int64 (row, col)."""
    return torch.randint(
        0,
        patch_size,
        (batch_size, grid[0], grid[1], 2),
        device=device,
        generator=generator,
    )


def offsets_to_query_shift(offsets: Tensor, patch_size: int) -> Tensor:
    """Pixel offsets -> the query shift in patch units: ``(o + 0.5) / p - 0.5``.

    Matches ``AttentionPooler.build_location_query_positions`` at location-query patch size 1: pixel
    ``o`` of patch ``i`` has its center at ``i + (o + 0.5) / p - 0.5`` patch units, so a
    shifted query lands exactly on its per-pixel location query's coordinate (at a coarser
    location-query patch size it lands inside that query's footprint).
    """
    return (offsets.to(torch.float32) + 0.5) / patch_size - 0.5


def _gather_block(
    field: Tensor, offsets: Tensor, patch_size: int, factor: int
) -> Tensor:
    """Keep the ``factor x factor`` fine-pixel block under each cell's drawn base pixel.

    For a modality on a ``factor``-times finer pixel grid: the drawn base pixel
    ``(i * p + r, j * p + c)`` covers the fine pixels starting at
    ``((i * p + r) * f, (j * p + c) * f)``; that block is kept, so
    ``[B, H * f, W * f, ...]`` -> ``[B, h_p * f, w_p * f, ...]`` (one ``f x f`` block
    per cell, i.e. one token per cell when tokenized at ``patch_size=1``).
    """
    batch_size, h_p, w_p, _ = offsets.shape
    device = offsets.device
    f = factor
    within = torch.arange(f, device=device)
    rows = (
        (torch.arange(h_p, device=device) * patch_size).view(1, h_p, 1, 1, 1)
        + offsets[..., 0].view(batch_size, h_p, 1, w_p, 1)
    ) * f + within.view(1, 1, f, 1, 1)
    cols = (
        (torch.arange(w_p, device=device) * patch_size).view(1, 1, 1, w_p, 1)
        + offsets[..., 1].view(batch_size, h_p, 1, w_p, 1)
    ) * f + within.view(1, 1, 1, 1, f)
    batch_index = torch.arange(batch_size, device=device).view(batch_size, 1, 1, 1, 1)
    out = field[batch_index, rows, cols]  # [B, h_p, f, w_p, f, ...]
    return out.reshape(batch_size, h_p * f, w_p * f, *out.shape[5:])


def _gather_token_pixels(
    field: Tensor, offsets: Tensor, patch_size: int, token_pixels: int, is_mask: bool
) -> Tensor:
    """The drawn base pixel of each cell of a fixed-input modality, resampled to a token.

    A cell holds ``token_pixels`` pixels per side whatever the patch size, so the drawn
    base pixel ``(r, c)`` covers the sub-square ``[r / p, (r + 1) / p)`` of the token
    (in token-width units; not pixel-aligned when ``p`` does not divide
    ``token_pixels``). It is resampled (bilinear, ``grid_sample`` at ``token_pixels``
    evenly spaced points across that sub-square), which is how the dataset builds a
    patch-size-1 token (one base pixel per token), so the result is one token per cell
    at ``patch_size=1``. Masks are constant within a token and are repeated instead.
    """
    batch_size, h_p, w_p, _ = offsets.shape
    tp = token_pixels
    if is_mask:
        token_level = field[:, ::tp, ::tp]
        return token_level.repeat_interleave(tp, dim=1).repeat_interleave(tp, dim=2)
    if patch_size == 1:
        return field
    rest = field.shape[3:]
    num_rest = len(rest)
    # [B, h_p*tp, w_p*tp, *rest] -> [B*h_p*w_p, C, tp, tp]
    tokens = field.reshape(batch_size, h_p, tp, w_p, tp, *rest)
    perm = (0, 1, 3, *range(5, 5 + num_rest), 2, 4)
    tokens = tokens.permute(perm).reshape(batch_size * h_p * w_p, -1, tp, tp)
    device = offsets.device
    k = (torch.arange(tp, device=device, dtype=torch.float32) + 0.5) / tp  # [tp]
    off = offsets.reshape(-1, 2).to(torch.float32)  # [N, 2] (row, col)
    # Normalized coords in [-1, 1] (align_corners=False): 2 * u - 1, u = (r + k) / p.
    ys = 2 * (off[:, 0:1] + k.view(1, tp)) / patch_size - 1  # [N, tp]
    xs = 2 * (off[:, 1:2] + k.view(1, tp)) / patch_size - 1
    grid = torch.stack(
        [xs.view(-1, 1, tp).expand(-1, tp, tp), ys.view(-1, tp, 1).expand(-1, tp, tp)],
        dim=-1,
    )  # [N, tp, tp, 2] as (x, y)
    up = F.grid_sample(
        tokens.float(),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    # A constant token (e.g. all MISSING) stays bit-exact.
    lo, hi = tokens.amin(dim=(2, 3)), tokens.amax(dim=(2, 3))
    up = torch.where((lo == hi)[..., None, None], tokens.float(), up).to(field.dtype)
    up = up.reshape(batch_size, h_p, w_p, *rest, tp, tp)
    # -> [B, h_p, tp, w_p, tp, *rest]
    inv = (0, 1, 3 + num_rest, 2, 4 + num_rest, *range(3, 3 + num_rest))
    up = up.permute(inv)
    return up.reshape(batch_size, h_p * tp, w_p * tp, *rest)


def gather_pixels(
    sample: MaskedOlmoEarthSample, offsets: Tensor, patch_size: int
) -> MaskedOlmoEarthSample:
    """Keep only the drawn pixel of each token cell, for every spatial modality.

    Each spatial field (and its mask) goes from ``[B, H, W, ...]`` to
    ``[B, h_p, w_p, ...]``, cell ``(i, j)`` holding pixel
    ``(i * p + offsets[..., 0], j * p + offsets[..., 1])``. Projected at
    ``patch_size=1`` this gives one target per token cell, on the same grid (and
    with the same token layout) as the patch-size targets it replaces. A modality on
    a finer pixel grid (``image_tile_size_factor = f > 1``, e.g. ``naip_10``) keeps
    the ``f x f`` block under the drawn base pixel instead (see
    :func:`_gather_block`), which is again one token per cell at ``patch_size=1``.
    A fixed-input modality (``token_pixels``) gets the drawn base pixel's block
    resampled to a full token (see :func:`_gather_token_pixels`); on a fine grid
    (``m x m`` tokens per cell) each fine token keeps the same relative sub-square
    of its own footprint. Non-spatial modalities and the timestamps are passed through unchanged.
    """
    batch_size, h_p, w_p, _ = offsets.shape
    device = offsets.device
    rows = (
        torch.arange(h_p, device=device).view(1, h_p, 1) * patch_size + offsets[..., 0]
    )
    cols = (
        torch.arange(w_p, device=device).view(1, 1, w_p) * patch_size + offsets[..., 1]
    )
    batch_index = torch.arange(batch_size, device=device).view(batch_size, 1, 1)
    updates = {}
    for name in sample.modalities:
        if not Modality.get(name).is_spatial:
            continue
        mask_name = sample.get_masked_modality_name(name)
        spec = Modality.get(name)
        factor = spec.image_tile_size_factor
        for field_name in (name, mask_name):
            value = getattr(sample, field_name)
            if value is None:
                continue
            if spec.token_pixels is not None:
                # Fine grid: every fine token of a cell takes the cell's draw,
                # relative to its own footprint.
                fine = value.shape[1] // spec.token_pixels // h_p
                if fine < 1 or value.shape[1] != fine * spec.token_pixels * h_p:
                    raise ValueError(
                        f"{name} height {value.shape[1]} is not nested in the "
                        f"{h_p}-token base grid"
                    )
                fine_offsets = offsets
                if fine > 1:
                    fine_offsets = offsets.repeat_interleave(
                        fine, dim=1
                    ).repeat_interleave(fine, dim=2)
                updates[field_name] = _gather_token_pixels(
                    value,
                    fine_offsets,
                    patch_size,
                    spec.token_pixels,
                    is_mask=field_name == mask_name,
                )
            elif factor > 1:
                updates[field_name] = _gather_block(value, offsets, patch_size, factor)
            else:
                updates[field_name] = value[batch_index, rows, cols]
    return sample._replace(**updates)


def gather_token_pixel_targets(
    field: Tensor,
    modality_name: str,
    index: Tensor,
    offsets: Tensor | None,
    patch_size: int,
    cell_pixels: int,
) -> Tensor:
    """Raw pixels of the drawn 10 m cell of selected tokens: ``[N, C, k, k]``.

    For pixel reconstruction (``olmoearth_pretrain.nn.pixel_reconstruction_head``): the
    same cell :func:`gather_pixels` hands to the frozen target projection, but as raw
    values and only for the ``N`` tokens of ``index`` (``[N, 4]`` rows ``(b, i, j, t)``:
    sample, token row, token column, timestep).

    * an ordinary modality: the drawn pixel ``(i * p + r, j * p + c)``, ``k = 1``;
    * a finer-grid modality (``image_tile_size_factor = f``): the ``f x f`` block under
      that pixel, ``k = f``;
    * a fixed-input modality (``token_pixels``): the drawn pixel's sub-square
      ``[r / p, (r + 1) / p)`` of the token, bilinearly sampled at ``k x k`` evenly
      spaced points (``k = cell_pixels``). For ``highres`` at ``k = 16`` that is the
      stored pixels themselves at patch size 2 (native 0.625 m), the 2 x 2 mean of the
      stored (bilinear-up) pixels at patch size 1, and an upsampling of the stored
      area-averaged pixels at larger patch sizes. A band with a missing value anywhere
      in the token is returned as all ``MISSING_VALUE``.

    ``offsets`` is the ``[B, h_p, w_p, 2]`` draw, or None for offset 0 (patch size 1).
    Missing values are kept as ``MISSING_VALUE``.
    """
    spec = Modality.get(modality_name)
    b, i, j, t = index.unbind(dim=1)
    if offsets is None:
        off = torch.zeros((index.shape[0], 2), dtype=torch.long, device=index.device)
    else:
        off = offsets[b, i, j]  # [N, 2] (row, col)
    if spec.token_pixels is not None:
        tp, k = spec.token_pixels, cell_pixels
        batch_size, height, width = field.shape[:3]
        h_p, w_p = height // tp, width // tp
        # [B, h_p, tp, w_p, tp, T, C] -> [B, h_p, w_p, T, C, tp, tp] (a view)
        tokens = field.reshape(batch_size, h_p, tp, w_p, tp, *field.shape[3:])
        tokens = tokens.permute(0, 1, 3, 5, 6, 2, 4)[b, i, j, t].float()  # [N,C,tp,tp]
        steps = (torch.arange(k, device=field.device, dtype=torch.float32) + 0.5) / k
        off_f = off.to(torch.float32)
        # Normalized coords in [-1, 1] (align_corners=False): 2 * u - 1, u = (r + s) / p.
        ys = 2 * (off_f[:, 0:1] + steps.view(1, k)) / patch_size - 1  # [N, k]
        xs = 2 * (off_f[:, 1:2] + steps.view(1, k)) / patch_size - 1
        grid = torch.stack(
            [xs.view(-1, 1, k).expand(-1, k, k), ys.view(-1, k, 1).expand(-1, k, k)],
            dim=-1,
        )  # [N, k, k, 2] as (x, y)
        out = F.grid_sample(
            tokens, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        missing = (tokens == MISSING_VALUE).any(dim=(2, 3))  # [N, C]
        return out.masked_fill(missing[..., None, None], float(MISSING_VALUE))
    factor = spec.image_tile_size_factor
    if factor != cell_pixels:
        raise ValueError(
            f"{modality_name} has {factor} pixels per 10 m cell, not {cell_pixels}"
        )
    rows = (i * patch_size + off[:, 0]) * factor  # [N]
    cols = (j * patch_size + off[:, 1]) * factor
    within = torch.arange(factor, device=field.device)
    out = field[
        b.view(-1, 1, 1),
        rows.view(-1, 1, 1) + within.view(1, -1, 1),
        cols.view(-1, 1, 1) + within.view(1, 1, -1),
        t.view(-1, 1, 1),
    ]  # [N, f, f, C]
    return out.permute(0, 3, 1, 2)
