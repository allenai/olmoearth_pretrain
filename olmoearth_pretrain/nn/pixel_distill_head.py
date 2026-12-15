"""Training-only per-pixel distillation heads on the per-cell location tokens (arms HC-D2 / HC-D2T).

The HC encoders end in one token per spatial patch cell (stage B + the mean pooler's
norm), so they have no per-pixel location queries for the fine-patch distillation of
``olmoearth_pretrain/train/fine_patch_distill.py``. These heads stand in for them during
pretraining only: for a pixel at offset ``(dy, dx)`` inside a cell of patch size ``p``,

    pred = MLP(Linear(cell token) + Linear(fourier(dy, dx, p)))

with a 2-layer MLP. One head per teacher (e.g. ``location``: the frozen OlmoEarth
teacher's 768-d per-pixel location tokens; ``tessera``: TESSERA v2's 128-d per-pixel
embeddings). A head reads nothing but the cell token and the pixel's position in its
cell, so the only way to fit a teacher is to put sub-patch detail into the cell token.

The heads live on ``LatentMIM`` (``pixel_distill_heads``), outside the encoder: FT and
inference use the encoder alone, whose keys and cost are unchanged.
"""

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from olmoearth_pretrain.config import Config

NUM_OFFSET_HARMONICS = 4
MAX_PATCH_SIZE = 8


def offset_features(
    rows: Tensor,
    cols: Tensor,
    patch_size: int,
    num_harmonics: int = NUM_OFFSET_HARMONICS,
) -> Tensor:
    """Fourier features of pixel positions inside their patch cell, and of the patch size.

    Args:
        rows: ``[n, W]`` absolute pixel rows.
        cols: ``[n, W]`` absolute pixel columns.
        patch_size: the batch's patch size.
        num_harmonics: harmonics per coordinate.

    Returns:
        ``[n, W, W, 4 * num_harmonics + 2 * num_harmonics]`` float32: sin / cos of the
        pixel-centre offset in the cell (``(r % p + 0.5) / p`` in ``(0, 1)``) for rows
        and columns, then sin / cos of ``log2(p) / log2(MAX_PATCH_SIZE)``.
    """
    n, window = rows.shape
    freqs = (2.0 ** torch.arange(num_harmonics, device=rows.device)) * math.pi

    def enc(value: Tensor) -> Tensor:
        angles = value[..., None] * freqs
        return torch.cat([angles.sin(), angles.cos()], dim=-1)

    y = enc(((rows % patch_size).float() + 0.5) / patch_size)  # [n, W, 2K]
    x = enc(((cols % patch_size).float() + 0.5) / patch_size)
    scale = enc(
        torch.full(
            (1,), math.log2(patch_size) / math.log2(MAX_PATCH_SIZE), device=rows.device
        )
    )  # [1, 2K]
    return torch.cat(
        [
            y[:, :, None, :].expand(n, window, window, -1),
            x[:, None, :, :].expand(n, window, window, -1),
            scale.view(1, 1, 1, -1).expand(n, window, window, -1),
        ],
        dim=-1,
    )


class PixelDistillHead(nn.Module):
    """``MLP(Linear(cell token) + Linear(fourier(offset in cell, patch size)))`` per pixel."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_harmonics: int = NUM_OFFSET_HARMONICS,
    ) -> None:
        """Initialize the head."""
        super().__init__()
        self.num_harmonics = num_harmonics
        self.token_proj = nn.Linear(in_dim, hidden_dim)
        self.offset_proj = nn.Linear(6 * num_harmonics, hidden_dim)
        self.mlp = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(
        self,
        cell_tokens: Tensor,
        rows0: Tensor,
        cols0: Tensor,
        window: int,
        patch_size: int,
    ) -> Tensor:
        """Predictions on a ``W x W`` pixel window of each of the first ``n`` samples.

        Args:
            cell_tokens: ``[B, n_h, n_w, in_dim]`` per-cell tokens (``B >= n``).
            rows0: ``[n]`` first pixel row of each sample's window.
            cols0: ``[n]`` first pixel column.
            window: window side in pixels.
            patch_size: the batch's patch size.

        Returns:
            ``[n, W, W, out_dim]``.
        """
        n = rows0.shape[0]
        k = torch.arange(window, device=rows0.device)
        rows = rows0[:, None] + k[None, :]  # [n, W]
        cols = cols0[:, None] + k[None, :]
        batch_index = torch.arange(n, device=rows0.device).view(n, 1, 1)
        tokens = cell_tokens[
            batch_index,
            (rows // patch_size)[:, :, None],
            (cols // patch_size)[:, None, :],
        ]  # [n, W, W, in_dim]
        feats = offset_features(rows, cols, patch_size, self.num_harmonics)
        hidden = self.token_proj(tokens) + self.offset_proj(feats.to(tokens.dtype))
        return self.mlp(hidden)


class PixelDistillHeads(nn.ModuleDict):
    """Named :class:`PixelDistillHead` modules sharing the cell tokens."""


@dataclass
class PixelDistillHeadConfig(Config):
    """Config for :class:`PixelDistillHeads`.

    ``out_dims`` maps a head name to its target width, e.g.
    ``{"location": 768, "tessera": 128}``.
    """

    in_dim: int = 768
    hidden_dim: int = 768
    out_dims: dict[str, int] = field(default_factory=lambda: {"location": 768})
    num_harmonics: int = NUM_OFFSET_HARMONICS

    def build(self) -> PixelDistillHeads:
        """Build the heads."""
        if not self.out_dims:
            raise ValueError("out_dims must name at least one head")
        return PixelDistillHeads(
            {
                name: PixelDistillHead(
                    self.in_dim, self.hidden_dim, out_dim, self.num_harmonics
                )
                for name, out_dim in self.out_dims.items()
            }
        )
