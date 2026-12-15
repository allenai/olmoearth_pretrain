"""Auxiliary pixel reconstruction: linear heads on the decoder's masked-token outputs.

Each predicted (DECODER) token of the listed modalities also regresses the raw
normalized pixels of the 10 m cell its latent target is the projection of: with pixel
targets (``olmoearth_pretrain.nn.pixel_targets``) that is the one drawn pixel of the
token cell (the decoder query already sits at its center); at patch size 1 the cell is
the pixel. Per (modality, band set) one ``nn.Linear`` maps the decoder output to
``num_bands * k * k`` values, where ``k`` is the number of the modality's own pixels
across that 10 m cell: 1 for a 10 m modality, ``image_tile_size_factor`` for a finer
one, and ``block_pixels`` for a fixed-input (``token_pixels``) modality such as
``highres`` (16 = its native 0.625 m pixels across 10 m). The loss is L1 over the
non-missing values, averaged within a token and then over all predicted tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch import Tensor

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.pixel_targets import gather_token_pixel_targets
from olmoearth_pretrain.nn.tokenization import TokenizationConfig


def cell_pixels(modality_name: str, block_pixels: int) -> int:
    """Pixels of ``modality_name`` across one 10 m cell, as the head predicts them."""
    spec = Modality.get(modality_name)
    if spec.token_pixels is not None:
        return block_pixels
    factor = spec.image_tile_size_factor
    if factor < 1:
        raise ValueError(
            f"pixel reconstruction needs image_tile_size_factor >= 1; "
            f"{modality_name} has {factor}"
        )
    return factor


@dataclass
class PixelReconstructionHeadConfig(Config):
    """Configuration of the auxiliary pixel reconstruction heads.

    Args:
        modalities: Spatial modalities whose predicted tokens are reconstructed
            (leave out the decode-only maps: they have their own supervision).
        weight: Weight of the L1 term in the total loss.
        block_pixels: Pixels per side predicted for a fixed-input (``token_pixels``)
            modality's 10 m cell.
    """

    modalities: list[str] = field(default_factory=list)
    weight: float = 1.0
    block_pixels: int = 16

    def __post_init__(self) -> None:
        """Validate."""
        if not self.modalities:
            raise ValueError("pixel reconstruction needs at least one modality")
        for name in self.modalities:
            if not Modality.get(name).is_spatial:
                raise ValueError(
                    f"pixel reconstruction needs spatial modalities: {name}"
                )
        if self.block_pixels < 1:
            raise ValueError(f"block_pixels must be >= 1, got {self.block_pixels}")

    def build(
        self, embedding_dim: int, tokenization_config: TokenizationConfig | None
    ) -> PixelReconstructionHead:
        """Build the heads on decoder outputs of width ``embedding_dim``."""
        return PixelReconstructionHead(
            modalities=self.modalities,
            embedding_dim=embedding_dim,
            weight=self.weight,
            block_pixels=self.block_pixels,
            tokenization_config=tokenization_config,
        )


class PixelReconstructionHead(nn.Module):
    """Per (modality, band set) linear pixel heads and their masked L1 loss."""

    def __init__(
        self,
        modalities: list[str],
        embedding_dim: int,
        weight: float = 1.0,
        block_pixels: int = 16,
        tokenization_config: TokenizationConfig | None = None,
    ) -> None:
        """Build one linear head per (modality, band set)."""
        super().__init__()
        self.modalities = list(modalities)
        self.weight = weight
        self.block_pixels = block_pixels
        tokenization = tokenization_config or TokenizationConfig()
        self.bandset_indices: dict[str, list[list[int]]] = {
            name: tokenization.get_bandset_indices(name) for name in self.modalities
        }
        self.heads = nn.ModuleDict()
        for name in self.modalities:
            k = cell_pixels(name, block_pixels)
            for idx, bands in enumerate(self.bandset_indices[name]):
                self.heads[self.head_name(name, idx)] = nn.Linear(
                    embedding_dim, len(bands) * k * k
                )

    @staticmethod
    def head_name(modality_name: str, bandset_idx: int) -> str:
        """Key of one (modality, band set) head."""
        return f"{modality_name}__{bandset_idx}"

    def forward(
        self,
        decoded: TokensAndMasks,
        target_sample: MaskedOlmoEarthSample,
        pixel_offsets: Tensor | None,
        patch_size: int,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Unweighted L1 over the predicted tokens, and its per-modality values.

        Args:
            decoded: The decoder output; its masks mark the predicted tokens (DECODER).
            target_sample: The batch (raw normalized pixels, at the batch's patch
                size; its masks are not used).
            pixel_offsets: ``[B, h_p, w_p, 2]`` drawn pixel of each token cell, or
                None when the token cell is the pixel (patch size 1).
            patch_size: Patch size of the batch.

        Returns:
            The mean over predicted tokens (all modalities pooled) of the per-token
            mean absolute error over non-missing values, and the same mean per
            modality (only for modalities with at least one predicted token).
        """
        total_sum: Tensor | None = None
        total_count: Tensor | None = None
        per_modality: dict[str, Tensor] = {}
        for name in self.modalities:
            tokens = getattr(decoded, name, None)
            pixels = getattr(target_sample, name, None)
            if tokens is None or pixels is None:
                continue
            mask = getattr(decoded, decoded.get_masked_modality_name(name))
            k = cell_pixels(name, self.block_pixels)
            mod_sum = tokens.new_zeros((), dtype=torch.float32)
            mod_count = tokens.new_zeros((), dtype=torch.float32)
            has_tokens = False
            for idx, bands in enumerate(self.bandset_indices[name]):
                # [N, 4]: (b, i, j, t) of this band set's predicted tokens
                index = (mask[..., idx] == MaskValue.DECODER.value).nonzero()
                if index.shape[0] == 0:
                    continue
                has_tokens = True
                b, i, j, t = index.unbind(dim=1)
                target = gather_token_pixel_targets(
                    pixels, name, index, pixel_offsets, patch_size, k
                )[:, bands]  # [N, C, k, k]
                valid = target != MISSING_VALUE
                pred = self.heads[self.head_name(name, idx)](
                    tokens[b, i, j, t, idx].float()
                ).reshape(target.shape)
                error = (pred - target.float()).abs() * valid
                num_valid = valid.sum(dim=(1, 2, 3))
                per_token = error.sum(dim=(1, 2, 3)) / num_valid.clamp(min=1)
                mod_sum = mod_sum + per_token.sum()
                mod_count = mod_count + (num_valid > 0).sum()
            total_sum = mod_sum if total_sum is None else total_sum + mod_sum
            total_count = mod_count if total_count is None else total_count + mod_count
            if has_tokens:
                per_modality[name] = (mod_sum / mod_count.clamp(min=1)).detach()
        # Every head is in the graph every step (zero gradient when its modality has no
        # scored token), so the set of parameters with a gradient does not vary.
        zero = sum(p.sum() for p in self.parameters()) * 0.0
        if total_sum is None or total_count is None:
            return zero, {}
        return total_sum / total_count.clamp(min=1) + zero, per_modality
