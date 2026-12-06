"""Pixel head and helpers for adversarial (GAN) masked pixel modeling.

The generator is the usual encoder -> Perceiver register grid -> decoder stack; its
decoded tokens go through :class:`PixelHead`, a per-modality, per-band-set
``FlexiPatchReconstruction`` (the same layer the MAE ``Reconstructor`` uses) that maps
each token back to its ``p x p`` pixels. The discriminator is a second
:class:`~olmoearth_pretrain.nn.flexi_vit.Predictor` built with ``keep_input_tokens``:
its queries are the masked tokens' pixels (real or generated), embedded by the main
encoder's patch embeddings, and it cross-attends the same register grid. See
``olmoearth_pretrain/train/train_module/gan_mim.py`` for the losses and the
gradient routing.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
from einops import repeat
from torch import Tensor

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_patch_embed import FlexiPatchReconstruction
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.tokenization import TokenizationConfig


class PixelHead(nn.Module):
    """Map decoded tokens back to pixel values, per modality and band set.

    Input: decoder output tokens ``[B, h, w, T, b_s, D]`` per modality. Output: a
    ``TokensAndMasks`` whose modality tensors are pixels ``[B, H, W, T, C]`` (bands in
    the modality's band order) and whose masks are the token masks repeated to pixel
    resolution, so it lines up with the input ``MaskedOlmoEarthSample``.
    """

    def __init__(
        self,
        embedding_size: int,
        modality_names: list[str],
        max_patch_size: int,
        tokenization_config: TokenizationConfig | None = None,
    ) -> None:
        """Initialize the pixel head.

        Args:
            embedding_size: Width of the decoder output tokens.
            modality_names: Spatial modalities to reconstruct.
            max_patch_size: Maximum patch size (the reconstruction kernel size).
            tokenization_config: Band groupings; must match the encoder's.
        """
        super().__init__()
        self.embedding_size = embedding_size
        self.modality_names = list(modality_names)
        self.max_patch_size = max_patch_size
        self.tokenization_config = tokenization_config or TokenizationConfig()
        self.per_modality = nn.ModuleDict()
        for name in self.modality_names:
            spec = Modality.get(name)
            if not spec.is_spatial:
                raise ValueError(f"PixelHead only supports spatial modalities: {name}")
            bandsets = self.tokenization_config.get_bandset_indices(name)
            self.per_modality[name] = nn.ModuleList(
                [
                    FlexiPatchReconstruction(
                        out_chans=len(idxs),
                        embedding_size=embedding_size,
                        max_patch_size=max_patch_size,
                    )
                    for idxs in bandsets
                ]
            )

    def band_indices(self, name: str) -> list[int]:
        """Data-channel index of each output channel (band sets concatenated)."""
        return [
            i
            for idxs in self.tokenization_config.get_bandset_indices(name)
            for i in idxs
        ]

    def forward(self, decoded: TokensAndMasks, patch_size: int) -> TokensAndMasks:
        """Reconstruct pixels for every supported modality present in ``decoded``.

        Output channels are the band sets concatenated (``band_indices`` maps them to
        the data's channel dim); the mask is the band-set mask at pixel resolution.
        """
        output: dict[str, Tensor] = {}
        for name in self.modality_names:
            tokens = getattr(decoded, name, None)
            if tokens is None:
                continue
            mask_name = MaskedOlmoEarthSample.get_masked_modality_name(name)
            token_mask = getattr(decoded, mask_name)
            output[name] = torch.cat(
                [
                    layer(tokens[..., idx, :], patch_size=patch_size)
                    for idx, layer in enumerate(self.per_modality[name])
                ],
                dim=-1,
            )
            output[mask_name] = repeat(
                token_mask,
                "b h w t s -> b (h ph) (w pw) t s",
                ph=patch_size,
                pw=patch_size,
            )
        return TokensAndMasks(**output)


@dataclass
class PixelHeadConfig(Config):
    """Configuration for :class:`PixelHead`."""

    modality_names: list[str]
    embedding_size: int = 768
    max_patch_size: int = 8
    tokenization_config: TokenizationConfig | None = None

    def __post_init__(self) -> None:
        """Coerce raw dicts to TokenizationConfig for checkpoint compatibility."""
        if isinstance(self.tokenization_config, dict):
            self.tokenization_config = TokenizationConfig(**self.tokenization_config)

    def build(self) -> PixelHead:
        """Build the pixel head."""
        return PixelHead(
            embedding_size=self.embedding_size,
            modality_names=self.modality_names,
            max_patch_size=self.max_patch_size,
            tokenization_config=self.tokenization_config,
        )


def band_indices(name: str, tokenization_config: TokenizationConfig) -> list[int]:
    """Data-channel index of each band, band sets concatenated (PixelHead order)."""
    return [i for idxs in tokenization_config.get_bandset_indices(name) for i in idxs]


def bandset_mask_to_bands(
    pixel_mask: Tensor, name: str, tokenization_config: TokenizationConfig
) -> Tensor:
    """Expand a band-set mask ``[..., b_s]`` to ``[..., K]`` in PixelHead channel order."""
    bandsets = tokenization_config.get_bandset_indices(name)
    set_of_channel = torch.tensor(
        [set_idx for set_idx, idxs in enumerate(bandsets) for _ in idxs],
        dtype=torch.long,
        device=pixel_mask.device,
    )
    return pixel_mask[..., set_of_channel]


def composite_sample(
    batch: MaskedOlmoEarthSample,
    pixels: TokensAndMasks,
    modality_names: list[str],
    tokenization_config: TokenizationConfig,
) -> MaskedOlmoEarthSample:
    """``batch`` with its DECODER pixels replaced by ``pixels`` (the generated ones).

    Every other pixel (encoded, target-only, missing) and every channel outside the
    band sets keeps its real value, and the masks are unchanged, so the
    discriminator decoder's queries (the DECODER tokens) are exactly the generated
    tokens.
    """
    updates: dict[str, Tensor] = {}
    for name in modality_names:
        generated = getattr(pixels, name, None)
        real = getattr(batch, name, None)
        if generated is None or real is None:
            continue
        mask = getattr(batch, MaskedOlmoEarthSample.get_masked_modality_name(name))
        decode = bandset_mask_to_bands(
            mask == MaskValue.DECODER.value, name, tokenization_config
        )
        idx = torch.tensor(
            band_indices(name, tokenization_config),
            dtype=torch.long,
            device=real.device,
        )
        mixed = torch.where(
            decode, generated.to(real.dtype), real.index_select(-1, idx)
        )
        updates[name] = real.index_copy(-1, idx, mixed)
    return batch._replace(**updates)
