"""Distillation of a frozen image teacher into the highres tokens.

A frozen ViT teacher (DINOv3; patch 16) reads the same RGB pixels the student's
``highres`` tokens are embedded from: per sample one present highres timestep, cropped
to a window of at most ``max_window_tokens`` student tokens per side (the same window
for the whole batch), which bounds the teacher's sequence length. A student token holds
``token_pixels`` pixels per side, i.e. ``k x k`` teacher patches with
``k = token_pixels / teacher_patch_size``. When the token is smaller than a teacher
patch (8 vs 16) the teacher reads the window upsampled (bilinear) by
``teacher_patch_size / token_pixels``, so one teacher patch covers one token (``k = 1``).
``teacher_upsample`` overrides that factor: with 16 px tokens and ``teacher_upsample = 2``
a token covers ``2 x 2`` teacher patches of 8 px each, and the encoder head is a
pixel-shuffle head whose output (:meth:`HighresDistillationHead.feature_map`) is a
feature map at twice the token resolution.
The highres tokens may sit on a fine grid (``m x m`` per base token): the window and
both terms are in highres tokens.

Two cosine terms, both only on ``highres`` tokens of that timestep and window:

* encoder: every visible (ONLINE_ENCODER) token's encoder output is mapped by one
  ``nn.Linear`` to its ``k x k`` teacher patch features;
* decoder: every predicted (DECODER) token's decoder output is mapped by one
  ``nn.Linear`` to the teacher feature map bilinearly sampled at the token's query
  position (the token center, or with pixel targets the center of the drawn pixel).

The teacher is not a submodule: the train module builds it (``build_teacher``) and
keeps it out of the model's state dict. Only the two linear heads live here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.data.normalize import Normalizer, Strategy
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks


class TeacherTargets(NamedTuple):
    """Teacher features of one batch.

    features: ``[n, wh * k, ww * k, C]`` float32 patch features of the ``n`` samples
        with a usable highres timestep.
    samples: ``[n]`` their batch indices.
    timesteps: ``[n]`` the chosen timestep of each.
    window: ``(i0, j0, wh, ww)`` the token window the teacher saw.
    """

    features: Tensor
    samples: Tensor
    timesteps: Tensor
    window: tuple[int, int, int, int]


@dataclass
class HighresDistillationHeadConfig(Config):
    """Configuration of the highres teacher distillation.

    Args:
        modality: The RGB modality whose tokens are distilled.
        teacher_model_name: timm model name of the teacher.
        teacher_checkpoint_path: State dict of the teacher (None = random init, tests).
        teacher_dim: Width of the teacher's patch features.
        teacher_patch_size: Patch size of the teacher.
        teacher_mean, teacher_std: The teacher's input normalization (of RGB in [0, 1]).
        encoder_weight, decoder_weight: Weights of the two cosine terms in the total.
        max_window_tokens: Side (in student tokens) of the largest window the teacher
            sees; larger grids are randomly cropped to it.
        teacher_upsample: Factor the teacher's input is upsampled by (bilinear). None =
            ``teacher_patch_size / token_pixels`` when the token is smaller than a
            teacher patch, else 1. ``token_pixels * teacher_upsample`` must be a multiple
            of ``teacher_patch_size``.
    """

    modality: str = Modality.HIGHRES.name
    teacher_model_name: str = "vit_large_patch16_dinov3"
    teacher_checkpoint_path: str | None = None
    teacher_dim: int = 1024
    teacher_patch_size: int = 16
    # DINOv3 SAT-493M statistics.
    teacher_mean: list[float] = field(default_factory=lambda: [0.430, 0.411, 0.296])
    teacher_std: list[float] = field(default_factory=lambda: [0.213, 0.156, 0.143])
    encoder_weight: float = 1.0
    decoder_weight: float = 1.0
    max_window_tokens: int = 10
    teacher_upsample: int | None = None

    def __post_init__(self) -> None:
        """Validate."""
        spec = Modality.get(self.modality)
        if spec.token_pixels is None or spec.band_order != ["R", "G", "B"]:
            raise ValueError(
                f"highres distillation needs a fixed-input RGB modality: {self.modality}"
            )
        if (
            spec.token_pixels % self.teacher_patch_size
            and self.teacher_patch_size % spec.token_pixels
        ):
            raise ValueError(
                f"token_pixels {spec.token_pixels} and the teacher patch size "
                f"{self.teacher_patch_size} must divide one another"
            )
        if self.max_window_tokens < 1:
            raise ValueError("max_window_tokens must be >= 1")
        if self.teacher_upsample is not None and (
            self.teacher_upsample < 1
            or (spec.token_pixels * self.teacher_upsample) % self.teacher_patch_size
        ):
            raise ValueError(
                f"teacher_upsample {self.teacher_upsample}: token_pixels "
                f"{spec.token_pixels} x teacher_upsample must be a multiple of the "
                f"teacher patch size {self.teacher_patch_size}"
            )

    def build(self, encoder_dim: int, decoder_dim: int) -> HighresDistillationHead:
        """Build the heads on encoder / decoder outputs of the given widths."""
        return HighresDistillationHead(
            config=self, encoder_dim=encoder_dim, decoder_dim=decoder_dim
        )


class HighresDistillationHead(nn.Module):
    """Linear heads to the teacher's feature space and their cosine losses."""

    def __init__(
        self, config: HighresDistillationHeadConfig, encoder_dim: int, decoder_dim: int
    ) -> None:
        """Build the two heads and the pixel -> teacher-input affine map."""
        super().__init__()
        self.config = config
        self.modality = config.modality
        self.encoder_weight = config.encoder_weight
        self.decoder_weight = config.decoder_weight
        spec = Modality.get(config.modality)
        assert spec.token_pixels is not None
        self.token_pixels: int = spec.token_pixels
        # Tokens smaller than a teacher patch: the teacher sees the pixels upsampled.
        if config.teacher_upsample is not None:
            self.teacher_upsample = config.teacher_upsample
        else:
            self.teacher_upsample = max(
                1, config.teacher_patch_size // self.token_pixels
            )
        self.patches_per_token = (
            self.token_pixels * self.teacher_upsample // config.teacher_patch_size
        )
        k = self.patches_per_token
        self.encoder_head = nn.Linear(encoder_dim, k * k * config.teacher_dim)
        self.decoder_head = nn.Linear(decoder_dim, config.teacher_dim)
        # The batch holds (x - lo) / (hi - lo) of 8-bit values; the teacher wants
        # (x / 255 - mean) / std.
        lo, hi = Normalizer(Strategy.COMPUTED).min_max(spec)
        lo_t = torch.tensor(lo, dtype=torch.float32)
        hi_t = torch.tensor(hi, dtype=torch.float32)
        mean = torch.tensor(config.teacher_mean, dtype=torch.float32)
        std = torch.tensor(config.teacher_std, dtype=torch.float32)
        self.register_buffer("pixel_scale", (hi_t - lo_t) / 255 / std, persistent=False)
        self.register_buffer("pixel_shift", (lo_t / 255 - mean) / std, persistent=False)

    def feature_map(self, tokens: Tensor) -> Tensor:
        """Encoder-head features at ``k x`` the token resolution.

        ``tokens``: ``[..., h, w, D]`` encoder outputs of the distilled modality. Returns
        ``[..., h * k, w * k, teacher_dim]``: each token's ``k x k`` predicted teacher patch
        features in place (the same layout the encoder term is trained on).
        """
        k = self.patches_per_token
        *lead, h, w, _ = tokens.shape
        out = self.encoder_head(tokens).reshape(*lead, h, w, k, k, -1)
        n = len(lead)
        out = out.permute(*range(n), n, n + 2, n + 1, n + 3, n + 4)
        return out.reshape(*lead, h * k, w * k, out.shape[-1])

    def build_teacher(self) -> nn.Module:
        """The frozen teacher (eval mode, no gradients). Not registered on the head."""
        import timm

        teacher = timm.create_model(
            self.config.teacher_model_name,
            pretrained=False,
            num_classes=0,
            dynamic_img_size=True,
        )
        if self.config.teacher_checkpoint_path is not None:
            state = torch.load(self.config.teacher_checkpoint_path, map_location="cpu")
            teacher.load_state_dict(state, strict=True)
        if teacher.embed_dim != self.config.teacher_dim:
            raise ValueError(
                f"teacher width {teacher.embed_dim} != teacher_dim "
                f"{self.config.teacher_dim}"
            )
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        return teacher

    @staticmethod
    def _at_timestep(value: Tensor, samples: Tensor, timesteps: Tensor) -> Tensor:
        """``value[samples][:, :, :, t]``: ``[B, h, w, T, ...]`` -> ``[n, h, w, ...]``."""
        return value.movedim(3, 1)[samples, timesteps]

    @torch.no_grad()
    def teacher_targets(
        self,
        batch: MaskedOlmoEarthSample,
        latent: TokensAndMasks,
        decoded: TokensAndMasks,
        teacher: nn.Module,
    ) -> TeacherTargets | None:
        """Run the teacher on one highres timestep per sample (None if there is none)."""
        pixels = getattr(batch, self.modality, None)
        tokens = getattr(latent, self.modality, None)
        if pixels is None or tokens is None:
            return None
        mask_name = latent.get_masked_modality_name(self.modality)
        enc_mask = getattr(latent, mask_name)[..., 0]  # [B, h, w, T]
        dec_mask = getattr(decoded, mask_name)[..., 0]
        scored = (enc_mask == MaskValue.ONLINE_ENCODER.value) | (
            dec_mask == MaskValue.DECODER.value
        )
        present = scored.any(dim=(1, 2))  # [B, T]
        samples = present.any(dim=1).nonzero().squeeze(1)
        if samples.numel() == 0:
            return None
        # A uniformly random present timestep per sample.
        draw = torch.rand(present.shape, device=present.device) + present.float()
        timesteps = draw.argmax(dim=1)[samples]
        h, w = enc_mask.shape[1:3]
        wh = min(h, self.config.max_window_tokens)
        ww = min(w, self.config.max_window_tokens)
        i0 = int(torch.randint(0, h - wh + 1, (1,)))
        j0 = int(torch.randint(0, w - ww + 1, (1,)))
        tp = self.token_pixels
        crop = pixels[:, i0 * tp : (i0 + wh) * tp, j0 * tp : (j0 + ww) * tp]
        image = self._at_timestep(crop, samples, timesteps)  # [n, H, W, 3]
        missing = image == MISSING_VALUE
        image = image.float() * self.pixel_scale + self.pixel_shift
        # The teacher's mean color where there is no data; those tokens are not scored.
        image = image.masked_fill(missing, 0.0).permute(0, 3, 1, 2)
        if self.teacher_upsample > 1:
            image = F.interpolate(
                image,
                scale_factor=self.teacher_upsample,
                mode="bilinear",
                align_corners=False,
            )
        features = teacher.forward_features(image)[:, teacher.num_prefix_tokens :]
        k = self.patches_per_token
        features = features.float().reshape(len(samples), wh * k, ww * k, -1)
        return TeacherTargets(features, samples, timesteps, (i0, j0, wh, ww))

    def forward(
        self,
        latent: TokensAndMasks,
        decoded: TokensAndMasks,
        targets: TeacherTargets | None,
        pixel_offsets: Tensor | None,
        patch_size: int,
    ) -> tuple[Tensor, Tensor]:
        """The unweighted (encoder, decoder) cosine distances, each a token mean.

        Args:
            latent: The encoder output (its masks mark the visible tokens).
            decoded: The decoder output (its masks mark the predicted tokens).
            targets: ``teacher_targets`` of this batch, or None (both terms are 0).
            pixel_offsets: ``[B, h_p, w_p, 2]`` drawn pixel of each base-grid cell, or
                None when the decoder queries sit at the token centers. On a fine grid
                every highres token of a cell is queried at the same relative position
                of its own footprint.
            patch_size: Patch size of the batch.
        """
        # Both heads are in the graph every step (zero gradient without highres), so
        # the set of parameters with a gradient does not vary.
        zero = sum(p.sum() for p in self.parameters()) * 0.0
        if targets is None:
            return zero, zero
        features, samples, timesteps, (i0, j0, wh, ww) = targets
        n, k = len(samples), self.patches_per_token
        mask_name = latent.get_masked_modality_name(self.modality)

        def window(value: Tensor) -> Tensor:
            """``[B, h, w, T, 1, ...]`` -> ``[n, wh, ww, ...]`` at the chosen timestep."""
            value = value[:, i0 : i0 + wh, j0 : j0 + ww]
            return self._at_timestep(value, samples, timesteps)[:, :, :, 0]

        # Encoder: each visible token -> its k x k teacher patches.
        visible = window(getattr(latent, mask_name)) == MaskValue.ONLINE_ENCODER.value
        encoder_loss = zero
        if visible.any():
            pred = self.encoder_head(
                window(getattr(latent, self.modality))[visible].float()
            ).reshape(-1, k * k, features.shape[-1])
            target = features.reshape(n, wh, k, ww, k, -1).permute(0, 1, 3, 2, 4, 5)
            target = target[visible].reshape(pred.shape)
            encoder_loss = (1 - F.cosine_similarity(pred, target, dim=-1)).mean() + zero

        # Decoder: each predicted token -> the teacher map at its query position.
        predicted = window(getattr(decoded, mask_name)) == MaskValue.DECODER.value
        decoder_loss = zero
        if predicted.any():
            device = features.device
            if pixel_offsets is None:
                frac = torch.full((n, wh, ww, 2), 0.5, device=device)
            else:
                fine = getattr(decoded, mask_name).shape[1] // pixel_offsets.shape[1]
                offsets = pixel_offsets.repeat_interleave(fine, 1).repeat_interleave(
                    fine, 2
                )[samples, i0 : i0 + wh, j0 : j0 + ww]
                frac = (offsets.float() + 0.5) / patch_size
            rows = torch.arange(wh, device=device).view(1, wh, 1) + frac[..., 0]
            cols = torch.arange(ww, device=device).view(1, 1, ww) + frac[..., 1]
            # (x, y) in [-1, 1] over the window (align_corners=False).
            grid = torch.stack([2 * cols / ww - 1, 2 * rows / wh - 1], dim=-1)
            target = F.grid_sample(
                features.permute(0, 3, 1, 2),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            ).permute(0, 2, 3, 1)[predicted]
            pred = self.decoder_head(
                window(getattr(decoded, self.modality))[predicted].float()
            )
            decoder_loss = (1 - F.cosine_similarity(pred, target, dim=-1)).mean() + zero
        return encoder_loss, decoder_loss
