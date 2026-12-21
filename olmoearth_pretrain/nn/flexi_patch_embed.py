"""Flexible patch embedding Module.

Extended from: https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/patch_embed.py#L24
by https://github.com/bwconrad/flexivit/
"""

import logging
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from olmoearth_pretrain.data.constants import ModalitySpec

logger = logging.getLogger(__name__)


def _to_2tuple(x: int | tuple[int, ...]) -> tuple[int, int]:
    """Convert a scalar or 2-element iterable to a (h, w) tuple."""
    if isinstance(x, int):
        return (x, x)
    if isinstance(x, Iterable) and not isinstance(x, str):
        values = tuple(x)
        assert len(values) == 2, "x must be a 2-tuple"
        return (int(values[0]), int(values[1]))
    raise TypeError(f"Expected int or tuple[int, int], got {type(x)}")


class StridedConvStem(nn.Module):
    """Overlapping strided conv stem on channels-last pixels, as im2col + ``nn.Linear``.

    Each layer is a 3x3, stride-2, padding-1 convolution followed by ReLU, then a final
    1x1 convolution to ``out_dim`` that is initialized to zero (so the stem starts as a
    no-op). The convolutions are computed as im2col (nine strided slices of the padded
    input, concatenated over channels) and an ``nn.Linear`` (cuBLAS GEMM): cuDNN builds
    a new execution plan for every new input shape, and pretraining draws a new
    (timesteps, crop size) shape nearly every step, which made cuDNN convolutions
    ~0.35 s/step slower. Layer ``i``'s Linear weight, viewed as ``[out, 3, 3, in]``, is
    the conv kernel ``[out, in, 3, 3]`` permuted.
    """

    def __init__(
        self, in_chans: int, channels: list[int], out_dim: int, bias: bool = True
    ) -> None:
        """Build the stem: ``len(channels)`` stride-2 layers, then a zero 1x1 layer."""
        super().__init__()
        self.layers = nn.ModuleList()
        prev = in_chans
        for ch in channels:
            # Default nn.Linear init = Conv2d's default init (fan_in = 9 * prev).
            layer = nn.Linear(9 * prev, ch, bias=bias)
            layer._skip_custom_init = True
            self.layers.append(layer)
            prev = ch
        self.out = nn.Linear(prev, out_dim, bias=bias)
        nn.init.zeros_(self.out.weight)
        if self.out.bias is not None:
            nn.init.zeros_(self.out.bias)
        self.out._skip_custom_init = True

    @staticmethod
    def _im2col(x: Tensor) -> Tensor:
        """``[n, H, W, c]`` -> ``[n, H/2, W/2, 9c]``: 3x3 stride-2 patches (zero padding 1)."""
        h, w = x.shape[1], x.shape[2]
        xp = F.pad(x, (0, 0, 1, 1, 1, 1))
        return torch.cat(
            [
                xp[:, dy : dy + h : 2, dx : dx + w : 2]
                for dy in range(3)
                for dx in range(3)
            ],
            dim=-1,
        )

    def forward(self, x: Tensor) -> Tensor:
        """``[n, H, W, c]`` -> ``[n, H / 2^L, W / 2^L, out_dim]``."""
        for layer in self.layers:
            x = F.relu(layer(self._im2col(x)))
        return self.out(x)


class FlexiPatchEmbed(nn.Module):
    """Flexible patch embedding nn.Module."""

    def __init__(
        self,
        modality_spec: ModalitySpec,
        base_patch_size_at_16: int | tuple[int, int],
        in_chans: int = 3,
        embedding_size: int = 128,
        norm_layer: nn.Module | None = None,
        bias: bool = True,
        interpolation: str = "bicubic",
        antialias: bool = True,
        use_linear_patch_embed: bool = True,
        patch_embed_hidden_sizes: list[int] | None = None,
        post_proj_hidden_sizes: list[int] | None = None,
        conv_stem_channels: list[int] | None = None,
    ) -> None:
        """2D image to patch embedding w/ flexible patch sizes.

        Extended from: https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/patch_embed.py#L24
        by https://github.com/bwconrad/flexivit/

        Args:
            modality_spec: The modality spec for this modality
            base_patch_size_at_16: Base patch size. i.e the size of the parameter buffer at a resolution of 16
            in_chans: Number of input image channels
            embedding_size: Network embedding dimension size
            norm_layer: Optional normalization layer
            bias: Whether to use bias in convolution
            interpolation: Resize interpolation type
            antialias: Whether to apply antialiasing resizing
            use_linear_patch_embed: If True, use nn.Linear (reshape + matmul via cuBLAS GEMM).
                If False, use nn.Conv2d (required to load checkpoints trained before this flag existed).
            patch_embed_hidden_sizes: Optional list of hidden layer widths for a
                per-pixel MLP applied BEFORE patchification. If None or empty, the
                projection is a single nn.Linear over the flattened patch (current
                behavior). Otherwise, each pixel's ``in_chans`` channels are first
                mapped through
                Linear(in_chans, h[0]) -> ReLU -> Linear(h[0], h[1]) -> ReLU -> ... -> Linear(h[-2], h[-1]) -> ReLU
                (weights shared across all pixels), producing an ``H x W x h[-1]``
                feature map, which is then patchified and projected to
                ``embedding_size`` with a final Linear(h[-1] * p_h * p_w, embedding_size).
                Only supported when use_linear_patch_embed=True.
            post_proj_hidden_sizes: Optional list of hidden layer widths for an MLP
                applied AFTER the patch projection (``self.proj``). Each entry adds a
                ReLU -> Linear(prev, h) layer. Applied before the norm layer.
                Only supported when use_linear_patch_embed=True.
            conv_stem_channels: Optional widths of an overlapping strided conv stem
                added to the patch projection: one 3x3 stride-2 conv (padding 1) + ReLU
                per entry, then a 1x1 conv to ``embedding_size`` that is initialized to
                zero (so the stem starts as a no-op). The strides must multiply to the
                base patch size (e.g. 3 entries for patch size 8), so the stem lands on
                the token grid; its receptive field (15 px for 3 layers) overlaps the
                neighbouring patches. The caller passes ``pixel_visible`` to keep pixels
                of tokens the encoder may not see out of the stem.
        """
        super().__init__()

        self.embedding_size = embedding_size
        self.use_linear_patch_embed = use_linear_patch_embed

        self.modality_spec = modality_spec
        self.base_patch_size = _to_2tuple(
            base_patch_size_at_16 * modality_spec.image_tile_size_factor
        )

        if patch_embed_hidden_sizes and not use_linear_patch_embed:
            raise ValueError(
                "patch_embed_hidden_sizes requires use_linear_patch_embed=True"
            )
        if post_proj_hidden_sizes and not use_linear_patch_embed:
            raise ValueError(
                "post_proj_hidden_sizes requires use_linear_patch_embed=True"
            )

        p_h, p_w = self.base_patch_size
        self.pixel_proj: nn.Sequential | None = None
        if use_linear_patch_embed:
            # Reshape patches to (p1 p2 c) then project — hits cuBLAS GEMM (always fast
            # on TensorCores) vs Conv2d which hits slow cuDNN paths for small in_chans.
            if patch_embed_hidden_sizes:
                # Per-pixel MLP that maps ``in_chans -> h[0] -> ... -> h[-1]`` with
                # ReLU activations (weights shared across every pixel). Applied before
                # patchification; the per-patch projection below then maps the flattened
                # ``h[-1] * p_h * p_w`` pixel features to ``embedding_size``.
                pixel_layers: list[nn.Module] = []
                prev = in_chans
                for h in patch_embed_hidden_sizes:
                    pixel_layers.append(nn.Linear(prev, h, bias=bias))
                    pixel_layers.append(nn.ReLU(inplace=True))
                    prev = h
                self.pixel_proj = nn.Sequential(*pixel_layers)
                for m in self.pixel_proj:
                    if isinstance(m, nn.Linear):
                        m._skip_custom_init = True
                patch_in_features = prev * p_h * p_w
            else:
                patch_in_features = in_chans * p_h * p_w
            self.proj = nn.Linear(patch_in_features, embedding_size, bias=bias)
            # Keep PyTorch's default nn.Linear initialization (kaiming_uniform_) for
            # patch projection to match prior Conv2d behavior; overriding this with
            # encoder-level Xavier init correlated with a PASTIS regression.
            self.proj._skip_custom_init = True

            # Post-projection MLP: ReLU -> Linear(prev, h) for each h.
            self.post_proj: nn.Sequential | None = None
            if post_proj_hidden_sizes:
                post_layers: list[nn.Module] = []
                prev_dim = embedding_size
                for h in post_proj_hidden_sizes:
                    post_layers.append(nn.ReLU(inplace=True))
                    post_layers.append(nn.Linear(prev_dim, h, bias=bias))
                    prev_dim = h
                self.post_proj = nn.Sequential(*post_layers)
                for m in self.post_proj:
                    if isinstance(m, nn.Linear):
                        m._skip_custom_init = True
        else:
            self.proj = nn.Conv2d(
                in_chans,
                embedding_size,
                kernel_size=self.base_patch_size,
                stride=self.base_patch_size,
                bias=bias,
            )
        self.conv_stem: StridedConvStem | None = None
        if conv_stem_channels:
            if p_h != p_w or 2 ** len(conv_stem_channels) != p_h:
                raise ValueError(
                    f"conv_stem_channels {conv_stem_channels}: {len(conv_stem_channels)} "
                    f"stride-2 convs do not reach the patch size {self.base_patch_size}"
                )
            self.conv_stem = StridedConvStem(
                in_chans, conv_stem_channels, embedding_size, bias=bias
            )
        self.norm = norm_layer(embedding_size) if norm_layer else nn.Identity()
        self.interpolation = interpolation
        self.antialias = antialias

    def _resolve_patch_size(
        self, patch_size: int | tuple[int, int] | None
    ) -> tuple[int, int]:
        """Resolve the effective patch size, applying the modality tile size factor."""
        if not patch_size:
            return self.base_patch_size
        if isinstance(patch_size, tuple):
            patch_size = (
                patch_size[0] * self.modality_spec.image_tile_size_factor,
                patch_size[1] * self.modality_spec.image_tile_size_factor,
            )
        else:
            patch_size = patch_size * self.modality_spec.image_tile_size_factor
        resolved = _to_2tuple(patch_size)
        assert isinstance(resolved, tuple) and len(resolved) == 2
        return resolved

    def _project_linear(
        self,
        x: Tensor,
        h_patches: int,
        w_patches: int,
        batch_size: int,
        has_time_dim: bool,
        num_timesteps: int,
    ) -> Tensor:
        """Project patches using nn.Linear (reshape → cuBLAS GEMM → reshape)."""
        p_h, p_w = self.base_patch_size
        if self.pixel_proj is not None:
            # Per-pixel MLP over channels (weights shared across all pixels):
            # [b, c, H, W] -> [b, H, W, c] -> MLP -> [b, H, W, h[-1]]
            # Then patchify: [b, h_patches, w_patches, p_h * p_w * h[-1]]
            x = rearrange(x, "b c h w -> b h w c")
            x = self.pixel_proj(x)
            x = rearrange(x, "b (h p1) (w p2) c -> b (h w) (p1 p2 c)", p1=p_h, p2=p_w)
        else:
            x = rearrange(x, "b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=p_h, p2=p_w)
        x = self.proj(x)
        if self.post_proj is not None:
            x = self.post_proj(x)
        if has_time_dim:
            return rearrange(
                x,
                "(b t) (h w) d -> b h w t d",
                b=batch_size,
                t=num_timesteps,
                h=h_patches,
                w=w_patches,
            )
        return rearrange(x, "b (h w) d -> b h w d", h=h_patches, w=w_patches)

    def _project_conv(
        self,
        x: Tensor,
        batch_size: int,
        has_time_dim: bool,
        num_timesteps: int,
    ) -> Tensor:
        """Project patches using nn.Conv2d (for loading pre-linear checkpoints)."""
        x = self.proj(x)  # b c h w -> b d h_out w_out
        if has_time_dim:
            _, d, h, w = x.shape
            return rearrange(
                x,
                "(b t) d h w -> b h w t d",
                b=batch_size,
                t=num_timesteps,
                h=h,
                w=w,
            )
        return rearrange(x, "b d h w -> b h w d")

    def _apply_conv_stem(
        self,
        x: Tensor,
        pixel_visible: Tensor | None,
        batch_size: int,
        has_time_dim: bool,
        num_timesteps: int,
    ) -> Tensor:
        """Run the conv stem on ``[b', c, H, W]`` pixels, zeroing those not visible.

        ``pixel_visible`` is ``[b', h, w]`` on the input's original pixel grid (``h``
        may differ from ``H`` after a patch-size resize; nearest resizing keeps the
        token-aligned mask exact). Returns the stem features in the token layout of
        the patch projection.
        """
        assert self.conv_stem is not None
        if pixel_visible is not None:
            vis = pixel_visible.to(x.dtype)[:, None]
            if vis.shape[-2:] != x.shape[-2:]:
                vis = F.interpolate(vis, size=x.shape[-2:], mode="nearest")
            x = x * vis
        x = self.conv_stem(rearrange(x, "n c h w -> n h w c"))
        if has_time_dim:
            return rearrange(
                x, "(b t) h w d -> b h w t d", b=batch_size, t=num_timesteps
            )
        return x

    def _resize_per_patch(self, x: Tensor, req_patch_size: tuple[int, int]) -> Tensor:
        """Resize each ``req_patch_size`` patch of ``[n, c, H, W]`` to the base patch size on its own.

        Cuts the image into patches first and resizes every patch independently, so no
        pixel outside a patch reaches that patch's embedding. Resizing the whole image
        (the previous behaviour) let the interpolation kernel read across patch borders,
        leaking masked neighbours' pixels into visible tokens' embeddings during
        pretraining. Rows/columns beyond a whole number of patches are dropped, as the
        token grid already did.
        """
        r_h, r_w = req_patch_size
        p_h, p_w = self.base_patch_size
        n, c, h, w = x.shape
        h_patches, w_patches = h // r_h, w // r_w
        x = x[..., : h_patches * r_h, : w_patches * r_w]
        x = rearrange(x, "n c (h ph) (w pw) -> (n h w) c ph pw", ph=r_h, pw=r_w)
        x = F.interpolate(
            x, size=(p_h, p_w), mode=self.interpolation, antialias=self.antialias
        )
        return rearrange(
            x, "(n h w) c ph pw -> n c (h ph) (w pw)", n=n, h=h_patches, w=w_patches
        )

    def forward(
        self,
        x: Tensor,
        patch_size: int | tuple[int, int] | None = None,
        pixel_visible: Tensor | None = None,
    ) -> Tensor:
        """Forward pass for the FlexiPatchEmbed module.

        Args:
            x: Input tensor with shape [b, h, w, (t), c]
            patch_size: Requested patch size to use for the embedding. If None, uses the base patch size.
            pixel_visible: Optional boolean [b, h, w, (t)]: the pixels whose token the
                encoder sees. Only used by the conv stem, whose receptive field crosses
                patch borders: pixels outside it are zeroed before the stem so masked
                tokens cannot leak into visible ones. None = every pixel visible.
        """
        batch_size = x.shape[0]
        has_time_dim = len(x.shape) == 5
        num_timesteps = x.shape[3] if has_time_dim else 0

        if has_time_dim:
            x = rearrange(x, "b h w t c -> (b t) c h w")
            if pixel_visible is not None:
                pixel_visible = rearrange(pixel_visible, "b h w t -> (b t) h w")
        else:
            x = rearrange(x, "b h w c -> b c h w")

        req_patch_size = self._resolve_patch_size(patch_size)

        if req_patch_size != self.base_patch_size:
            x = self._resize_per_patch(x, req_patch_size)

        p_h, p_w = self.base_patch_size
        h_patches, w_patches = x.shape[-2] // p_h, x.shape[-1] // p_w

        stem = None
        if self.conv_stem is not None:
            stem = self._apply_conv_stem(
                x, pixel_visible, batch_size, has_time_dim, num_timesteps
            )

        if self.use_linear_patch_embed:
            x = self._project_linear(
                x, h_patches, w_patches, batch_size, has_time_dim, num_timesteps
            )
        else:
            x = self._project_conv(x, batch_size, has_time_dim, num_timesteps)

        if stem is not None:
            x = x + stem

        return self.norm(x)


class FlexiPatchReconstruction(nn.Module):
    """Flexible patch reconstruction nn.Module."""

    def __init__(
        self,
        max_patch_size: int | tuple[int, int],
        out_chans: int = 3,
        embedding_size: int = 128,
        norm_layer: nn.Module | None = None,
        bias: bool = True,
        interpolation: str = "bicubic",
        antialias: bool = True,
    ) -> None:
        """Patch embeding to 2d image reconstruction w/ flexible patch sizes.

        Args:
            max_patch_size: Base patch size. i.e the size of the parameter buffer
            out_chans: Number of out image channels
            embedding_size: Network embedding dimension size
            norm_layer: Optional normalization layer
            bias: Whether to use bias in convolution
            interpolation: Resize interpolation type
            antialias: Whether to apply antialiasing resizing
        """
        super().__init__()

        self.embedding_size = embedding_size

        self.max_patch_size = _to_2tuple(max_patch_size)

        self.proj = nn.ConvTranspose2d(
            embedding_size,
            out_chans,
            kernel_size=max_patch_size,
            stride=max_patch_size,
            bias=bias,
        )
        self.norm = norm_layer(embedding_size) if norm_layer else nn.Identity()
        self.interpolation = interpolation
        self.antialias = antialias

    def _resize(self, x: Tensor, shape: tuple[int, int]) -> Tensor:
        """Resize the input tensor to the target shape.

        Args:
            x: Input tensor
            shape: Target shape

        Returns:
            Resized tensor
        """
        x_resized = F.interpolate(
            x[None, None, ...],
            shape,
            mode=self.interpolation,
            antialias=self.antialias,
        )
        return x_resized[0, 0, ...]

    def forward(
        self,
        x: Tensor,
        patch_size: int | tuple[int, int] | None = None,
    ) -> Tensor | tuple[Tensor, tuple[int, int]]:
        """Forward pass for the FlexiPatchReconstruction module.

        Args:
            x: Input tensor with shape [b, h, w, (t), d]
            patch_size: Patch size to use for the reconstruction. If None, the base patch size
                will be used.
        """
        # x has input shape [b, h, w, (t), d]
        if len(x.shape) == 4:
            has_time_dimension = False
            b, h, w, d = x.shape
            t = 1
        else:
            has_time_dimension = True
            b, h, w, t, d = x.shape

        if not patch_size:
            # During evaluation use base patch size if not specified
            patch_size = self.max_patch_size

        patch_size = _to_2tuple(patch_size)

        if has_time_dimension:
            x = rearrange(x, "b h w t d -> (b t) d h w", b=b, t=t)
        else:
            x = rearrange(x, "b h w d -> b d h w")

        x = self.proj(x)

        if patch_size != self.max_patch_size:
            x = rearrange(
                x,
                "b c (h p_h) (w p_w) -> b h w c p_h p_w",
                p_h=self.max_patch_size[0],
                p_w=self.max_patch_size[1],
            )
            bl, hl, wl, cl = x.shape[:4]
            x = rearrange(x, "b h w c p_h p_w -> (b h w) c p_h p_w")
            x = F.interpolate(
                x, patch_size, mode=self.interpolation, antialias=self.antialias
            )
            x = rearrange(
                x, "(b h w) c p_h p_w -> b c (h p_h) (w p_w)", b=bl, h=hl, w=wl
            )

        if has_time_dimension:
            x = rearrange(x, "(b t) c h w -> b h w t c", b=b, t=t)
        else:
            x = rearrange(x, "b c h w -> b h w c")

        x = self.norm(x)

        return x
