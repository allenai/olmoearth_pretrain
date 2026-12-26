"""Flexible patch embedding Module.

Extended from: https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/patch_embed.py#L24
by https://github.com/bwconrad/flexivit/
"""

import functools
import logging
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from olmoearth_pretrain.data.constants import ModalitySpec

logger = logging.getLogger(__name__)


@functools.cache
def _resize_taps_cached(
    in_size: int, out_size: int, mode: str, antialias: bool
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[float, ...], ...]]:
    # The weights F.interpolate applies along one axis: its output on the identity
    # (float64, CPU), as (index, weight) taps per output position, zero-padded. The
    # other axis is kept at 2 -> 2 (the identity map): with a size-1 axis, torch's CPU
    # kernel gives the other axis's weights of output position 0 everywhere.
    eye = torch.eye(in_size, dtype=torch.float64).view(in_size, 1, in_size, 1)
    eye = eye.expand(in_size, 1, in_size, 2).contiguous()
    dense = F.interpolate(eye, size=(out_size, 2), mode=mode, antialias=antialias)
    dense = dense[:, 0, :, 0].T  # [out, in]
    nonzero = [torch.nonzero(row).flatten().tolist() for row in dense]
    width = max(len(n) for n in nonzero)
    index, weight = [], []
    for row, cols in zip(dense, nonzero):
        pad = width - len(cols)
        last = cols[-1] if cols else 0
        index.append(tuple(cols + [last] * pad))
        weight.append(tuple([float(row[c]) for c in cols] + [0.0] * pad))
    return tuple(index), tuple(weight)


@torch.compiler.assume_constant_result
def resize_taps(
    in_size: int, out_size: int, mode: str, antialias: bool
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[float, ...], ...]]:
    """``F.interpolate``'s per-axis taps: ``(index, weight)``, each ``[out][T]`` tuples.

    Separable modes (``bilinear``, ``bicubic``, with or without antialias) apply, along
    each axis, a fixed linear map from ``in_size`` to ``out_size`` positions; these are
    its nonzero entries per output position (padded with zero weights). Plain Python
    constants, so a compiled caller bakes them in (``assume_constant_result``).
    """
    return _resize_taps_cached(in_size, out_size, mode, antialias)


def separable_resize(
    x: Tensor, size: tuple[int, int], mode: str = "bicubic", antialias: bool = True
) -> Tensor:
    """``F.interpolate(x, size, mode=mode, antialias=antialias)`` as two tap sums.

    ``x``: ``[..., H, W]``. The same weights as torch's kernel (:func:`resize_taps`),
    summed over the width taps first, then the height taps, as torch's antialias kernel
    nests them, so the result agrees to float rounding; written as gathers and small
    sums, which Inductor fuses (torch's antialias kernel is slow on many small images).
    """
    in_h, in_w = x.shape[-2], x.shape[-1]
    out_h, out_w = size
    idx_w, w_w = resize_taps(in_w, out_w, mode, antialias)
    idx_h, w_h = resize_taps(in_h, out_h, mode, antialias)
    index_w = torch.tensor(idx_w, dtype=torch.long, device=x.device)
    weight_w = torch.tensor(w_w, dtype=x.dtype, device=x.device)
    index_h = torch.tensor(idx_h, dtype=torch.long, device=x.device)
    weight_h = torch.tensor(w_h, dtype=x.dtype, device=x.device)
    # [..., H, W] -> [..., H, out_w, Tw] -> [..., H, out_w]
    rows = (x[..., index_w] * weight_w).sum(-1)
    # [..., H, out_w] -> [..., out_h, Th, out_w] -> [..., out_h, out_w]
    return (rows[..., index_h, :] * weight_h[..., None]).sum(-2)


def _to_2tuple(x: int | tuple[int, ...]) -> tuple[int, int]:
    """Convert a scalar or 2-element iterable to a (h, w) tuple."""
    if isinstance(x, int):
        return (x, x)
    if isinstance(x, Iterable) and not isinstance(x, str):
        values = tuple(x)
        assert len(values) == 2, "x must be a 2-tuple"
        return (int(values[0]), int(values[1]))
    raise TypeError(f"Expected int or tuple[int, int], got {type(x)}")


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
        per_patch_resize: bool = False,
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
            per_patch_resize: How to resize below the base patch size. If False
                (default, what the released v1.x weights were trained with), the whole
                image is resized and then patchified, so the interpolation kernel reads
                across patch borders. If True, the image is cut into patches first and
                each patch is resized on its own, so no pixel outside a patch reaches
                its embedding (during masked pretraining the whole-image resize leaks
                masked neighbours' border pixels into visible tokens).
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
        self.norm = norm_layer(embedding_size) if norm_layer else nn.Identity()
        self.interpolation = interpolation
        self.antialias = antialias
        self.per_patch_resize = per_patch_resize
        # Opt-in (set on the instance): the whole-image resize as
        # separable_resize (same weights, float rounding).
        self.fast_resize = False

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

    def _resize_per_patch(self, x: Tensor, req_patch_size: tuple[int, int]) -> Tensor:
        """Resize each ``req_patch_size`` patch of ``[n, c, H, W]`` to the base patch size on its own.

        Cuts the image into patches first and resizes every patch independently, so no
        pixel outside a patch reaches that patch's embedding. Rows/columns beyond a
        whole number of patches are dropped, as the whole-image resize does.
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

    def _to_base_patch_size(
        self, x: Tensor, patch_size: int | tuple[int, int] | None
    ) -> Tensor:
        """``[b, h, w, (t), c]`` -> ``[(b t), c, H, W]``, resized so patches are base-sized."""
        if len(x.shape) == 5:
            x = rearrange(x, "b h w t c -> (b t) c h w")
        else:
            x = rearrange(x, "b h w c -> b c h w")
        req_patch_size = self._resolve_patch_size(patch_size)
        if req_patch_size != self.base_patch_size:
            if self.per_patch_resize:
                x = self._resize_per_patch(x, req_patch_size)
            else:
                shape = x.shape[-2:]
                new_shape = (
                    shape[0] // req_patch_size[0] * self.base_patch_size[0],
                    shape[1] // req_patch_size[1] * self.base_patch_size[1],
                )
                if self.fast_resize:
                    x = separable_resize(
                        x, new_shape, mode=self.interpolation, antialias=self.antialias
                    )
                else:
                    x = F.interpolate(
                        x,
                        size=new_shape,
                        mode=self.interpolation,
                        antialias=self.antialias,
                    )
        return x

    def forward_selected(
        self,
        x: Tensor,
        patch_size: int | tuple[int, int] | None,
        index: Tensor,
    ) -> Tensor:
        """Embed only the tokens at ``index``: the same values as :meth:`forward`'s.

        The resize still runs on the whole image (whole-image interpolation reads across
        patch borders), then only the selected patches go through the per-pixel MLP, the
        projection and the norm, which act on each pixel or patch alone, so the selected
        tokens get the values :meth:`forward` gives them (up to GEMM rounding).

        Args:
            x: ``[b, h, w, (t), c]`` input, as for :meth:`forward`.
            patch_size: As for :meth:`forward`.
            index: ``[b, k]`` long, flat token indices in :meth:`forward`'s output order
                (``h, w, t`` row-major).

        Returns:
            ``[b, k, embedding_size]``.
        """
        if not self.use_linear_patch_embed:
            raise NotImplementedError("forward_selected needs use_linear_patch_embed")
        batch_size = x.shape[0]
        num_timesteps = x.shape[3] if len(x.shape) == 5 else 1
        x = self._to_base_patch_size(x, patch_size)
        return self.forward_selected_resized(x, batch_size, num_timesteps, index)

    def resize_to_base(
        self, x: Tensor, patch_size: int | tuple[int, int] | None
    ) -> Tensor:
        """``[b, h, w, (t), c]`` -> ``[(b t), c, H, W]`` at the base patch size.

        The first half of :meth:`forward_selected`; it reads no parameter, so modules
        with the same base patch size and interpolation give the same result.
        """
        return self._to_base_patch_size(x, patch_size)

    def forward_selected_resized(
        self, x: Tensor, batch_size: int, num_timesteps: int, index: Tensor
    ) -> Tensor:
        """:meth:`forward_selected` from :meth:`resize_to_base`'s output.

        Args:
            x: ``[(b t), c, H, W]``.
            batch_size: ``b``.
            num_timesteps: ``t`` (1 without a time dimension).
            index: As for :meth:`forward_selected`.
        """
        if not self.use_linear_patch_embed:
            raise NotImplementedError("forward_selected needs use_linear_patch_embed")
        p_h, p_w = self.base_patch_size
        patches = rearrange(
            x,
            "(b t) c (h p1) (w p2) -> b (h w t) (p1 p2) c",
            b=batch_size,
            t=num_timesteps,
            p1=p_h,
            p2=p_w,
        )
        k = index.shape[1]
        patches = patches.gather(
            1, index[:, :, None, None].expand(-1, -1, *patches.shape[2:])
        )
        if self.pixel_proj is not None:
            patches = self.pixel_proj(patches)
        out = self.proj(patches.reshape(batch_size, k, -1))
        if self.post_proj is not None:
            out = self.post_proj(out)
        return self.norm(out)

    def forward(
        self,
        x: Tensor,
        patch_size: int | tuple[int, int] | None = None,
    ) -> Tensor:
        """Forward pass for the FlexiPatchEmbed module.

        Args:
            x: Input tensor with shape [b, h, w, (t), c]
            patch_size: Requested patch size to use for the embedding. If None, uses the base patch size.
        """
        batch_size = x.shape[0]
        has_time_dim = len(x.shape) == 5
        num_timesteps = x.shape[3] if has_time_dim else 0
        x = self._to_base_patch_size(x, patch_size)

        p_h, p_w = self.base_patch_size
        h_patches, w_patches = x.shape[-2] // p_h, x.shape[-1] // p_w

        if self.use_linear_patch_embed:
            x = self._project_linear(
                x, h_patches, w_patches, batch_size, has_time_dim, num_timesteps
            )
        else:
            x = self._project_conv(x, batch_size, has_time_dim, num_timesteps)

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
