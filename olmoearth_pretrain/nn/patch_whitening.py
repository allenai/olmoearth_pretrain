"""PCA patch-whitening init of the patch embeddings from data statistics.

airbench's largest single gain is initializing its first layer from a whitening of
real image patches. Here the same idea is applied to each band set's
:class:`~olmoearth_pretrain.nn.flexi_patch_embed.FlexiPatchEmbed` of the online encoder:
at init, the first ``k`` principal directions of that band set's base-size patches (as
the encoder sees them: normalized, band-dropped, resized to the base patch size) are
mapped to unit variance and decorrelated, and the rest of the map is small random.

**Statistics** (:func:`patch_stats`, :func:`save_stats`, built by
``scripts/fast_recipe/patch_whiten_stats.py``): per band set, the mean and the
eigendecomposition of the covariance of single pixels (``C`` channels) and of
base-size patches (``p * p * C`` values, flattened ``(p1, p2, c)`` like the patch
embedding flattens them).

**The map** (:func:`whiten_patch_embed`). Base-size patches are what every token sees:
FlexiPatchEmbed resizes the image so each requested patch becomes a base-size patch, and
only the weights at the base size exist, so the whitening is defined there and other
patch sizes go through the existing resize. With the v1.2+ per-pixel MLP
(``patch_embed_hidden_sizes=[h]``: ``Linear(C, h) -> ReLU`` per pixel, then a
``Linear(p * p * h, D)`` over the patch) the two layers are set so their composition
is exactly the patch whitening:

* per pixel, ``r = min(C, h // 2)`` units compute the channel-whitened pixel
  ``z = (L + eps_c)^-1/2 V^T (x - mu)`` and ``r`` more compute ``-z`` (airbench's
  +/- filters), so after the ReLU ``relu(z) - relu(-z) = z`` carries ``z`` exactly; the
  other ``h - 2r`` units keep their default init;
* the patch projection maps those features to ``Q S U_k^T (x_patch - m)``: ``U_k`` the
  top-``k`` patch principal directions, ``S = diag((s_j + eps_p)^-1/2)``, ``Q`` a random
  orthonormal ``D x k`` frame (band sets get mutually orthogonal frames when they fit
  in ``D``); plus ``rest_scale`` x its default init.

``eps_c`` and ``eps_p`` are ``eps`` x the mean eigenvalue of their covariance: a
direction well above it gets unit variance, one well below is damped instead of
amplified (the low end of a patch spectrum is mostly resampling and noise).

Without the per-pixel MLP the patch projection gets the patch whitening directly.

**Pixel mode** (:func:`whiten_pixel_embed`, ``whiten_patch_embeddings(mode="pixel")``;
meant for the frozen target): the patch embedding outputs ``Q_c mean_i z_i``, the mean
over the base patch's pixels of the channel-whitened pixel ``z_i`` (same first layer as
above), with ``Q_c`` a random orthonormal ``D x r`` frame; plus ``rest_scale`` x the
default init. A constant patch (a ps=1 token) maps to ``Q_c z`` exactly, so the channel
spectrum of such tokens is white whatever mixture of patch sizes the statistics came
from, which the patch-space map is not (its eigenvectors mix a minor channel's constant
component with spatial components, so constant patches come out with a few channel
directions amplified and others damped). The price: no spatial whitening inside a patch
(the token sees only the patch's mean pixel). ``eps_c`` is relative to the mean of only
``C`` pixel eigenvalues, so pixel mode needs a smaller ``eps`` than the patch map for the
same flatness.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

logger = logging.getLogger(__name__)

STATS_FORMAT_VERSION = 1
# Default number of patch principal directions whitened per band set.
DEFAULT_K = 128
# Eigenvalue regularization, relative to the mean eigenvalue of the covariance.
DEFAULT_EPS = 0.1
# The default-init weights are kept at this scale on top of the whitening map.
DEFAULT_REST_SCALE = 0.1
# Seed of the random orthonormal frames (independent of the global RNG).
DEFAULT_SEED = 0
# whiten_patch_embeddings modes: the patch-space map, or the mean channel-whitened pixel.
WHITEN_MODES = ("patch", "pixel")


@dataclass
class BandSetStats:
    """Pixel and base-size patch statistics of one band set.

    Attributes:
        pixel_mean: ``[C]``.
        pixel_evals: ``[C]`` covariance eigenvalues, descending.
        pixel_evecs: ``[C, C]`` eigenvectors as columns, in ``pixel_evals`` order.
        patch_mean: ``[P * C]`` (``P = p * p`` pixels, flattened ``(p1, p2, c)``).
        patch_evals: ``[P * C]`` descending.
        patch_evecs: ``[P * C, P * C]`` columns.
        patch_size: Base patch side ``p``.
    """

    pixel_mean: np.ndarray
    pixel_evals: np.ndarray
    pixel_evecs: np.ndarray
    patch_mean: np.ndarray
    patch_evals: np.ndarray
    patch_evecs: np.ndarray
    patch_size: int

    @property
    def num_channels(self) -> int:
        """Channels ``C``."""
        return int(self.pixel_mean.shape[0])


def _eigh_desc(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending, clipped at 0) and eigenvectors of a symmetric matrix."""
    evals, evecs = np.linalg.eigh((cov + cov.T) / 2)
    order = np.argsort(evals)[::-1]
    return np.clip(evals[order], 0.0, None), evecs[:, order]


class Moments:
    """Running count, sum and sum of outer products of row vectors (float64)."""

    def __init__(self, dim: int) -> None:
        """Start empty."""
        self.n = 0
        self.sum = torch.zeros(dim, dtype=torch.float64)
        self.outer = torch.zeros(dim, dim, dtype=torch.float64)

    def update(self, x: torch.Tensor | np.ndarray) -> None:
        """Add the rows of ``x`` ``[N, dim]``."""
        x = torch.as_tensor(x).to(torch.float64)
        self.n += x.shape[0]
        self.sum += x.sum(0)
        self.outer += x.T @ x

    def mean_cov(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean and (unbiased) covariance."""
        if self.n < 2:
            raise ValueError("need at least two samples")
        mean = self.sum / self.n
        cov = (self.outer - self.n * torch.outer(mean, mean)) / (self.n - 1)
        return mean.numpy(), cov.numpy()


def stats_from_moments(
    pixels: Moments, patches: Moments, patch_size: int
) -> BandSetStats:
    """:class:`BandSetStats` from pixel ``[C]`` and patch ``[p * p * C]`` moments."""
    c = pixels.sum.shape[0]
    if patches.sum.shape[0] != patch_size * patch_size * c:
        raise ValueError(
            f"patches have {patches.sum.shape[0]} values, expected {patch_size}^2 x {c}"
        )
    pixel_mean, pixel_cov = pixels.mean_cov()
    patch_mean, patch_cov = patches.mean_cov()
    pixel_evals, pixel_evecs = _eigh_desc(pixel_cov)
    patch_evals, patch_evecs = _eigh_desc(patch_cov)
    return BandSetStats(
        pixel_mean=pixel_mean,
        pixel_evals=pixel_evals,
        pixel_evecs=pixel_evecs,
        patch_mean=patch_mean,
        patch_evals=patch_evals,
        patch_evecs=patch_evecs,
        patch_size=patch_size,
    )


def patch_stats(
    pixels: np.ndarray | torch.Tensor,
    patches: np.ndarray | torch.Tensor,
    patch_size: int,
) -> BandSetStats:
    """Statistics from sample pixels ``[N, C]`` and base-size patches ``[M, p * p * C]``."""
    pixel_moments = Moments(pixels.shape[1])
    pixel_moments.update(pixels)
    patch_moments = Moments(patches.shape[1])
    patch_moments.update(patches)
    return stats_from_moments(pixel_moments, patch_moments, patch_size)


_FIELDS = (
    "pixel_mean",
    "pixel_evals",
    "pixel_evecs",
    "patch_mean",
    "patch_evals",
    "patch_evecs",
)


def save_stats(
    path: str | os.PathLike,
    stats: dict[str, BandSetStats],
    meta: dict[str, Any] | None = None,
) -> None:
    """Write ``{band set key: stats}`` (keys ``<modality>__<band set index>``) to an npz."""
    arrays: dict[str, np.ndarray] = {}
    for key, st in stats.items():
        for name in _FIELDS:
            arrays[f"{key}/{name}"] = np.asarray(getattr(st, name), dtype=np.float32)
        arrays[f"{key}/patch_size"] = np.asarray(st.patch_size)
    info = {"format_version": STATS_FORMAT_VERSION, "keys": sorted(stats)}
    info.update(meta or {})
    arrays["meta"] = np.asarray(json.dumps(info))
    np.savez_compressed(path, **arrays)


def load_stats(path: str | os.PathLike) -> dict[str, BandSetStats]:
    """Read :func:`save_stats` output."""
    with np.load(path) as data:
        info = json.loads(str(data["meta"]))
        if info.get("format_version") != STATS_FORMAT_VERSION:
            raise ValueError(
                f"{path}: patch-whitening stats format {info.get('format_version')}, "
                f"expected {STATS_FORMAT_VERSION}"
            )
        return {
            key: BandSetStats(
                **{name: data[f"{key}/{name}"].astype(np.float64) for name in _FIELDS},
                patch_size=int(data[f"{key}/patch_size"]),
            )
            for key in info["keys"]
        }


def _whitening(
    evals: np.ndarray, evecs: np.ndarray, k: int, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(scales [k], directions [n, k])``: the top-``k`` directions and their scalings."""
    reg = eps * float(evals.mean())
    k = min(k, evals.shape[0])
    if reg <= 0 and np.any(evals[:k] <= 0):
        raise ValueError("zero-variance direction with eps=0; set eps > 0")
    return 1.0 / np.sqrt(evals[:k] + reg), evecs[:, :k]


def random_frames(
    dim: int, ks: list[int], generator: torch.Generator
) -> list[torch.Tensor]:
    """Random orthonormal ``[dim, k]`` frames, mutually orthogonal if ``sum(ks) <= dim``."""
    if sum(ks) <= dim:
        q, _ = torch.linalg.qr(
            torch.randn(dim, dim, generator=generator, dtype=torch.float64)
        )
        out, start = [], 0
        for k in ks:
            out.append(q[:, start : start + k])
            start += k
        return out
    return [
        torch.linalg.qr(torch.randn(dim, k, generator=generator, dtype=torch.float64))[
            0
        ]
        for k in ks
    ]


def _check_patch_embed(module: nn.Module, stats: BandSetStats, dim: int) -> int:
    """Raise unless ``module`` can be whitened with ``stats``; returns ``p * p``."""
    from olmoearth_pretrain.nn.flexi_patch_embed import FlexiPatchEmbed

    if not isinstance(module, FlexiPatchEmbed) or not module.use_linear_patch_embed:
        raise ValueError("patch whitening needs a linear FlexiPatchEmbed")
    if module.post_proj is not None:
        raise ValueError("patch whitening does not support post_proj_hidden_sizes")
    p_h, p_w = module.base_patch_size
    if p_h != p_w or p_h != stats.patch_size:
        raise ValueError(
            f"stats are for {stats.patch_size}px base patches, module has {p_h}x{p_w}"
        )
    if module.proj.out_features != dim:
        raise ValueError(
            f"frame has {dim} rows, the embedding is {module.proj.out_features}"
        )
    return p_h * p_w


def _pixel_linear(module: nn.Module) -> nn.Linear | None:
    """The per-pixel MLP's single hidden layer (None without a per-pixel MLP)."""
    if module.pixel_proj is None:
        return None
    linears = [mm for mm in module.pixel_proj if isinstance(mm, nn.Linear)]
    if len(linears) != 1:
        raise ValueError("patch whitening supports one per-pixel hidden layer")
    return linears[0]


def pixel_rank(module: nn.Module, stats: BandSetStats, k: int, dim: int) -> int:
    """Channel components :func:`whiten_pixel_embed` whitens (its frame's width)."""
    first = _pixel_linear(module)
    r = min(k, stats.num_channels, dim)
    return r if first is None else min(r, first.out_features // 2)


@torch.no_grad()
def whiten_pixel_embed(
    module: nn.Module,
    stats: BandSetStats,
    frame: torch.Tensor,
    eps: float = DEFAULT_EPS,
    rest_scale: float = DEFAULT_REST_SCALE,
) -> dict[str, float]:
    """Set a FlexiPatchEmbed's linears so its output is ``frame @`` the mean whitened pixel.

    ``frame``: ``[D, r]`` orthonormal, ``r <= C`` (:func:`pixel_rank`): the top ``r``
    channel principal directions, ``z = (L_r + eps_c)^-1/2 V_r^T (x - mu)``, averaged
    over the base patch's pixels. See the module docstring (pixel mode). Returns a
    summary (``k`` = ``r``, ``whitened_variance`` = ``sum_j l_j / (l_j + eps_c)``).
    """
    dim, r = frame.shape
    num_pixels = _check_patch_embed(module, stats, dim)
    c = stats.num_channels
    if r > c:
        raise ValueError(f"frame has {r} columns, the band set {c} channels")
    proj: nn.Linear = module.proj
    c_scales, c_dirs = _whitening(stats.pixel_evals, stats.pixel_evecs, r, eps)
    w_c = torch.from_numpy(c_scales)[:, None] * torch.from_numpy(c_dirs).T  # [r, C]
    mu_c = torch.from_numpy(stats.pixel_mean)
    frame64 = frame.to(torch.float64)
    default_w = proj.weight.detach().to(torch.float64).clone()
    default_b = (
        proj.bias.detach().to(torch.float64).clone()
        if proj.bias is not None
        else torch.zeros(dim, dtype=torch.float64)
    )
    first = _pixel_linear(module)
    if first is None:
        if proj.in_features != num_pixels * c:
            raise ValueError(
                f"proj takes {proj.in_features} inputs, stats have {num_pixels * c}"
            )
        # e = frame W_c (mean_i x_i - mu): each (p1, p2) pixel block gets frame W_c / P.
        block = frame64 @ w_c / num_pixels  # [D, C]
        weight = block.repeat(1, num_pixels)
        bias = -(frame64 @ (w_c @ mu_c))
    else:
        hidden = first.out_features
        if first.in_features != c:
            raise ValueError(f"pixel layer takes {first.in_features} channels, not {c}")
        if 2 * r > hidden:
            raise ValueError(f"{hidden} hidden units cannot carry +/- {r} components")
        b_c = -(w_c @ mu_c)
        dtype = first.weight.dtype
        first.weight[:r] = w_c.to(dtype)
        first.weight[r : 2 * r] = (-w_c).to(dtype)
        if first.bias is not None:
            first.bias[:r] = b_c.to(dtype)
            first.bias[r : 2 * r] = (-b_c).to(dtype)
        elif torch.any(b_c != 0):
            raise ValueError("patch whitening needs the pixel layer's bias")
        # relu(z) - relu(-z) = z per pixel; e = frame mean_i z_i.
        weight = torch.zeros(dim, num_pixels, hidden, dtype=torch.float64)
        weight[:, :, :r] = frame64[:, None, :] / num_pixels
        weight[:, :, r : 2 * r] = -frame64[:, None, :] / num_pixels
        weight = weight.reshape(dim, num_pixels * hidden)
        bias = torch.zeros(dim, dtype=torch.float64)
    proj.weight.copy_((weight + rest_scale * default_w).to(proj.weight.dtype))
    if proj.bias is not None:
        proj.bias.copy_((bias + rest_scale * default_b).to(proj.bias.dtype))
    elif torch.any(bias != 0):
        raise ValueError("patch whitening needs the patch projection's bias")
    reg = eps * float(stats.pixel_evals.mean())
    top = stats.pixel_evals[:r]
    return {"k": float(r), "whitened_variance": float((top / (top + reg)).sum())}


@torch.no_grad()
def whiten_patch_embed(
    module: nn.Module,
    stats: BandSetStats,
    frame: torch.Tensor,
    eps: float = DEFAULT_EPS,
    rest_scale: float = DEFAULT_REST_SCALE,
) -> dict[str, float]:
    """Set a FlexiPatchEmbed's linears so its output is ``frame @ whitened patch``.

    ``frame``: ``[D, k]`` orthonormal; ``k`` principal directions are whitened. See the
    module docstring for the map. Returns a summary (``k``, the expected variance of the
    whitened coordinates, ``sum_j s_j / (s_j + eps_p)``).
    """
    dim, k = frame.shape
    num_pixels = _check_patch_embed(module, stats, dim)
    c = stats.num_channels
    proj: nn.Linear = module.proj

    scales, dirs = _whitening(stats.patch_evals, stats.patch_evecs, k, eps)
    frame64 = frame.to(torch.float64)
    # Patch whitening in pixel space: e = W_x (x_patch - m), W_x [D, P*C].
    w_x = frame64 @ (torch.from_numpy(scales)[:, None] * torch.from_numpy(dirs).T)
    m = torch.from_numpy(stats.patch_mean)
    default_w = proj.weight.detach().to(torch.float64).clone()
    default_b = (
        proj.bias.detach().to(torch.float64).clone()
        if proj.bias is not None
        else torch.zeros(dim, dtype=torch.float64)
    )

    if module.pixel_proj is None:
        if proj.in_features != num_pixels * c:
            raise ValueError(
                f"proj takes {proj.in_features} inputs, stats have {num_pixels * c}"
            )
        weight = w_x
        bias = -(w_x @ m)
    else:
        first = _pixel_linear(module)
        assert first is not None
        hidden = first.out_features
        if first.in_features != c:
            raise ValueError(f"pixel layer takes {first.in_features} channels, not {c}")
        r = min(c, hidden // 2)
        if r < c:
            logger.warning(
                "patch whitening: %d hidden units carry %d of %d channel components",
                hidden,
                r,
                c,
            )
        c_scales, c_dirs = _whitening(stats.pixel_evals, stats.pixel_evecs, r, eps)
        w_c = torch.from_numpy(c_scales)[:, None] * torch.from_numpy(c_dirs).T  # [r, C]
        mu_c = torch.from_numpy(stats.pixel_mean)
        b_c = -(w_c @ mu_c)
        dtype = first.weight.dtype
        first.weight[:r] = w_c.to(dtype)
        first.weight[r : 2 * r] = (-w_c).to(dtype)
        if first.bias is not None:
            first.bias[:r] = b_c.to(dtype)
            first.bias[r : 2 * r] = (-b_c).to(dtype)
        elif torch.any(b_c != 0):
            raise ValueError("patch whitening needs the pixel layer's bias")
        # x_pixel - mu_c = M z with M = V_r (L_r + eps_c)^1/2 (exact when r == C).
        inv = torch.from_numpy(c_dirs) / torch.from_numpy(c_scales)[None, :]  # [C, r]
        w_xi = w_x.view(dim, num_pixels, c)  # pixel i's [D, C] block
        a = torch.einsum("dic,cr->dir", w_xi, inv)  # weights on z_i
        weight = torch.zeros(dim, num_pixels, hidden, dtype=torch.float64)
        weight[:, :, :r] = a
        weight[:, :, r : 2 * r] = -a
        weight = weight.reshape(dim, num_pixels * hidden)
        # e = sum_i W_xi (mu_c + M z_i) - W_x m.
        bias = w_xi.sum(1) @ mu_c - w_x @ m
    proj.weight.copy_((weight + rest_scale * default_w).to(proj.weight.dtype))
    if proj.bias is not None:
        proj.bias.copy_((bias + rest_scale * default_b).to(proj.bias.dtype))
    elif torch.any(bias != 0):
        raise ValueError("patch whitening needs the patch projection's bias")
    reg = eps * float(stats.patch_evals.mean())
    top = stats.patch_evals[:k]
    return {"k": float(k), "whitened_variance": float((top / (top + reg)).sum())}


@torch.no_grad()
def whiten_patch_embeddings(
    patch_embeddings: nn.Module,
    stats_path: str | os.PathLike,
    k: int = DEFAULT_K,
    eps: float = DEFAULT_EPS,
    rest_scale: float = DEFAULT_REST_SCALE,
    seed: int = DEFAULT_SEED,
    mode: str = "patch",
) -> dict[str, dict[str, float]]:
    """Whiten every band set of a MultiModalPatchEmbeddings that the stats file covers.

    Band sets missing from the stats (e.g. the decode-only maps) keep their init.
    ``mode``: ``"patch"`` (:func:`whiten_patch_embed`, ``k`` patch directions) or
    ``"pixel"`` (:func:`whiten_pixel_embed`, up to ``k`` channel directions).
    Returns the per-band-set summaries.
    """
    if mode not in WHITEN_MODES:
        raise ValueError(f"whitening mode must be one of {WHITEN_MODES}, got {mode!r}")
    stats = load_stats(stats_path)
    targets: list[tuple[str, nn.Module, BandSetStats]] = []
    for per_bandset in patch_embeddings.per_modality_embeddings.values():
        for key, module in per_bandset.items():
            if key in stats:
                targets.append((key, module, stats[key]))
    if not targets:
        raise ValueError(f"{stats_path} covers none of the model's band sets")
    dim = patch_embeddings.embedding_size
    if mode == "pixel":
        ks = [pixel_rank(module, st, k, dim) for _, module, st in targets]
        whiten = whiten_pixel_embed
    else:
        ks = [min(k, st.patch_evals.shape[0], dim) for _, _, st in targets]
        whiten = whiten_patch_embed
    frames = random_frames(dim, ks, torch.Generator().manual_seed(seed))
    out = {}
    for (key, module, st), frame in zip(targets, frames):
        out[key] = whiten(module, st, frame, eps=eps, rest_scale=rest_scale)
    logger.info("patch whitening (%s) from %s: %s", mode, stats_path, out)
    return out
