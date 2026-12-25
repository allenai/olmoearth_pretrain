"""Supervision heads for direct supervision of decode-only modalities.

Every head reads the encoder's location-token grid (the AttentionPooler bottleneck), so the
supervision gradient flows straight into the representation the decoder and the
downstream probes consume. Per-modality linear heads predict a
max_patch_size x max_patch_size sub-patch grid per location token, unfolded and
then bilinearly resized to the target's pixel resolution; non-spatial modalities
read the mean-location-token grid and predict one vector per sample.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample

logger = logging.getLogger(__name__)


class SupervisionTaskType(StrEnum):
    """Type of supervision task for a modality."""

    CLASSIFICATION = "classification"
    BINARY_CLASSIFICATION = "binary_classification"
    REGRESSION = "regression"


@dataclass
class SupervisionModalityConfig(Config):
    """Configuration for supervising a single modality.

    Args:
        task_type: The type of supervision task.
        num_output_channels: For classification: number of classes.
            For binary_classification: number of bands (each gets BCE).
            For regression: number of output channels (typically 1).
        weight: Loss weight for this modality.
        class_values: For classification only: list of normalized pixel values
            that map to class indices 0..N-1. Used to convert normalized targets
            to integer class labels. They must be the class codes normalized the
            way the dataset normalizes the modality (see
            ``olmoearth_pretrain.data.normalize.normalize_class_codes``).
        norm_pix_loss: For regression only. If True, apply MAE-style per-patch
            normalization to the target before computing MSE (mean/var pooled
            over the (max_patch_size*max_patch_size*C) values in each patch).
        pos_weight: For binary_classification only. If True, compute per-channel
            positive frequency from the batch's valid pixels and pass
            pos_weight = (1 - p) / p to BCE. Shifts the loss-minimizing constant
            solution off the class prior so the model has to learn spatial
            structure rather than predict-prior.
        regression_loss_type: For regression only. "mse" (default) uses
            F.mse_loss; "l1" uses F.l1_loss. L1 is more robust to long-tail
            targets like SRTM/canopy where MSE overweights extreme outliers.
            Matches AlphaEarth's choice (Table S2 of arXiv:2507.22291) of L1
            across all continuous reconstruction targets.
        mask_negatives: If True, negative targets are ignored like MISSING_VALUE. For
            non-negative targets whose unlabelled pixels carry a negative fill value
            (e.g. BlueTopo depth when it is also a decode target). Binary
            classification always ignores negative values, per band.
        class_match_tolerance: For classification only. If set, a pixel whose
            normalized value is farther than this from every entry of
            ``class_values`` is treated as invalid (excluded from the loss) instead
            of being assigned the nearest class. Use it so a nodata code that is not
            in ``class_values`` (e.g. WorldCover 0) is ignored rather than learned
            as a real class. None (default) keeps nearest-value matching for every
            pixel.
        class_weights: For classification only. If set (one per class, in
            ``class_values`` order), each valid pixel's cross-entropy is multiplied by
            its class's weight and the loss stays a sum over the valid pixels divided
            by their count, so weights with mean 1 over the training pixels keep the
            loss scale (e.g. class-balanced weights, inverse training frequency to a
            power: :func:`class_balance_weights`). The unweighted loss is then also
            reported as ``<modality>_unweighted``. None (default): every pixel 1.
    """

    task_type: str  # stored as str for OmegaConf compat; coerced to SupervisionTaskType in __post_init__
    num_output_channels: int
    weight: float = 1.0
    class_values: list[float] | None = None
    norm_pix_loss: bool = False
    pos_weight: bool = False
    regression_loss_type: str = "mse"
    mask_negatives: bool = False
    class_match_tolerance: float | None = None
    class_weights: list[float] | None = None

    def __post_init__(self) -> None:
        """Validate and coerce task_type."""
        if isinstance(self.task_type, str):
            self.task_type = SupervisionTaskType(self.task_type)
        if (
            self.task_type == SupervisionTaskType.CLASSIFICATION
            and self.class_values is None
        ):
            raise ValueError("class_values must be provided for classification tasks")
        if self.class_weights is not None:
            if self.task_type != SupervisionTaskType.CLASSIFICATION:
                raise ValueError("class_weights are for classification tasks only")
            if len(self.class_weights) != self.num_output_channels:
                raise ValueError(
                    f"class_weights has {len(self.class_weights)} entries, the head "
                    f"{self.num_output_channels} classes"
                )
        if self.regression_loss_type not in ("mse", "l1"):
            raise ValueError(
                f"regression_loss_type must be 'mse' or 'l1', got "
                f"{self.regression_loss_type!r}"
            )


@dataclass
class SupervisionHeadConfig(Config):
    """Configuration for the supervision head.

    Args:
        modality_configs: Mapping from modality name to its supervision config.
    """

    modality_configs: dict[str, SupervisionModalityConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Coerce raw dicts in modality_configs to SupervisionModalityConfig instances."""
        self.modality_configs = {
            name: SupervisionModalityConfig(**cfg) if isinstance(cfg, dict) else cfg
            for name, cfg in self.modality_configs.items()
        }

    def build(self, embedding_dim: int, max_patch_size: int) -> SupervisionHead:
        """Build the supervision head.

        Args:
            embedding_dim: Width of the location-token grid the heads read (the bottleneck's
                location-token dim, resolved by LatentMIMConfig).
            max_patch_size: Maximum patch size; each location token predicts a
                max_patch_size x max_patch_size sub-patch grid.
        """
        return SupervisionHead(
            modality_configs=self.modality_configs,
            embedding_dim=embedding_dim,
            max_patch_size=max_patch_size,
        )


class SupervisionHead(nn.Module):
    """Per-modality linear heads on the encoder location-token grid.

    Forward path (per supervised spatial modality):
      1. Read the shared location-token grid ``[B, n_h, n_w, D]``.
      2. Linear head predicting max_patch_size^2 * C values per cell.
      3. Unfold to ``[B, n_h * max_ps, n_w * max_ps, 1, C]``.
      4. Bilinearly resize to the target's pixel resolution.

    Non-spatial modalities read the mean-location-token grid and predict ``[B, C]``.
    """

    def __init__(
        self,
        modality_configs: dict[str, SupervisionModalityConfig],
        embedding_dim: int,
        max_patch_size: int,
    ) -> None:
        """Initialize the supervision head."""
        super().__init__()
        self.modality_configs = modality_configs
        self.max_patch_size = max_patch_size
        self._non_spatial_modalities: set[str] = set()
        self.heads = nn.ModuleDict()
        for name, cfg in modality_configs.items():
            modality_spec = Modality.get(name)
            if modality_spec.is_spatial:
                # The max_patch_size^2 unfold predates location-token supervision (each decoder
                # token was one real patch of up to max_patch_size px). The location tokens are
                # a coarse grid and the output is interpolated to the target
                # resolution regardless, so the factor is not strictly needed; it is kept
                # because the shipped checkpoints were trained with these head shapes.
                out_dim = cfg.num_output_channels * max_patch_size * max_patch_size
            else:
                out_dim = cfg.num_output_channels
                self._non_spatial_modalities.add(name)
            self.heads[name] = nn.Linear(embedding_dim, out_dim)

        for name, cfg in modality_configs.items():
            if cfg.class_values is not None:
                self.register_buffer(
                    f"_class_values_{name}",
                    torch.tensor(cfg.class_values, dtype=torch.float32),
                )
            if cfg.class_weights is not None:
                # Not persistent: the weights live in the config, and checkpoints keep
                # the same keys with or without them.
                self.register_buffer(
                    f"_class_weights_{name}",
                    torch.tensor(cfg.class_weights, dtype=torch.float32),
                    persistent=False,
                )
        # Training speed-up (set by the train module; no parameters change): predict
        # straight at the target resolution, see _direct_prediction. The per-axis
        # bilinear block weights are non-persistent buffers, so they move with the
        # module and no host-to-device copy happens in a (CUDA-graph captured) step.
        self.direct_resolution = False
        for q in range(1, max_patch_size + 1):
            block = self._block_weights(q)
            if block is not None:
                self.register_buffer(
                    f"_bilinear_block_{q}", block.to(torch.float32), persistent=False
                )

    @staticmethod
    def bilinear_weights(out_size: int, in_size: int) -> Tensor:
        """``[out_size, in_size]`` weights of ``F.interpolate(mode="bilinear")`` on one axis.

        ``align_corners=False``: output ``i`` reads source ``(i + 0.5) * in / out - 0.5``
        (clamped at 0), split between its two neighbours, the second clamped to the edge.
        """
        scale = in_size / out_size
        weights = torch.zeros(out_size, in_size, dtype=torch.float64)
        for i in range(out_size):
            src = max((i + 0.5) * scale - 0.5, 0.0)
            lo = min(int(src), in_size - 1)
            hi = min(lo + 1, in_size - 1)
            lam = src - lo
            weights[i, lo] += 1.0 - lam
            weights[i, hi] += lam
        return weights

    def _direct_prediction(
        self, name: str, location_tokens: Tensor, target_hw: tuple[int, int]
    ) -> Tensor | None:
        """The head's interpolated prediction, computed at the target resolution directly.

        The head predicts ``max_patch_size^2`` sub-pixels per location token and the
        output is bilinearly resized to the target. When every target pixel's bilinear
        read stays inside its own location token's sub-pixel block (an integer number
        ``q <= max_patch_size`` of target pixels per token, true for every lean bucket),
        the resize is a fixed linear map of each token's sub-pixels, and since the head
        is linear the two fold into one ``Linear(D, q^2 C)`` whose weights are the
        bilinear combinations of the head's rows: the same function (rounding aside)
        without the ``(max_patch_size / q)^2``-times larger intermediate. Returns None
        when the shapes do not allow it (the caller then takes the usual path).
        """
        n_h, n_w = location_tokens.shape[1:3]
        target_h, target_w = target_hw
        mps = self.max_patch_size
        if target_h % n_h or target_w % n_w:
            return None
        q_h, q_w = target_h // n_h, target_w // n_w
        if q_h > mps or q_w > mps:
            return None
        a_h = getattr(self, f"_bilinear_block_{q_h}", None)
        a_w = getattr(self, f"_bilinear_block_{q_w}", None)
        if a_h is None or a_w is None:
            return None
        head = self.heads[name]
        channels = self.modality_configs[name].num_output_channels
        weight = head.weight.view(channels, mps, mps, -1)
        a_h = a_h.to(weight.dtype)
        a_w = a_w.to(weight.dtype)
        weight = torch.einsum("ai,bj,cijd->abcd", a_h, a_w, weight)
        bias = torch.einsum(
            "ai,bj,cij->abc", a_h, a_w, head.bias.view(channels, mps, mps)
        )
        out = F.linear(
            location_tokens.unsqueeze(3),
            weight.reshape(q_h * q_w * channels, -1),
            bias.reshape(-1),
        )
        return rearrange(
            out,
            "b ph pw t (i j c) -> b (ph i) (pw j) t c",
            i=q_h,
            j=q_w,
            c=channels,
        )

    @torch.compiler.disable
    def _forward_direct(
        self, location_tokens: Tensor, batch: MaskedOlmoEarthSample
    ) -> dict[str, Tensor]:
        """:meth:`forward` with ``direct_resolution``, run eagerly.

        Outside torch.compile: the folded weights depend on the integer number of target
        pixels per token, which a compiled graph would specialize (one recompile per
        location-query size).
        """
        predictions: dict[str, Tensor] = {}
        for name, head in self.heads.items():
            if name in self._non_spatial_modalities:
                predictions[name] = head(location_tokens.mean(dim=(1, 2)))
                continue
            raw_target = getattr(batch, name, None)
            direct = None
            if raw_target is not None:
                direct = self._direct_prediction(
                    name,
                    location_tokens,
                    (int(raw_target.shape[1]), int(raw_target.shape[2])),
                )
            if direct is None:
                channels = self.modality_configs[name].num_output_channels
                mps = self.max_patch_size
                output = rearrange(
                    head(location_tokens.unsqueeze(3)),
                    "b ph pw t (c i j) -> b (ph i) (pw j) t c",
                    c=channels,
                    i=mps,
                    j=mps,
                )
                direct = self._maybe_interpolate_to_target(output, raw_target)
            predictions[name] = direct
        return predictions

    def _block_weights(self, q: int) -> Tensor | None:
        """``[q, mps]``: one token's bilinear read of its own ``mps`` sub-pixels.

        Built from the whole-axis weights of two tokens; None if any target pixel would
        read a neighbouring token's sub-pixel.
        """
        mps = self.max_patch_size
        if q == mps:
            return torch.eye(mps, dtype=torch.float64)
        full = self.bilinear_weights(2 * q, 2 * mps)
        first, second = full[:q], full[q:]
        if first[:, mps:].abs().max() > 0 or second[:, :mps].abs().max() > 0:
            return None
        if not torch.allclose(first[:, :mps], second[:, mps:], rtol=0, atol=1e-9):
            return None
        return first[:, :mps]

    def get_class_values(self, name: str) -> Tensor:
        """Retrieve the cached class_values buffer for a modality."""
        return getattr(self, f"_class_values_{name}")

    def get_class_weights(self, name: str) -> Tensor | None:
        """The per-class loss weights of a modality (None: unweighted)."""
        return getattr(self, f"_class_weights_{name}", None)

    @staticmethod
    def _maybe_interpolate_to_target(
        output: Tensor, raw_target: Tensor | None
    ) -> Tensor:
        """Bilinearly resize ``[B, H, W, T, C]`` predictions to the target's (H, W)."""
        if raw_target is None:
            return output
        target_h, target_w = raw_target.shape[1], raw_target.shape[2]
        if output.shape[1] == target_h and output.shape[2] == target_w:
            return output
        orig_dtype = output.dtype
        b, h, w, t, c = output.shape
        output = rearrange(output, "b h w t c -> (b t) c h w")
        output = F.interpolate(
            output.float(),
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        ).to(orig_dtype)
        return rearrange(output, "(b t) c h w -> b h w t c", b=b, t=t)

    def forward(
        self, location_tokens: Tensor, batch: MaskedOlmoEarthSample
    ) -> dict[str, Tensor]:
        """Produce per-supervised-modality predictions at pixel resolution.

        Every head runs on every call (FSDP needs each parameter touched on every
        rank), whether or not the batch carries that modality's target.

        Args:
            location_tokens: The encoder location-token grid ``[B, n_h, n_w, pooler_dim]``.
            batch: The original batch (used to determine target spatial dims).

        Returns:
            Dictionary mapping supervised modality name to predictions: ``[B, H, W,
            1, C]`` for spatial modalities, ``[B, C]`` for non-spatial ones.
        """
        if self.direct_resolution:
            return self._forward_direct(location_tokens, batch)
        mps = self.max_patch_size
        predictions: dict[str, Tensor] = {}
        for sup_name, head in self.heads.items():
            if sup_name in self._non_spatial_modalities:
                output = head(location_tokens.mean(dim=(1, 2)))  # [B, C]
            else:
                num_channels = self.modality_configs[sup_name].num_output_channels
                raw = head(location_tokens.unsqueeze(3))  # [B, n_h, n_w, 1, mps^2 * C]
                output = rearrange(
                    raw,
                    "b ph pw t (c i j) -> b (ph i) (pw j) t c",
                    c=num_channels,
                    i=mps,
                    j=mps,
                )  # [B, n_h*mps, n_w*mps, 1, C]

                output = self._maybe_interpolate_to_target(
                    output, getattr(batch, sup_name, None)
                )

            predictions[sup_name] = output

        return predictions


# ---------------------------------------------------------------------------
# Loss computation
# ---------------------------------------------------------------------------


def _compute_per_modality_losses(
    predictions: dict[str, Tensor],
    batch: MaskedOlmoEarthSample,
    supervision_head: SupervisionHead,
    unweighted: dict[str, Tensor] | None = None,
) -> dict[str, Tensor]:
    """Compute per-modality supervision losses (non-detached, unweighted).

    Returns a dict of raw loss values suitable for external weighting.
    Each loss is a mean over the valid pixels; a modality whose target is absent
    or entirely missing-valued contributes a zero loss that still depends on
    ``pred`` so that FSDP sees gradients for all parameters. A classification head
    with ``class_weights`` returns its class-weighted loss; with ``unweighted`` given,
    its plain mean cross-entropy is stored there (detached), keyed by modality.
    """
    modality_configs = supervision_head.modality_configs
    first_pred = next(iter(predictions.values()))
    dtype = first_pred.dtype
    per_modality_losses: dict[str, Tensor] = {}

    for name, pred in predictions.items():
        cfg = modality_configs[name]
        raw_target = getattr(batch, name, None)

        if raw_target is None:
            per_modality_losses[name] = (0 * pred.sum()).to(dtype)
            continue

        if cfg.task_type == SupervisionTaskType.BINARY_CLASSIFICATION:
            # Each band of a multi-band binary target can be missing on its own
            # (e.g. WorldCereal crop-type products with no data at a pixel).
            valid_mask = _build_band_valid_mask(raw_target)
        else:
            valid_mask = _build_valid_mask(raw_target, cfg.mask_negatives)

        if cfg.task_type == SupervisionTaskType.CLASSIFICATION:
            class_values = supervision_head.get_class_values(name)
            loss, plain = _classification_loss_and_unweighted(
                pred,
                raw_target,
                valid_mask,
                class_values,
                class_match_tolerance=cfg.class_match_tolerance,
                class_weights=supervision_head.get_class_weights(name),
            )
            if plain is not None and unweighted is not None:
                unweighted[name] = plain
        elif cfg.task_type == SupervisionTaskType.BINARY_CLASSIFICATION:
            loss = _binary_classification_loss(
                pred, raw_target, valid_mask, pos_weight=cfg.pos_weight
            )
        elif cfg.task_type == SupervisionTaskType.REGRESSION:
            loss = _regression_loss(
                pred,
                raw_target,
                valid_mask,
                norm_pix_loss=cfg.norm_pix_loss,
                max_patch_size=supervision_head.max_patch_size,
                regression_loss_type=cfg.regression_loss_type,
            )
        else:
            raise ValueError(f"Unknown task type: {cfg.task_type}")

        per_modality_losses[name] = loss

    return per_modality_losses


def compute_supervision_loss(
    predictions: dict[str, Tensor],
    batch: MaskedOlmoEarthSample,
    supervision_head: SupervisionHead,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute the combined supervision loss across all supervised modalities.

    Args:
        predictions: Per-modality predictions from SupervisionHead.forward.
        batch: The original batch containing raw pixel targets.
        supervision_head: The supervision head (used for configs and cached buffers).

    Returns:
        total_loss: Weighted sum of per-modality losses.
        per_modality_losses: Dict of unweighted per-modality loss values (detached).
    """
    unweighted: dict[str, Tensor] = {}
    raw_losses = _compute_per_modality_losses(
        predictions, batch, supervision_head, unweighted
    )
    modality_configs = supervision_head.modality_configs
    first_pred = next(iter(predictions.values()))
    device = first_pred.device
    dtype = first_pred.dtype
    total_loss = torch.zeros([], device=device, dtype=dtype)
    per_modality_losses: dict[str, Tensor] = {}

    for name, loss in raw_losses.items():
        per_modality_losses[name] = loss.detach()
        total_loss = total_loss + modality_configs[name].weight * loss
    # Class-weighted heads: also their plain cross-entropy, comparable across runs.
    for name, loss in unweighted.items():
        per_modality_losses[f"{name}_unweighted"] = loss

    return total_loss, per_modality_losses


def _build_band_valid_mask(raw_target: Tensor) -> Tensor:
    """Bool mask that is True where each band holds a usable target [B, H, W, T, C].

    For binary targets, MISSING_VALUE and any other negative value (e.g. WorldCereal
    nodata, WORLDCEREAL_NODATA / 100 after normalization) are invalid in their band only.
    A BCE target must lie in [0, 1], so a negative value is never a label, whatever
    mask_negatives says.
    """
    return (raw_target != MISSING_VALUE) & (raw_target >= 0)


def _build_valid_mask(raw_target: Tensor, mask_negatives: bool = False) -> Tensor:
    """Bool mask that is True where all bands are non-missing [B, H, W]."""
    if mask_negatives:
        return (raw_target >= 0).all(dim=-1)
    return (raw_target != MISSING_VALUE).all(dim=-1)


def _masked_mean(values: Tensor, valid: Tensor) -> Tensor:
    """Mean of ``values`` where ``valid`` is True; 0 when nothing is valid."""
    return values.where(valid, 0.0).sum() / valid.sum().clamp(min=1)


def class_balance_weights(
    class_counts: list[float] | np.ndarray, power: float, cap: float | None = None
) -> list[float]:
    """Class-balanced loss weights: inverse training frequency to ``power``, mean 1.

    ``w_c = f_c^-power`` with ``f_c`` the class's share of the training pixels, scaled
    so the mean weight over the training pixels, ``sum_c f_c w_c``, is 1 (a weighted
    loss keeps its scale in expectation); a class with no training pixel gets the
    largest weight of the others. ``cap``: no weight above ``cap`` (in units of that
    mean): the weights are clipped and the others rescaled until both hold (water
    filling), so the largest weight is the cap when it binds. ``power`` 0 gives every
    class 1.
    """
    counts = np.asarray(class_counts, dtype=np.float64)
    if counts.ndim != 1 or (counts < 0).any() or counts.sum() <= 0:
        raise ValueError("class_counts must be non-negative with a positive sum")
    if power < 0:
        raise ValueError(f"power must be >= 0, got {power}")
    if cap is not None and cap < 1:
        raise ValueError(f"cap must be >= 1 (the mean weight), got {cap}")
    freq = counts / counts.sum()
    seen = freq > 0
    weights = np.zeros_like(freq)
    weights[seen] = freq[seen] ** -power
    weights[~seen] = weights[seen].max()
    weights /= (freq * weights).sum()
    if cap is not None:
        # Clip at the cap and rescale the others so the mean stays 1, until none is
        # above the cap (each round caps at least one more class, so it ends).
        for _ in range(len(weights) + 1):
            capped = weights >= cap
            free_mass = 1.0 - cap * freq[capped].sum()
            rest = (freq * weights)[~capped].sum()
            if free_mass <= 0 or rest <= 0:
                # Everything is capped: the cap is the mean, every class 1.
                weights = np.ones_like(weights)
                break
            weights = np.where(capped, cap, weights * free_mass / rest)
            if (weights <= cap * (1 + 1e-12)).all():
                break
        weights = np.minimum(weights, cap)
    return [float(w) for w in weights]


def _classification_loss(
    pred: Tensor,
    raw_target: Tensor,
    valid_mask: Tensor,
    class_values: Tensor,
    class_match_tolerance: float | None = None,
    class_weights: Tensor | None = None,
) -> Tensor:
    """Cross-entropy loss for single-band categorical modalities.

    Converts normalized float targets to integer class indices using
    class_values as the lookup table (nearest-value matching). With
    ``class_match_tolerance``, pixels farther than that from every class value
    are dropped from the loss. With ``class_weights`` (one per class), each pixel's
    cross-entropy is multiplied by its class's weight, still divided by the number of
    valid pixels.
    """
    return _classification_loss_and_unweighted(
        pred,
        raw_target,
        valid_mask,
        class_values,
        class_match_tolerance=class_match_tolerance,
        class_weights=class_weights,
    )[0]


def _classification_loss_and_unweighted(
    pred: Tensor,
    raw_target: Tensor,
    valid_mask: Tensor,
    class_values: Tensor,
    class_match_tolerance: float | None = None,
    class_weights: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """:func:`_classification_loss`, plus the unweighted loss when class-weighted.

    The second value is the plain mean cross-entropy (detached) when
    ``class_weights`` is given, else None.
    """
    class_values = class_values.to(dtype=raw_target.dtype)
    # raw_target: [B, H, W, 1] -> [B, H, W]
    target_vals = raw_target[..., 0]
    distances = (target_vals.unsqueeze(-1) - class_values).abs()
    target_indices = distances.argmin(dim=-1)  # [B, H, W]
    if class_match_tolerance is not None:
        min_distances = distances.min(dim=-1).values
        # No early return when no pixel is left: _masked_mean gives 0 then, and a
        # branch on valid_mask.any() would sync with the host every step (and break
        # the graph under compile_model_forward).
        valid_mask = valid_mask & (min_distances <= class_match_tolerance)

    loss = F.cross_entropy(
        pred.flatten(0, -2).float(), target_indices.flatten(), reduction="none"
    )
    valid = valid_mask.flatten()
    if class_weights is None:
        return _masked_mean(loss, valid).to(pred.dtype), None
    weighted = loss * class_weights.to(loss.dtype)[target_indices.flatten()]
    unweighted = _masked_mean(loss.detach(), valid).to(pred.dtype)
    return _masked_mean(weighted, valid).to(pred.dtype), unweighted


def _binary_classification_loss(
    pred: Tensor,
    raw_target: Tensor,
    valid_mask: Tensor,
    pos_weight: bool = False,
) -> Tensor:
    """BCE loss for multi-band binary modalities (e.g., OSM raster, WorldCereal).

    valid_mask is either per pixel ([B, H, W, T], shared by every band) or per band
    ([B, H, W, T, C]); a band that is invalid at a pixel is left out of the loss and of
    that band's positive rate.

    If pos_weight is True, computes per-channel positive frequency over this
    batch's valid pixels and applies pos_weight = (1 - p) / p in BCE. The
    loss-minimizing constant solution moves from sigmoid(z) = p (loss = entropy
    of prior) to sigmoid(z) = 0.5 (loss = log(2)), so the model can't get away
    with predict-prior collapse.
    """
    # pred, raw_target: [B, H, W, T, C]; valid_mask: [B, H, W, T] or [B, H, W, T, C]
    if valid_mask.dim() == pred.dim():
        valid_expanded = valid_mask
    else:
        valid_expanded = valid_mask.unsqueeze(-1).expand_as(pred)

    pos_weight_tensor = None
    if pos_weight:
        # Per-channel positive rate from each channel's valid pixels in the batch.
        valid_f = valid_expanded.float()  # [B, H, W, T, C]
        valid_count_per_ch = valid_f.sum(dim=(0, 1, 2, 3)).clamp(min=1.0)  # [C]
        # Invalid entries can hold MISSING_VALUE or a negative fill: zero them first.
        target_f = torch.where(
            valid_expanded,
            raw_target.float(),
            torch.zeros_like(raw_target, dtype=torch.float32),
        )
        pos_count_per_ch = target_f.sum(dim=(0, 1, 2, 3))  # [C]
        p_pos = (pos_count_per_ch / valid_count_per_ch).clamp(min=1e-3, max=1.0 - 1e-3)
        pos_weight_tensor = (1.0 - p_pos) / p_pos  # [C], broadcasts on last dim

    elementwise_loss = F.binary_cross_entropy_with_logits(
        pred.float(),
        raw_target.float(),
        pos_weight=pos_weight_tensor,
        reduction="none",
    )  # [B, H, W, T, C]
    return _masked_mean(elementwise_loss, valid_expanded).to(pred.dtype)


def _regression_loss(
    pred: Tensor,
    raw_target: Tensor,
    valid_mask: Tensor,
    norm_pix_loss: bool = False,
    max_patch_size: int = 1,
    regression_loss_type: str = "mse",
) -> Tensor:
    """Regression loss for continuous modalities.

    regression_loss_type selects MSE (default) or L1. L1 is more robust to
    long-tail targets — matches AlphaEarth's choice across all continuous
    reconstruction targets in arXiv:2507.22291 Table S2.

    If norm_pix_loss is True, apply MAE-style per-patch normalization to the
    target before computing the loss. The image is grouped into
    max_patch_size x max_patch_size patches at target resolution; for each
    patch, mean and variance are pooled over the (max_patch_size^2 * C) values
    (across valid pixels only) and used to normalize that patch's target.
    """
    if not norm_pix_loss:
        valid_expanded = valid_mask.unsqueeze(-1).expand_as(pred)
        diff = pred.float() - raw_target.float()
        elementwise = diff.abs() if regression_loss_type == "l1" else diff * diff
        return _masked_mean(elementwise, valid_expanded).to(pred.dtype)

    b, h, w, t, c = pred.shape
    mps = max_patch_size
    if h % mps != 0 or w % mps != 0:
        raise ValueError(
            f"norm_pix_loss requires target H, W ({h}, {w}) divisible by "
            f"max_patch_size ({mps})"
        )

    pred_p = rearrange(pred, "b (ph i) (pw j) t c -> b ph pw t (i j c)", i=mps, j=mps)
    target_p = rearrange(
        raw_target, "b (ph i) (pw j) t c -> b ph pw t (i j c)", i=mps, j=mps
    )
    # Lift the spatial valid mask to per-(pixel, channel) and broadcast over T.
    valid_p = rearrange(valid_mask, "b (ph i) (pw j) -> b ph pw (i j)", i=mps, j=mps)
    valid_p_c = valid_p.unsqueeze(-1).expand(-1, -1, -1, -1, c)
    valid_p_c = rearrange(valid_p_c, "b ph pw n c -> b ph pw (n c)").unsqueeze(3)

    target_p_f = target_p.float()
    n_valid = valid_p_c.sum(dim=-1, keepdim=True).clamp(min=1).to(target_p_f.dtype)
    target_p_zeroed = target_p_f.masked_fill(~valid_p_c, 0.0)
    mean = target_p_zeroed.sum(dim=-1, keepdim=True) / n_valid
    diff = (target_p_f - mean).masked_fill(~valid_p_c, 0.0)
    var = (diff * diff).sum(dim=-1, keepdim=True) / n_valid
    target_normalized = (target_p_f - mean) / (var + 1e-6).sqrt()

    valid_full = valid_p_c.expand_as(pred_p)
    diff = pred_p.float() - target_normalized
    elementwise = diff.abs() if regression_loss_type == "l1" else diff * diff
    return _masked_mean(elementwise, valid_full).to(pred.dtype)
