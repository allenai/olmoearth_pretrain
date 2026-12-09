"""Per-pixel open-set supervision head on the location-token grid (ft_eff run O).

The open-set label bank (``open_set`` / ``open_set_regression`` H5 layers, see
``data/open_set_segmentation_data``) carries per-pixel labels from ~190 public
datasets, 3871 dataset-local classes in total. This head supervises the same
location-token grid M's :class:`~olmoearth_pretrain.nn.supervision_head.SupervisionHead`
reads, at the drawn location-query patch size, with per-pixel embeddings instead of the
majority-voted register cells of the earlier open-set probe:

1. Every location token predicts a ``k x k`` block of ``E``-dim pixel embeddings
   (``k`` = target pixels per token side). The predictor is one Linear predicting
   ``max_ps x max_ps x E`` values per token, resized to ``k x k`` inside the token's
   cell; this is the per-cell path of ``SupervisionHead._predict_at_target`` (exactly
   equal when ``k`` divides ``max_ps``; otherwise the cell's own sub-cells are
   bilinearly sampled with edge clamping, never reading a neighbouring token).
2. Dataset-local class ids map to canonical classes (``global_to_canonical``, -1 =
   removed: residual classes such as background / other / non-crop, whose pixels are
   unlabeled). Up to ``max_pixels_per_sample`` labeled pixels per sample are drawn
   without replacement, weighted by 1 / (pixels of that class in the sample), so
   samples are roughly class-balanced.
3. One shared class matrix (``E x num_canonical``) scores only the drawn pixels.
   The softmax runs over all canonical classes except the target's exclusions
   (classes that may overlap the target, masked to -inf), in fp32.
4. Cross-entropy is averaged per sample, then across labeled samples; the regression
   layer adds a per-dataset MSE against the value mapped to [0, 1] (same per-sample
   averaging). Change samples whose pre or post side the encoder never saw are not
   supervised (as in the earlier probe).

The head is training-only: the FT harness rebuilds the model from ``config.json`` with
unknown fields stripped, so an O checkpoint loads without it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.change_boundary import (
    has_change_boundary,
    timestep_is_post,
)
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskValue
from olmoearth_pretrain.nn.supervision_head import SupervisionHead

logger = logging.getLogger(__name__)

# ``extra_metrics`` key carrying ``(loss, metrics)`` from ``LatentMIM.forward`` to the
# train module, which pops it (not a metric).
OPEN_SET_LOSS_KEY = "_open_set_loss"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASS_MAPPING = "data/open_set_segmentation_data/class_mapping.json"

# Regression layer sentinels (open_set_segmentation_data.pretrain_constants).
REGRESSION_VALUE_MIN_OUT = 1
REGRESSION_VALUE_MAX_OUT = 65535

# Placeholder canonical mapping only (smoke tests before the curated files exist):
# class names treated as residual classes and removed.
_RESIDUAL_NAMES = {
    "background",
    "other",
    "others",
    "unknown",
    "none",
    "nodata",
    "no data",
    "unlabeled",
    "unlabelled",
    "clutter",
    "void",
}
_RESIDUAL_PREFIX = re.compile(r"^(non|not|no)[ _-]")


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _load_json(path: str, expected_sha256: str | None) -> Any:
    raw = _resolve(path).read_bytes()
    if expected_sha256 is not None:
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected_sha256:
            raise ValueError(
                f"{path}: sha256 {digest} != expected {expected_sha256}; the label "
                "files changed since this config was written"
            )
    return json.loads(raw)


def is_residual_class_name(name: str) -> bool:
    """Placeholder rule: background / other / non-X style class names."""
    n = name.strip().lower()
    return n in _RESIDUAL_NAMES or bool(_RESIDUAL_PREFIX.match(n))


def placeholder_canonical_mapping(
    class_mapping: dict,
) -> tuple[Tensor, Tensor]:
    """Identity over non-residual classes; exclusions emulate the group-local softmax.

    Returns ``global_to_canonical`` ``[num_global]`` (-1 = removed) and the allowed
    matrix ``[C, C]`` (True where class j competes with target class i: same
    training group, the old per-dataset softmax).
    """
    open_set = class_mapping["open_set"]
    num_global = int(open_set["num_classes"])
    group_of = torch.full((num_global,), -1, dtype=torch.long)
    keep = torch.zeros(num_global, dtype=torch.bool)
    for group_idx, td in enumerate(open_set["training_datasets"]):
        for gid in td["global_ids"]:
            group_of[int(gid)] = group_idx
    for c in open_set["classes"]:
        keep[int(c["global_id"])] = not is_residual_class_name(str(c["name"]))
    g2c = torch.full((num_global,), -1, dtype=torch.long)
    g2c[keep] = torch.arange(int(keep.sum()))
    groups = group_of[keep]
    allowed = groups.unsqueeze(0) == groups.unsqueeze(1)
    return g2c, allowed


def curated_canonical_mapping(
    canonical_classes: dict, exclusions: dict, num_global: int
) -> tuple[Tensor, Tensor]:
    """``global_to_canonical`` and the allowed matrix from the curated label files."""
    g2c = torch.tensor(canonical_classes["global_to_canonical"], dtype=torch.long)
    if len(g2c) != num_global:
        raise ValueError(f"global_to_canonical has {len(g2c)} ids, want {num_global}")
    num_canonical = len(canonical_classes["classes"])
    if int(g2c.max()) >= num_canonical or int(g2c.min()) < -1:
        raise ValueError("global_to_canonical ids out of range")
    allowed = torch.ones(num_canonical, num_canonical, dtype=torch.bool)
    for target, excluded in exclusions["exclusions"].items():
        if excluded:
            allowed[int(target), torch.tensor([int(e) for e in excluded])] = False
    allowed.fill_diagonal_(True)
    return g2c, allowed


@dataclass
class OpenSetPixelHeadConfig(Config):
    """Configuration for :class:`OpenSetPixelHead`.

    Args:
        pixel_embedding_dim: ``E``, the per-pixel embedding width.
        max_pixels_per_sample: Labeled pixels scored per sample (class / regression
            each), drawn class-balanced without replacement.
        loss_weight: Weight on ``seg_loss_weight * CE + reg_loss_weight * MSE`` in
            the total loss.
        class_mapping_path: The label bank's ``class_mapping.json`` (repo-relative or
            absolute).
        canonical_classes_path / exclusions_path: The curated canonical classes and
            exclusions (both or neither). None = the placeholder mapping (identity
            over non-residual classes, group-local exclusions; for smoke tests).
        *_sha256: Expected sha256 of each file (checked at build).
    """

    pixel_embedding_dim: int = 256
    max_pixels_per_sample: int = 256
    loss_weight: float = 0.1
    seg_loss_weight: float = 1.0
    reg_loss_weight: float = 1.0
    class_mapping_path: str = DEFAULT_CLASS_MAPPING
    class_mapping_sha256: str | None = None
    canonical_classes_path: str | None = None
    canonical_classes_sha256: str | None = None
    exclusions_path: str | None = None
    exclusions_sha256: str | None = None

    def validate(self) -> None:
        """Both curated files or neither."""
        if (self.canonical_classes_path is None) != (self.exclusions_path is None):
            raise ValueError("set canonical_classes_path and exclusions_path together")

    def build(self, embedding_dim: int, max_patch_size: int) -> OpenSetPixelHead:
        """Build the head on a ``embedding_dim``-wide location-token grid."""
        self.validate()
        class_mapping = _load_json(self.class_mapping_path, self.class_mapping_sha256)
        if self.canonical_classes_path is None:
            logger.warning("open-set head: PLACEHOLDER canonical mapping (smoke only)")
            g2c, allowed = placeholder_canonical_mapping(class_mapping)
        else:
            assert self.exclusions_path is not None
            g2c, allowed = curated_canonical_mapping(
                _load_json(self.canonical_classes_path, self.canonical_classes_sha256),
                _load_json(self.exclusions_path, self.exclusions_sha256),
                int(class_mapping["open_set"]["num_classes"]),
            )
        regression = class_mapping.get("open_set_regression", {}).get("datasets", [])
        return OpenSetPixelHead(
            embedding_dim=embedding_dim,
            max_patch_size=max_patch_size,
            pixel_embedding_dim=self.pixel_embedding_dim,
            global_to_canonical=g2c,
            allowed=allowed,
            valid_regression_datasets=_valid_regression_datasets(regression),
            max_pixels_per_sample=self.max_pixels_per_sample,
            loss_weight=self.loss_weight,
            seg_loss_weight=self.seg_loss_weight,
            reg_loss_weight=self.reg_loss_weight,
        )


def _valid_regression_datasets(datasets: list[dict]) -> Tensor:
    """Regression datasets with a usable frozen ``value_range`` (as the old probe)."""
    valid = []
    for d in datasets:
        r = d.get("value_range")
        valid.append(
            isinstance(r, list)
            and len(r) == 2
            and all(math.isfinite(float(v)) for v in r)
            and float(r[1]) > float(r[0])
        )
    return torch.tensor(valid, dtype=torch.bool)


def cell_interp_weights(k: int, mps: int, device: torch.device | None = None) -> Tensor:
    """``[k, mps]`` weights of a cell's k target pixels over its mps sub-cells.

    Bilinear (align_corners False) sampling at sub-cell position
    ``(j + 0.5) * mps / k - 0.5``, clamped to the cell. Equals
    ``SupervisionHead._subcell_average`` when k divides mps.
    """
    weights = torch.zeros(k, mps, device=device)
    for j in range(k):
        pos = min(max((j + 0.5) * mps / k - 0.5, 0.0), mps - 1.0)
        lo = int(math.floor(pos))
        hi = min(lo + 1, mps - 1)
        frac = pos - lo
        weights[j, lo] += 1.0 - frac
        weights[j, hi] += frac
    return weights


class OpenSetPixelHead(nn.Module):
    """Per-pixel embeddings + masked-softmax CE / MSE on the open-set labels."""

    def __init__(
        self,
        embedding_dim: int,
        max_patch_size: int,
        pixel_embedding_dim: int,
        global_to_canonical: Tensor,
        allowed: Tensor,
        valid_regression_datasets: Tensor,
        max_pixels_per_sample: int = 256,
        loss_weight: float = 0.1,
        seg_loss_weight: float = 1.0,
        reg_loss_weight: float = 1.0,
    ) -> None:
        """Initialize the head (see :class:`OpenSetPixelHeadConfig`)."""
        super().__init__()
        self.max_patch_size = max_patch_size
        self.pixel_embedding_dim = pixel_embedding_dim
        self.max_pixels_per_sample = max_pixels_per_sample
        self.loss_weight = loss_weight
        self.seg_loss_weight = seg_loss_weight
        self.reg_loss_weight = reg_loss_weight
        self.num_global = len(global_to_canonical)
        self.num_canonical = allowed.shape[0]
        self.num_reg_datasets = len(valid_regression_datasets)
        self.pixel_proj = nn.Linear(
            embedding_dim, max_patch_size * max_patch_size * pixel_embedding_dim
        )
        self.cls_head = nn.Linear(pixel_embedding_dim, self.num_canonical)
        self.reg_head = nn.Linear(pixel_embedding_dim, max(self.num_reg_datasets, 1))
        # Label-file derived lookups: rebuilt from the config, never checkpointed.
        self.register_buffer(
            "global_to_canonical", global_to_canonical, persistent=False
        )
        self.register_buffer("allowed", allowed, persistent=False)
        # (k_h, k_w, device, dtype) -> sub-cell mixing weights; constants, not state.
        self._mix_cache: dict[tuple, Tensor] = {}
        self.register_buffer(
            "valid_regression_datasets", valid_regression_datasets, persistent=False
        )
        logger.info(
            f"open-set head: {self.num_canonical} canonical classes "
            f"({int((global_to_canonical >= 0).sum())} / {self.num_global} global ids "
            f"kept), {int((~allowed).sum())} excluded pairs, "
            f"{int(valid_regression_datasets.sum())} regression datasets"
        )

    # ------------------------------------------------------------------
    # Per-pixel embeddings
    # ------------------------------------------------------------------
    def _cell_params(
        self, location_tokens: Tensor, k_h: int, k_w: int
    ) -> tuple[Tensor, Tensor | None]:
        """Per sub-pixel weights ``[k_h * k_w, E, D]`` and biases ``[k_h * k_w, E]``."""
        mps, e = self.max_patch_size, self.pixel_embedding_dim
        weight, bias = SupervisionHead._linear_params(self.pixel_proj, location_tokens)
        key = (k_h, k_w, location_tokens.device, weight.dtype)
        mix = self._mix_cache.get(key)
        if mix is None:
            device = location_tokens.device
            mix = torch.einsum(
                "yi,xj->yxij",
                cell_interp_weights(k_h, mps, device),
                cell_interp_weights(k_w, mps, device),
            ).to(weight.dtype)
            self._mix_cache[key] = mix
        # pixel_proj rows are ordered (i, j, e): sub-cell row, sub-cell col, channel.
        weight = torch.einsum(
            "yxij,ijed->yxed", mix, weight.view(mps, mps, e, -1)
        ).reshape(k_h * k_w, e, -1)
        if bias is not None:
            bias = torch.einsum("yxij,ije->yxe", mix, bias.view(mps, mps, e)).reshape(
                k_h * k_w, e
            )
        return weight, bias

    def pixel_embeddings(self, location_tokens: Tensor, k_h: int, k_w: int) -> Tensor:
        """``[B, n_h, n_w, D]`` tokens -> dense ``[B, n_h * k_h, n_w * k_w, E]`` embeddings."""
        weight, bias = self._cell_params(location_tokens, k_h, k_w)
        e = self.pixel_embedding_dim
        raw = F.linear(
            location_tokens,
            weight.flatten(0, 1),
            None if bias is None else bias.flatten(),
        )
        return rearrange(raw, "b ph pw (i j e) -> b (ph i) (pw j) e", i=k_h, j=k_w, e=e)

    def pixel_embeddings_at(
        self, location_tokens: Tensor, k_h: int, k_w: int, pix: Tensor
    ) -> Tensor:
        """Embeddings ``[L, P, E]`` of only the pixels ``pix`` (``[L, P]`` flat indices).

        Same values as gathering ``pixel_embeddings`` at ``pix``, without the dense
        ``[L, H, W, E]`` map: each pixel is its cell token times its sub-pixel's
        weights. Fixed shapes and no host sync: one matmul per sub-pixel position
        (``k_h * k_w``) over all drawn pixels, each pixel keeping its own position's.
        """
        d = location_tokens.shape[3]
        n_w = location_tokens.shape[2]
        weight, bias = self._cell_params(location_tokens, k_h, k_w)
        width = n_w * k_w
        y, x = pix // width, pix % width
        cell = (y // k_h) * n_w + x // k_w
        sub = ((y % k_h) * k_w + x % k_w).unsqueeze(-1)
        tokens = location_tokens.flatten(1, 2).gather(
            1, cell.unsqueeze(-1).expand(-1, -1, d)
        )
        out = F.linear(tokens, weight[0], None if bias is None else bias[0])
        for s in range(1, k_h * k_w):
            emb = F.linear(tokens, weight[s], None if bias is None else bias[s])
            out = torch.where(sub == s, emb, out)
        return out

    # ------------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------------
    def canonical_labels(self, open_set: Tensor) -> Tensor:
        """``[B, H, W, 1, 1]`` raw ids -> ``[B, H, W]`` canonical ids (-1 = none)."""
        ids = open_set[..., 0, 0].round().long()
        valid = (ids >= 0) & (ids < self.num_global)
        canon = self.global_to_canonical[ids.clamp(0, self.num_global - 1)]
        return torch.where(valid, canon, torch.full_like(canon, -1))

    def regression_labels(self, open_set_regression: Tensor) -> tuple[Tensor, Tensor]:
        """``[B, H, W, 1, 2]`` -> 0-based dataset idx (-1 = none) and value in [0, 1]."""
        reg = open_set_regression[..., 0, :]
        ds = reg[..., 0].round().long() - 1
        value = reg[..., 1].float()
        valid = (ds >= 0) & (ds < self.num_reg_datasets)
        if self.num_reg_datasets > 0:
            valid &= self.valid_regression_datasets[
                ds.clamp(0, self.num_reg_datasets - 1)
            ]
        valid &= value >= REGRESSION_VALUE_MIN_OUT
        target = (value - REGRESSION_VALUE_MIN_OUT) / (
            REGRESSION_VALUE_MAX_OUT - REGRESSION_VALUE_MIN_OUT
        )
        return torch.where(valid, ds, torch.full_like(ds, -1)), target

    def sample_pixels(
        self, labels: Tensor, num_labels: int | None
    ) -> tuple[Tensor, Tensor]:
        """Draw up to ``max_pixels_per_sample`` labeled pixels per sample.

        Args:
            labels: ``[L, N]`` per-pixel label ids, -1 = unlabeled.
            num_labels: Label ids are < num_labels; weight each pixel by 1 / (pixels
                of its label in the sample). None = uniform.

        Returns:
            ``[L, P]`` flat pixel indices and ``[L, P]`` validity (False = padding,
            for samples with fewer than P labeled pixels).
        """
        valid = labels >= 0
        p = min(self.max_pixels_per_sample, labels.shape[1])
        # Gumbel top-k: P draws without replacement with probability ~ weight.
        u = torch.rand(labels.shape, device=labels.device).clamp_(min=1e-12)
        keys = -torch.log(-torch.log(u))
        if num_labels is not None:
            safe = labels.clamp(min=0)
            counts = torch.zeros(labels.shape[0], num_labels, device=labels.device)
            counts.scatter_add_(1, safe, valid.float())
            keys = keys - torch.log(counts.gather(1, safe).clamp(min=1.0))
        keys = keys.masked_fill(~valid, float("-inf"))
        top, idx = keys.topk(p, dim=1)
        return idx, torch.isfinite(top)

    @staticmethod
    def _sample_mean(per_pixel: Tensor, keep: Tensor) -> tuple[Tensor, Tensor]:
        """Mean within each sample (``[L, P]``, masked by keep), then over samples."""
        count = keep.sum(1)
        labeled = count > 0
        per_sample = (per_pixel * keep).sum(1) / count.clamp(min=1)
        n = labeled.sum()
        return (per_sample * labeled).sum() / n.clamp(min=1), n

    @staticmethod
    def change_sample_valid(batch: Any) -> Tensor | None:
        """``[B]``: False for change samples whose pre or post side was never encoded."""
        boundary = getattr(batch, Modality.OPEN_SET_CHANGE_BOUNDARY.name, None)
        timestamps = getattr(batch, "timestamps", None)
        if boundary is None or timestamps is None:
            return None
        is_change = has_change_boundary(boundary).to(timestamps.device)
        visible_t = torch.zeros(
            timestamps.shape[:2], dtype=torch.bool, device=timestamps.device
        )
        for modality in batch.modalities:
            if not Modality.get(modality).is_spacetime_varying:
                continue
            mask = getattr(batch, batch.get_masked_modality_name(modality), None)
            if mask is None:
                continue
            visible_t |= (mask == MaskValue.ONLINE_ENCODER.value).any(dim=(1, 2, 4))
        is_post = timestep_is_post(timestamps, boundary)
        saw_pre = (visible_t & ~is_post).any(dim=1)
        saw_post = (visible_t & is_post).any(dim=1)
        return ~is_change | (saw_pre & saw_post)

    def zero_touch(self) -> Tensor:
        """``0 * sum(params)``: every rank gets a gradient for every head parameter."""
        return 0.0 * sum(p.sum() for p in self.parameters())

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self, location_tokens: Tensor, batch: Any
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Weighted open-set loss and detached metrics for one microbatch.

        Args:
            location_tokens: ``[B, n_h, n_w, D]`` encoder location-token grid.
            batch: The ``MaskedOlmoEarthSample`` (label layers + masks).
        """
        b, n_h, n_w, _ = location_tokens.shape
        device = location_tokens.device
        loss = self.zero_touch().float()
        metrics: dict[str, Tensor] = {}
        open_set = getattr(batch, Modality.OPEN_SET.name, None)
        open_set_reg = getattr(batch, Modality.OPEN_SET_REGRESSION.name, None)
        if open_set is None and open_set_reg is None:
            return loss, metrics
        ref = open_set if open_set is not None else open_set_reg
        h, w = ref.shape[1], ref.shape[2]
        if h % n_h or w % n_w:
            raise ValueError(
                f"open-set labels {h}x{w} are not a whole number of pixels per "
                f"location token ({n_h}x{n_w})"
            )
        cls = (
            self.canonical_labels(open_set).flatten(1)
            if open_set is not None
            else torch.full((b, h * w), -1, dtype=torch.long, device=device)
        )
        if open_set_reg is not None:
            reg_ds, reg_target = self.regression_labels(open_set_reg)
            reg_ds, reg_target = reg_ds.flatten(1), reg_target.flatten(1)
        else:
            reg_ds = torch.full_like(cls, -1)
            reg_target = torch.zeros(cls.shape, device=device)
        sample_ok = (cls >= 0).any(1) | (reg_ds >= 0).any(1)
        change_ok = self.change_sample_valid(batch)
        if change_ok is not None:
            sample_ok &= change_ok.to(device)
        metrics["open_set/labeled_samples"] = sample_ok.sum().float()
        # No host syncs: every sample keeps its row (fixed shapes); unusable samples
        # are simply unlabeled, so they draw no pixels and drop out of the means.
        unusable = ~sample_ok.unsqueeze(1)
        cls = cls.masked_fill(unusable, -1)
        reg_ds = reg_ds.masked_fill(unusable, -1)
        k_h, k_w = h // n_h, w // n_w
        # Embeddings of only the drawn pixels (under the caller's autocast).
        if open_set is not None:
            cls_pix, cls_keep = self.sample_pixels(cls, self.num_canonical)
            cls_feats = self.pixel_embeddings_at(location_tokens, k_h, k_w, cls_pix)
        if open_set_reg is not None:
            reg_pix, reg_keep = self.sample_pixels(reg_ds, None)
            reg_feats = self.pixel_embeddings_at(location_tokens, k_h, k_w, reg_pix)
        with torch.autocast(device.type, enabled=False):
            total = torch.zeros((), device=device)
            if open_set is not None:
                keep = cls_keep
                target = cls.gather(1, cls_pix)  # [L, P], -1 on padding draws
                safe = target.clamp(min=0)
                logits = F.linear(
                    cls_feats.float(), self.cls_head.weight, self.cls_head.bias
                )
                logits = logits.masked_fill(~self.allowed[safe], float("-inf"))
                per_pixel = F.cross_entropy(
                    logits.flatten(0, 1),
                    target.flatten(),
                    ignore_index=-1,
                    reduction="none",
                ).view(keep.shape)
                ce, n_ce = self._sample_mean(per_pixel, keep)
                total = total + self.seg_loss_weight * ce
                correct = (logits.argmax(-1) == target) & keep
                # Sums, turned into ratios once per step by finalize_open_set_metrics
                # (a microbatch without labels must not count as ce = 0).
                metrics["open_set/ce_sum"] = (ce * n_ce).detach()
                metrics["open_set/ce_samples"] = n_ce.detach().float()
                metrics["open_set/ce_correct"] = correct.sum().float()
                metrics["open_set/ce_pixels"] = keep.sum().float()
            if open_set_reg is not None:
                keep = reg_keep
                ds = reg_ds.gather(1, reg_pix).clamp(min=0)
                target = reg_target.gather(1, reg_pix)
                feats = reg_feats.float()
                preds = F.linear(feats, self.reg_head.weight, self.reg_head.bias)
                pred = preds.gather(2, ds.unsqueeze(-1)).squeeze(-1)
                per_pixel = (pred - target) ** 2
                mse, n_mse = self._sample_mean(per_pixel, keep)
                total = total + self.reg_loss_weight * mse
                metrics["open_set/mse_sum"] = (mse * n_mse).detach()
                metrics["open_set/mse_samples"] = n_mse.detach().float()
            loss = loss + self.loss_weight * total
        return loss, metrics


# (ratio name, numerator sum, denominator) of the per-step open-set metrics.
_OPEN_SET_RATIOS = (
    ("open_set/ce", "open_set/ce_sum", "open_set/ce_samples"),
    ("open_set/acc", "open_set/ce_correct", "open_set/ce_pixels"),
    ("open_set/mse", "open_set/mse_sum", "open_set/mse_samples"),
)


def finalize_open_set_metrics(
    accumulator: dict[str, Any], counts: dict[str, int]
) -> None:
    """Replace accumulated open-set sums by step-level ratios, in place.

    ``ce`` = per-sample CE averaged over the step's labeled samples, ``acc`` over its
    drawn pixels, ``mse`` over its regression samples. NaN (a gap in W&B) when the
    step had none on this rank, instead of a misleading 0. No host sync.
    """
    for name, num, den in _OPEN_SET_RATIOS:
        if num not in accumulator or den not in accumulator:
            continue
        n = counts.pop(num)
        ratio = accumulator.pop(num) / accumulator[den]
        # log_accumulated_extra_metrics divides by the count again.
        accumulator[name] = ratio * n
        counts[name] = n
