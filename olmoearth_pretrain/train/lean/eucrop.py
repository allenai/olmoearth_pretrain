"""EuroCrops crop-type supervision for the lean train module (EUCROP; opt-in, off by default).

``research/big_levers.md`` lever #1 (fast-recipe folder): the PASTIS and Canada gaps sit
in crop classes (winter barley, sunflower, triticale, grapevine, orchard,
fruits / vegetables, ...) that our only crop-type labels (CDL, US) barely hold.
Non-French EuroCrops declarations (ruling R1) hold them at 6-65x CDL's label mass.
``scripts/fast_recipe/build_eucrop.py`` builds compact rows from the EuroCrops H5 set
(``datasets/fr_ec32`` / ``fr_ec64``, mixed into training by the loader's extra rows,
``FR_LEAN_EXTRA_ROWS``) with a side layer (``eucrop``, ``(rows, crop, crop, 1, 3)``
uint8: the fine class, the coarse group and an edge channel, 255 = ignore; legend
:mod:`~olmoearth_pretrain.train.lean.eucrop_legend`) that the loader reads with the
maps. Rows of sets without the layer (the main set) are invalid: zero term.

This module turns a batch's side layer into targets on the location-token grid and
scores a head's logits against them:

* :class:`EuCropTargets`: per location cell, the share of its ``q x q`` pixels in each
  fine class and each coarse group (valid rows only; 255 and any value outside the
  legend count as no class);
* :func:`eucrop_ce`: soft-target cross-entropy of the cell's softmax against those
  shares, each pixel weighted by its class's balance weight
  (:func:`~olmoearth_pretrain.nn.supervision_head.class_balance_weights`: inverse
  training frequency to a power, mean 1 over the training pixels, capped), summed and
  divided by the number of labelled pixels (the CDL head's normalization), so a cell's
  term is the pixel cross-entropy of a prediction shared by its pixels. No labelled
  pixel: 0. Also the expected pixel accuracy of the cell's argmax.

The edge channel is not scored (it is 255 on the EuroCrops H5 rows: their raster holds
class IDs, not parcel IDs). Everything is static-shaped, with no host synchronization
and no random draw.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from olmoearth_pretrain.nn.supervision_head import class_balance_weights
from olmoearth_pretrain.train.lean.eucrop_legend import (
    CH_COARSE,
    CH_FINE,
    COARSE_CLASSES,
    EUCROP,
    FINE_CLASSES,
)
from olmoearth_pretrain.train.lean.gpu_batch import crop_columns, pool_cells

__all__ = [
    "COARSE_CLASSES",
    "EUCROP",
    "FINE_CLASSES",
    "EuCropTargets",
    "check_legend",
    "eucrop_ce",
    "head_dim",
    "load_class_weights",
    "split_logits",
]

DEFAULT_CLASS_BALANCE = 0.5
DEFAULT_CLASS_BALANCE_CAP = 10.0


def check_legend(meta: dict) -> None:
    """A side layer's ``meta.json`` legend must be this module's."""
    for key, want in (
        ("fine_classes", FINE_CLASSES),
        ("coarse_classes", COARSE_CLASSES),
    ):
        got = tuple(meta.get(key) or ())
        if got != want:
            raise ValueError(
                f"eucrop side layer {key}: {list(got)} in its meta.json, {list(want)} "
                "here (rebuild it, or update eucrop_legend)"
            )


def load_class_weights(
    stats: str | None, power: float, cap: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Fine and coarse class-balance weights from ``stats/eucrop_px.npz`` (None: ones)."""
    if stats is None or power == 0:
        return np.ones(len(FINE_CLASSES)), np.ones(len(COARSE_CLASSES))
    with np.load(stats) as f:
        fine_px, coarse_px = f["fine_px"], f["coarse_px"]
        names = (
            tuple(str(x) for x in f["fine_classes"]),
            tuple(str(x) for x in f["coarse_classes"]),
        )
    if names != (FINE_CLASSES, COARSE_CLASSES):
        raise ValueError(f"{stats}: its classes are not eucrop_legend's")
    return (
        np.asarray(class_balance_weights(fine_px, power, cap)),
        np.asarray(class_balance_weights(coarse_px, power, cap)),
    )


class EuCropTargets(nn.Module):
    """Per-location-cell fine / coarse class shares of a batch's ``eucrop`` side layer."""

    def __init__(self) -> None:
        """The class index vectors (buffers)."""
        super().__init__()
        self.register_buffer(
            "fine_ids", torch.arange(len(FINE_CLASSES)), persistent=False
        )
        self.register_buffer(
            "coarse_ids", torch.arange(len(COARSE_CLASSES)), persistent=False
        )

    def forward(
        self,
        side: Tensor,
        col0: Tensor,
        row_valid: Tensor,
        pixels: int,
        query_patch_size: int,
    ) -> tuple[Tensor, Tensor]:
        """``[B, N, K_fine]`` and ``[B, N, K_coarse]`` class shares (no gradient).

        Args:
            side: ``[B, P, S, 1, 3]`` uint8 side-layer rows of the crop.
            col0: ``[B]`` the crop's first column.
            row_valid: ``[B]`` bool, the rows the loss may use.
            pixels: Crop side ``P``.
            query_patch_size: ``q``; the ``N = (P / q)^2`` cells are row-major.
        """
        x = crop_columns(side, col0, pixels)[..., 0, :].long()  # [B, P, P, 3]
        valid = row_valid[:, None, None, None]
        fine = (x[..., CH_FINE, None] == self.fine_ids) & valid
        coarse = (x[..., CH_COARSE, None] == self.coarse_ids) & valid
        return (
            pool_cells(fine.float(), query_patch_size),
            pool_cells(coarse.float(), query_patch_size),
        )


def eucrop_ce_sums(
    logits: Tensor, shares: Tensor, class_weight: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """:func:`eucrop_ce`, plus its sums: the class-weighted NLL, the hits, the labels.

    Returns the loss, the unweighted loss, the accuracy, ``sum(shares * w * -log_softmax)``,
    ``hit`` (the labelled pixels' share whose class is their cell's argmax) and
    ``sum(shares)`` (the labelled pixel shares): over a window of steps the loss and
    accuracy are ratios of these sums (a step without labels adds nothing).
    """
    logp = torch.log_softmax(logits, dim=-1)
    labelled = shares.sum()
    denom = labelled.clamp(min=1e-6)
    nll = -(shares * logp)
    weighted = (nll * class_weight).sum()
    loss = weighted / denom
    unweighted = nll.sum() / denom
    hit = shares.gather(-1, logits.argmax(-1, keepdim=True)).sum()
    return loss, unweighted, hit / denom, weighted, hit, labelled


def eucrop_ce(
    logits: Tensor, shares: Tensor, class_weight: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Class-weighted soft-target cross-entropy, its unweighted value and accuracy.

    Args:
        logits: ``[B, N, K]`` the head's logits (float32).
        shares: ``[B, N, K]`` each cell's pixel share per class (sum <= 1; the rest is
            unlabelled).
        class_weight: ``[K]`` per-class pixel weights.

    Returns:
        ``sum(shares * w * -log_softmax) / sum(shares)`` (0 without labelled pixels),
        the same without ``w``, and the labelled pixels' share whose class is their
        cell's argmax.
    """
    loss, unweighted, acc, _, _, _ = eucrop_ce_sums(logits, shares, class_weight)
    return loss, unweighted, acc


def head_dim() -> int:
    """Output width of the model's ``eucrop_head``."""
    return len(FINE_CLASSES) + len(COARSE_CLASSES)


def split_logits(logits: Tensor) -> tuple[Tensor, Tensor]:
    """The head's ``[..., K_fine + K_coarse]`` logits as (fine, coarse)."""
    k = len(FINE_CLASSES)
    return logits[..., :k], logits[..., k:]
