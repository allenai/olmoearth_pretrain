"""OpenStreetMap land-use supervision for the lean train module (EUROLU; opt-in, off by default).

``research/eurolu_feasibility.md`` (fast-recipe folder): the PASTIS gap is largest on
orchard and grapevine, which our models confuse with background, and the only labels we
had for them were CDL's (US). OSM ``landuse`` polygons give 7-10x that label mass for the
two perennial classes, mostly in Europe. ``scripts/fast_recipe/build_osm_landuse.py``
rasterizes them onto every row of a compact crop set as a side layer (``osm_landuse``,
``(rows, crop, crop, 1, 2)`` uint8 bit flags, plus each row's validity: False within 5 km
of France and over the four PASTIS tiles, which are never trained on); the lean loader
reads it with the maps (``CompactSourceConfig.side_layers``).

This module turns a batch's side layer into targets on the location-token grid and
scores a head's logits against them:

* :class:`LandUseTargets`: the crop's columns, the chosen classes' bits, and their
  share of each location query's ``q x q`` pixels (soft targets in ``[0, 1]``) with a
  per-cell weight: the row's validity (``neg="all"``: every pixel without a polygon of a
  class is a negative of that class), or, with ``neg="mapped"``, the share of the cell's
  pixels inside some OSM land-use / natural / leisure area (``mapped`` bit), the
  targets then being the class's share of those pixels, so unmapped pixels are neither
  positives nor negatives;
* :func:`landuse_bce`: binary cross-entropy with those soft targets, weighted per cell,
  with per-class ``pos_weight = (1 - p) / p`` from the batch's weighted positive share
  ``p`` (as the v1.3 binary supervision heads; ``p`` clamped to at least
  ``1 / (1 + max_pos_weight)``), the mean over classes.

Everything is static-shaped, with no host synchronization and no random draw.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from olmoearth_pretrain.train.lean.gpu_batch import crop_columns, pool_cells

# The side layer's name (``<side dir>/osm_landuse.npy``).
OSM_LANDUSE = "osm_landuse"
# Bit table of ``build_osm_landuse.py`` (``meta.json`` "bits"): name -> (channel, bit).
BITS: dict[str, tuple[int, int]] = {
    "vineyard": (0, 0),
    "orchard": (0, 1),  # temperate (|lat| >= 30), not olive
    "olive": (0, 2),
    "greenhouse": (0, 3),
    "plant_nursery": (0, 4),
    "allotments": (0, 5),
    "farmland": (0, 6),
    "meadow": (0, 7),
    "mapped": (1, 0),  # any OSM land-use / natural / leisure area, or any class
    "plantation": (1, 1),  # tropical (|lat| < 30) non-olive orchards
    "farmland_crop": (1, 2),  # farmland with a crop=* tag
}
MAPPED = "mapped"
# The head's classes by default: channel 0 (research/eurolu_feasibility.md section 3).
DEFAULT_CLASSES = (
    "vineyard",
    "orchard",
    "olive",
    "greenhouse",
    "plant_nursery",
    "allotments",
    "farmland",
    "meadow",
)
NEG_MODES = ("all", "mapped")
# The v1.3 binary heads clamp the batch frequency at 1e-3: pos_weight <= 999.
DEFAULT_MAX_POS_WEIGHT = 999.0


def check_bit_table(meta_bits: Sequence[dict]) -> None:
    """A side layer's ``meta.json`` bit table must match :data:`BITS`."""
    stored = {b["name"]: (int(b["channel"]), int(b["bit"])) for b in meta_bits}
    for name, where in BITS.items():
        if stored.get(name) != where:
            raise ValueError(
                f"side layer bit {name!r}: {stored.get(name)} in its meta.json, "
                f"{where} here (rebuild it, or update osm_landuse.BITS)"
            )


def parse_classes(classes: Sequence[str] | None) -> tuple[str, ...]:
    """The head's class list (``None``: :data:`DEFAULT_CLASSES`), checked."""
    out = tuple(DEFAULT_CLASSES if classes is None else classes)
    unknown = [c for c in out if c not in BITS or c == MAPPED]
    if unknown or not out or len(set(out)) != len(out):
        raise ValueError(
            f"osm_landuse classes must be distinct names among "
            f"{[c for c in BITS if c != MAPPED]}, got {list(out)}"
        )
    return out


class LandUseTargets(nn.Module):
    """Per-location-cell land-use targets and weights from a batch's side layer.

    Args:
        classes: The head's classes (:data:`BITS` names), in output order.
        neg: ``"all"`` or ``"mapped"`` (see the module docstring).
    """

    def __init__(self, classes: Sequence[str] | None = None, neg: str = "all") -> None:
        """Build the bit lookup of ``classes``."""
        super().__init__()
        self.classes = parse_classes(classes)
        if neg not in NEG_MODES:
            raise ValueError(f"osm_landuse neg must be one of {NEG_MODES}, got {neg!r}")
        self.neg = neg
        # Buffers, not per-call tensors: no host-to-device copy inside a CUDA graph.
        self.register_buffer(
            "channel",
            torch.tensor([BITS[c][0] for c in self.classes], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "shift",
            torch.tensor([BITS[c][1] for c in self.classes], dtype=torch.long),
            persistent=False,
        )
        self.mapped_channel, self.mapped_bit = BITS[MAPPED]

    def forward(
        self,
        side: Tensor,
        col0: Tensor,
        row_valid: Tensor,
        pixels: int,
        query_patch_size: int,
    ) -> tuple[Tensor, Tensor]:
        """``[B, N, K]`` soft targets and ``[B, N]`` cell weights (no gradient).

        Args:
            side: ``[B, P, S, 1, C]`` uint8 side-layer rows of the crop (the loader's
                ``LeanRawBatch.side``).
            col0: ``[B]`` the crop's first column.
            row_valid: ``[B]`` bool, the rows the loss may use.
            pixels: Crop side ``P``.
            query_patch_size: ``q``; the ``N = (P / q)^2`` cells are row-major (the
                location tokens' order).
        """
        x = crop_columns(side, col0, pixels)[..., 0, :].long()  # [B, P, P, C]
        bits = (x.index_select(-1, self.channel) >> self.shift) & 1  # [B, P, P, K]
        pos = pool_cells(bits.float(), query_patch_size)  # [B, N, K]
        valid = row_valid.float()[:, None]  # [B, 1]
        if self.neg == "all":
            return pos, valid.expand(pos.shape[0], pos.shape[1])
        mapped = (x[..., self.mapped_channel] >> self.mapped_bit) & 1  # [B, P, P]
        share = pool_cells(mapped.float()[..., None], query_patch_size)  # [B, N, 1]
        targets = torch.where(share > 0, pos / share.clamp(min=1e-6), 0.0)
        return targets.clamp(max=1.0), share[..., 0] * valid


def landuse_bce(
    logits: Tensor,
    targets: Tensor,
    weight: Tensor,
    max_pos_weight: float = DEFAULT_MAX_POS_WEIGHT,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Cell-weighted soft-target BCE with batch ``pos_weight``, per class and overall.

    Args:
        logits: ``[B, N, K]`` the head's logits (float32).
        targets: ``[B, N, K]`` soft targets in ``[0, 1]``.
        weight: ``[B, N]`` cell weights (0: no loss).
        max_pos_weight: Cap of the per-class ``pos_weight = (1 - p) / p``.

    Returns:
        The loss (mean over classes of each class's weighted mean BCE; 0 with no
        weight), the ``[K]`` per-class losses, the ``[K]`` weighted positive shares ``p``
        and the ``[K]`` per-class losses of the best constant prediction for this batch
        (the prior: ``skill = 1 - loss / prior``).
    """
    w = weight[..., None]
    denom = weight.sum().clamp(min=1e-6)
    pos_frac = (targets * w).sum((0, 1)) / denom  # [K]
    p = pos_frac.clamp(min=1.0 / (1.0 + max_pos_weight), max=1.0 - 1e-3)
    pos_weight = (1.0 - p) / p
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    per_class = (bce * w).sum((0, 1)) / denom
    # The best constant prediction sigma = a / (a + c), a = pos_weight * p_batch,
    # c = 1 - p_batch: its loss is -(a log sigma + c log(1 - sigma)).
    a = pos_weight * pos_frac
    c = 1.0 - pos_frac
    total = (a + c).clamp(min=1e-12)
    prior = -(
        torch.where(a > 0, a * torch.log(a / total).clamp(min=-1e4), 0.0)
        + torch.where(c > 0, c * torch.log(c / total).clamp(min=-1e4), 0.0)
    )
    return per_class.mean(), per_class, pos_frac, prior
