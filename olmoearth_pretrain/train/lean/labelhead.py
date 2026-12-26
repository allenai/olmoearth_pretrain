"""Legend-driven categorical label heads for new side layers (FR_LABELHEADS; opt-in, off by default).

"A1-lite" of ``research/v2_levers.md`` (fast-recipe folder): one generic head per named
side layer, so a new label source (GLANCE land cover ``lcside``, palm types
``tropics``, ...) trains without its builder touching the training code. The
existing heads (:mod:`~olmoearth_pretrain.train.lean.eucrop`,
:mod:`~olmoearth_pretrain.train.lean.osm_landuse`) are separate and unchanged.

**Side-layer spec** (what a builder writes; read by the lean loader as any side layer,
``CompactSourceConfig.side_layers``):

* ``<side dir>/<layer>.npy``: ``(num_rows, crop_px, crop_px, 1, C)`` uint8, row-aligned
  with its parent compact set, the same window as the parent's maps; each channel
  holds a class index, 255 (or any value outside the channel's classes) = ignore;
* ``<side dir>/valid.npy``: ``(num_rows,)`` bool, False = the row carries no label (in
  any channel);
* ``<side dir>/meta.json``: ``parent_build_id``, ``num_rows`` and ``crop_px`` of the
  parent set (the loader checks them) and the legend: a list of channels, each
  ``{"channel": c, "name": <name>, "classes": [<class>, ...]}`` (optional
  ``"ignore"``, which must be outside ``0..K-1``, and ``"weight"``, the channel's
  default relative weight, 1 if absent; other keys are ignored), at
  ``meta["legend"]["channels"]`` or, if that is not a list, ``meta["channels"]``;
* ``<side dir>/stats/<layer>_px.npz`` (only for class balance): ``<name>_px``, the
  training pixel count of each class of channel ``<name>``, and ``<name>_classes``,
  its class names.

Every set that carries a layer must carry the same legend (checked when the loader is
attached). A row of a set without the layer is invalid for that head: zero term.

**Head and loss.** Per layer, a zero-initialized head on the AttentionPooler's location
tokens (``LatentMIM.label_heads[<layer>]``: ``LayerNorm -> Linear`` or, with a hidden
width, ``LayerNorm -> Linear -> GELU -> Linear``) outputs the logits of every scored
channel (relative weight > 0), concatenated in legend order. :class:`LabelTargets`
turns the batch's side layer into each location cell's share of its ``q x q`` pixels
in each class (valid rows only); each channel's term is the class-weighted
soft-target cross-entropy of :func:`~olmoearth_pretrain.train.lean.eucrop.eucrop_ce_sums`
(each pixel weighted by its class's balance weight, divided by the labelled pixels; no
labelled pixel: 0), and the layer adds ``weight * sum_c chw_c * CE_c`` to the loss.
Static shapes, no host synchronization, no random draw.

**Environment** (``FR_LABELHEADS``, parsed by :func:`parse_spec`):
``<layer>[:w=<w>][:hidden=<h>][:cb=<p>][:cbcap=<c>][:dir=<main side dir>]
[:dirwide=<wide side dir>][:stats=<npz>][:chw=<channel>=<x>[+<channel>=<x>...]]``,
comma-separated for several layers.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from olmoearth_pretrain.nn.supervision_head import class_balance_weights
from olmoearth_pretrain.train.lean.gpu_batch import crop_columns, pool_cells

__all__ = [
    "DEFAULT_CLASS_BALANCE_CAP",
    "DEFAULT_WEIGHT",
    "IGNORE",
    "HeadOptions",
    "LabelChannel",
    "LabelHead",
    "LabelTargets",
    "check_name",
    "head_config",
    "head_dims",
    "parse_spec",
    "read_legend",
    "read_meta",
]

IGNORE = 255
# The head weight (``w``) by default: the CDL head's categorical weight, as eucrop_weight.
DEFAULT_WEIGHT = 0.1
DEFAULT_CLASS_BALANCE_CAP = 10.0
# Names a layer may not take: the side / row layers with their own terms, and the
# metric prefixes of the step.
RESERVED_NAMES = frozenset(
    {
        "eucrop",
        "osm_landuse",
        "osmlu",
        "envctx",
        "koppen",
        "eval_dist_km",
        "pheno",
        "train",
        "lean",
        "contrast",
        "sup_mask",
        "pd_kind",
    }
)
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_OPTIONS = ("w", "hidden", "cb", "cbcap", "dir", "dirwide", "stats", "chw")


@dataclass(frozen=True)
class LabelChannel:
    """One channel of a side layer's legend.

    Args:
        name: Its name (metrics: ``<layer>/loss_<name>``).
        channel: Its index in the side layer's last axis.
        classes: Class names; class ``k`` is stored as value ``k``.
        weight: Relative weight (the legend's default, or the ``chw`` override).
    """

    name: str
    channel: int
    classes: tuple[str, ...]
    weight: float = 1.0


def read_meta(side_dir: str) -> dict[str, Any]:
    """A side directory's ``meta.json``."""
    with open(os.path.join(side_dir, "meta.json")) as f:
        meta: dict[str, Any] = json.load(f)
    return meta


def read_legend(meta: dict[str, Any], layer: str) -> list[LabelChannel]:
    """Every channel of a side layer's ``meta.json`` legend, checked (module docstring)."""
    legend = meta.get("legend")
    entries = legend.get("channels") if isinstance(legend, dict) else None
    if not isinstance(entries, list):
        entries = meta.get("channels")
    if not isinstance(entries, list) or not entries:
        raise ValueError(
            f"{layer!r} side layer meta.json: no channel list (legend.channels or "
            "channels; see olmoearth_pretrain.train.lean.labelhead)"
        )
    default_ignore = IGNORE
    if isinstance(legend, dict) and "ignore" in legend:
        default_ignore = int(legend["ignore"])
    elif "ignore" in meta:
        default_ignore = int(meta["ignore"])
    shape = (meta.get("array") or {}).get("shape")
    num_channels = int(shape[-1]) if shape else None
    out: list[LabelChannel] = []
    for k, entry in enumerate(entries):
        if not isinstance(entry, dict) or "name" not in entry or "classes" not in entry:
            raise ValueError(
                f"{layer!r} side layer legend: channel {k} needs a name and classes"
            )
        name = str(entry["name"])
        channel = int(entry.get("channel", k))
        classes = tuple(str(c) for c in entry["classes"])
        ignore = int(entry.get("ignore", default_ignore))
        if not _NAME.match(name):
            raise ValueError(f"{layer!r} legend: bad channel name {name!r}")
        if not 1 <= len(classes) < 255:
            raise ValueError(f"{layer!r} legend: {name} has {len(classes)} classes")
        if len(set(classes)) != len(classes):
            raise ValueError(f"{layer!r} legend: {name} repeats a class name")
        if 0 <= ignore < len(classes):
            raise ValueError(
                f"{layer!r} legend: {name}'s ignore value {ignore} is a class index"
            )
        if channel < 0 or (num_channels is not None and channel >= num_channels):
            raise ValueError(f"{layer!r} legend: {name} is channel {channel}")
        out.append(
            LabelChannel(name, channel, classes, float(entry.get("weight", 1.0)))
        )
    if len({c.name for c in out}) != len(out):
        raise ValueError(f"{layer!r} legend: repeated channel names")
    if len({c.channel for c in out}) != len(out):
        raise ValueError(f"{layer!r} legend: repeated channel indices")
    return out


@dataclass
class HeadOptions:
    """One ``FR_LABELHEADS`` entry (see :func:`parse_spec`)."""

    layer: str
    weight: float = DEFAULT_WEIGHT
    hidden: int = 0
    class_balance: float = 0.0
    class_balance_cap: float | None = DEFAULT_CLASS_BALANCE_CAP
    main_dir: str | None = None
    wide_dir: str | None = None
    stats: str | None = None
    channel_weights: dict[str, float] = field(default_factory=dict)


def check_name(layer: str) -> None:
    """A label-head layer name: lower-case identifier, not a reserved name."""
    if not _NAME.match(layer) or layer in RESERVED_NAMES:
        raise ValueError(
            f"label-head layer name {layer!r}: must match [a-z][a-z0-9_]* and not be "
            f"one of {sorted(RESERVED_NAMES)}"
        )


def _path(value: str) -> str | None:
    """A directory / file option: ``none`` or empty is None."""
    return None if value.strip().lower() in ("", "none") else value.strip()


def parse_spec(raw: str) -> list[HeadOptions]:
    """``FR_LABELHEADS`` entries.

    ``<layer>[:<key>=<value>...]``, comma-separated. Keys: ``w`` (head weight, default
    0.1), ``hidden`` (MLP hidden width, 0 = linear), ``cb`` (class-balance power, 0 =
    off), ``cbcap`` (largest class weight, ``none`` = no cap; default 10), ``dir`` /
    ``dirwide`` (the side directory of the main / wide set; default none: those rows
    carry no label), ``stats`` (class counts; default
    ``<side dir>/stats/<layer>_px.npz``) and ``chw`` (relative channel weights,
    ``<channel>=<x>`` joined by ``+``; 0 leaves a channel out of the head).
    """
    out: list[HeadOptions] = []
    for item in filter(None, (x.strip() for x in raw.split(","))):
        layer, *parts = (p.strip() for p in item.split(":"))
        check_name(layer)
        opts = HeadOptions(layer)
        seen: set[str] = set()
        for part in parts:
            key, eq, value = part.partition("=")
            key = key.strip()
            if not eq or key not in _OPTIONS or key in seen:
                raise ValueError(
                    f"FR_LABELHEADS {layer!r}: bad option {part!r} (keys: "
                    f"{', '.join(_OPTIONS)}, each once, as key=value)"
                )
            seen.add(key)
            if key == "w":
                opts.weight = float(value)
            elif key == "hidden":
                opts.hidden = int(value)
            elif key == "cb":
                opts.class_balance = float(value)
            elif key == "cbcap":
                cap = value.strip().lower()
                opts.class_balance_cap = None if cap in ("none", "off") else float(cap)
            elif key == "dir":
                opts.main_dir = _path(value)
            elif key == "dirwide":
                opts.wide_dir = _path(value)
            elif key == "stats":
                opts.stats = _path(value)
            else:
                for entry in filter(None, (e.strip() for e in value.split("+"))):
                    name, eq2, x = entry.partition("=")
                    if not eq2 or name.strip() in opts.channel_weights:
                        raise ValueError(
                            f"FR_LABELHEADS {layer!r}: bad chw entry {entry!r} "
                            "(<channel>=<weight>, each channel once)"
                        )
                    opts.channel_weights[name.strip()] = float(x)
        if opts.weight <= 0 or opts.hidden < 0 or opts.class_balance < 0:
            raise ValueError(
                f"FR_LABELHEADS {layer!r}: w must be > 0, hidden and cb >= 0"
            )
        if opts.class_balance_cap is not None and opts.class_balance_cap < 1:
            raise ValueError(f"FR_LABELHEADS {layer!r}: cbcap must be >= 1 or none")
        if any(w < 0 for w in opts.channel_weights.values()):
            raise ValueError(f"FR_LABELHEADS {layer!r}: channel weights must be >= 0")
        if layer in {o.layer for o in out}:
            raise ValueError(f"FR_LABELHEADS: layer {layer!r} twice")
        out.append(opts)
    return out


def head_config(
    options: HeadOptions, meta: dict[str, Any], stats: str | None
) -> dict[str, Any]:
    """The train module's ``label_heads`` entry of a layer, from its legend.

    The scored channels (relative weight > 0: the ``chw`` override, else the legend's
    default), in legend order, with the head weight, class balance and statistics.
    """
    legend = read_legend(meta, options.layer)
    names = {c.name for c in legend}
    unknown = sorted(set(options.channel_weights) - names)
    if unknown:
        raise ValueError(
            f"FR_LABELHEADS {options.layer!r}: chw names {unknown}, the legend has "
            f"{[c.name for c in legend]}"
        )
    channels = []
    for c in legend:
        weight = options.channel_weights.get(c.name, c.weight)
        if weight > 0:
            channels.append(
                {
                    "name": c.name,
                    "channel": c.channel,
                    "classes": list(c.classes),
                    "weight": weight,
                }
            )
    if not channels:
        raise ValueError(f"FR_LABELHEADS {options.layer!r}: every channel weight is 0")
    return {
        "layer": options.layer,
        "weight": options.weight,
        "class_balance": options.class_balance,
        "class_balance_cap": options.class_balance_cap,
        "stats": stats,
        "channels": channels,
    }


_CONFIG_KEYS = {"layer", "weight", "class_balance", "class_balance_cap", "stats"}


@dataclass(frozen=True)
class LabelHead:
    """A layer's head as the train module scores it (from a :func:`head_config` dict).

    Args:
        layer: The side layer's name (``LatentMIM.label_heads`` key, metric prefix).
        weight: The head weight ``w``.
        channels: The scored channels, in the head's output order.
        class_balance: Class-balance power (0: every class 1).
        class_balance_cap: Largest class weight (in units of the mean).
        stats: The class pixel counts (``stats/<layer>_px.npz``; None: no balance).
    """

    layer: str
    weight: float
    channels: tuple[LabelChannel, ...]
    class_balance: float = 0.0
    class_balance_cap: float | None = DEFAULT_CLASS_BALANCE_CAP
    stats: str | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> LabelHead:
        """Check and read a ``label_heads`` entry."""
        unknown = set(config) - _CONFIG_KEYS - {"channels"}
        if unknown or "layer" not in config or not config.get("channels"):
            raise ValueError(
                f"label_heads entry: needs layer and channels (and only "
                f"{sorted(_CONFIG_KEYS | {'channels'})}), got {sorted(config)}"
            )
        layer = str(config["layer"])
        check_name(layer)
        channels = tuple(
            LabelChannel(
                str(c["name"]),
                int(c["channel"]),
                tuple(str(x) for x in c["classes"]),
                float(c.get("weight", 1.0)),
            )
            for c in config["channels"]
        )
        head = cls(
            layer=layer,
            weight=float(config.get("weight", DEFAULT_WEIGHT)),
            channels=channels,
            class_balance=float(config.get("class_balance", 0.0)),
            class_balance_cap=(
                None
                if config.get("class_balance_cap", DEFAULT_CLASS_BALANCE_CAP) is None
                else float(config.get("class_balance_cap", DEFAULT_CLASS_BALANCE_CAP))
            ),
            stats=config.get("stats"),
        )
        if head.weight <= 0 or any(c.weight <= 0 for c in channels):
            raise ValueError(f"label head {layer!r}: weights must be > 0")
        if len({c.name for c in channels}) != len(channels) or any(
            not 1 <= len(c.classes) < 255 for c in channels
        ):
            raise ValueError(f"label head {layer!r}: bad channels {channels}")
        if head.class_balance < 0 or (head.class_balance > 0 and head.stats is None):
            raise ValueError(
                f"label head {layer!r}: class balance {head.class_balance} needs >= 0 "
                "and, when > 0, the stats file"
            )
        return head

    @property
    def dim(self) -> int:
        """Output width of the head: the scored channels' classes."""
        return sum(len(c.classes) for c in self.channels)

    def check_legend(self, meta: dict[str, Any], where: str) -> None:
        """A source's side layer must hold the scored channels (index, classes)."""
        stored = {c.name: c for c in read_legend(meta, self.layer)}
        for c in self.channels:
            got = stored.get(c.name)
            if got is None or (got.channel, got.classes) != (c.channel, c.classes):
                raise ValueError(
                    f"label head {self.layer!r}: channel {c.name} is "
                    f"{None if got is None else (got.channel, list(got.classes))} in "
                    f"{where}, {(c.channel, list(c.classes))} in the config (one "
                    "legend for every set of a layer; rebuild the layer or fix the "
                    "directories)"
                )

    def class_weights(self) -> list[np.ndarray]:
        """Per scored channel, its class-balance weights (ones without balance)."""
        if self.class_balance == 0 or self.stats is None:
            return [np.ones(len(c.classes)) for c in self.channels]
        out = []
        with np.load(self.stats) as f:
            for c in self.channels:
                key = f"{c.name}_px"
                if key not in f or f"{c.name}_classes" not in f:
                    raise ValueError(f"{self.stats}: no {key} / {c.name}_classes")
                names = tuple(str(x) for x in f[f"{c.name}_classes"])
                if names != c.classes:
                    raise ValueError(
                        f"{self.stats}: {c.name}'s classes {list(names)}, the legend's "
                        f"{list(c.classes)}"
                    )
                px = np.asarray(f[key], dtype=np.float64)
                if px.sum() <= 0:
                    # A channel without labelled pixels: nothing to balance.
                    out.append(np.ones(len(c.classes)))
                    continue
                out.append(
                    np.asarray(
                        class_balance_weights(
                            px, self.class_balance, self.class_balance_cap
                        )
                    )
                )
        return out

    def split(self, x: Tensor) -> list[Tensor]:
        """The head's ``[..., dim]`` logits (or shares) per scored channel."""
        return list(x.split([len(c.classes) for c in self.channels], dim=-1))


def head_dims(heads: Sequence[LabelHead], hidden: dict[str, int]) -> dict[str, Any]:
    """``LatentMIMConfig.label_heads``: per layer its output and hidden widths."""
    return {
        h.layer: {"dim": h.dim, "hidden": int(hidden.get(h.layer, 0))} for h in heads
    }


class LabelTargets(nn.Module):
    """Per-location-cell class shares of a batch's side layer, for one head.

    Args:
        head: The scored channels (their stored index and classes).
    """

    def __init__(self, head: LabelHead) -> None:
        """The per-output-column stored channel and class value (buffers)."""
        super().__init__()
        self.dim = head.dim
        channel = [c.channel for c in head.channels for _ in c.classes]
        value = [k for c in head.channels for k in range(len(c.classes))]
        # Buffers, not per-call tensors: no host-to-device copy inside a CUDA graph.
        self.register_buffer(
            "channel", torch.tensor(channel, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "value", torch.tensor(value, dtype=torch.uint8), persistent=False
        )

    def forward(
        self,
        side: Tensor,
        col0: Tensor,
        row_valid: Tensor,
        pixels: int,
        query_patch_size: int,
    ) -> Tensor:
        """``[B, N, dim + 1]``: each cell's class shares, then its labelled share.

        Args:
            side: ``[B, P, S, 1, C]`` uint8 side-layer rows of the crop.
            col0: ``[B]`` the crop's first column.
            row_valid: ``[B]`` bool, the rows the loss may use.
            pixels: Crop side ``P``.
            query_patch_size: ``q``; the ``N = (P / q)^2`` cells are row-major (the
                location tokens' order).

        The last column is the share of the cell's pixels with a class in at least one
        scored channel. Values outside a channel's classes (255) are no class.
        """
        x = crop_columns(side, col0, pixels)[..., 0, :]  # [B, P, P, C] uint8
        onehot = x.index_select(-1, self.channel) == self.value  # [B, P, P, dim]
        onehot = onehot & row_valid[:, None, None, None]
        labelled = onehot.any(-1, keepdim=True)
        return pool_cells(
            torch.cat([onehot, labelled], dim=-1).float(), query_patch_size
        )
