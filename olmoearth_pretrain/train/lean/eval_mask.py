"""Supervision targets treated as missing near eval windows (opt-in; off by default).

A leakage-hygiene control (``research/v2_levers/tropics/report.md``, fast-recipe folder,
"WCm"): WorldCereal 2021, a v1.3 supervision modality, was trained on reference data with
points 0.2-1 km from Kerner Africa crop-mask eval points, so its head may carry the eval
labels into pretraining. With the option on, a supervision modality's target is MISSING
(no loss, no ``pos_weight`` count) in the rows whose 128 px sample footprint lies within
``km`` of a window (any split) of the named evals.

The per-row distances are model-free and computed once by
``scripts/fast_recipe/build_eval_distance.py distances``: a row layer of each compact set
(``CompactSourceConfig.row_layers``: ``eval_dist_km`` ``(rows, E)`` float32, km from the
row's sample footprint to the nearest window of each eval, box to box, one column per
eval as its ``meta.json`` ``columns`` lists; exact up to its ``exact_below_km``). The
train module reads the step's rows' values and thresholds them on the GPU.

Scopes: ``head`` (the default) masks the modality only in the supervision heads' targets
(``LatentMIMTrainModule._supervision_targets``); ``all`` makes it missing in those rows
for the whole step (its ``present`` flag off before the batch is assembled), so the
latent-MIM decode-only map target is gone there too.

Static shapes, no host synchronization, no random draw.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from olmoearth_pretrain.data.constants import MISSING_VALUE

# The row layer's name (``<dir>/eval_dist_km.npy``) and its meta.json key of eval names.
EVAL_DIST = "eval_dist_km"
COLUMNS_KEY = "columns"
# WorldCereal's reference data sits next to these evals' windows (the tropics report).
DEFAULT_EVALS = ("africa_crop_mask", "ethiopia_crops")
SCOPES = ("head", "all")


def parse_spec(text: str, scope: str = "head") -> dict[str, dict[str, Any]]:
    """``<modality>:<km>[@<eval>[+<eval>...]][,...]`` -> ``{modality: {km, evals, scope}}``.

    E.g. ``worldcereal:5`` (the evals default to :data:`DEFAULT_EVALS`) or
    ``worldcereal:5@africa_crop_mask+ethiopia_crops,cdl:2@lcmap_lu``. ``scope`` (one of
    :data:`SCOPES`) applies to every entry. An empty text gives an empty dict. The
    entries are normalized and checked by :func:`check_spec` (the modalities against
    the supervision heads' at the train module).
    """
    out: dict[str, dict[str, Any]] = {}
    for item in filter(None, (x.strip() for x in text.split(","))):
        head, _, evals = item.partition("@")
        name, sep, km = head.partition(":")
        name = name.strip()
        if not sep or not name:
            raise ValueError(f"near-eval mask item {item!r}: expected <modality>:<km>")
        if name in out:
            raise ValueError(f"near-eval mask: {name!r} twice")
        out[name] = {
            "km": km,
            "evals": [e.strip() for e in evals.split("+") if e.strip()],
            "scope": scope,
        }
    return check_spec(out)


def check_spec(
    spec: Mapping[str, Mapping[str, Any]], supervised: Sequence[str] | None = None
) -> dict[str, dict[str, Any]]:
    """The spec, normalized and checked (one rule for the env and the config paths).

    Each entry: ``km`` (> 0, as a float), ``evals`` (default :data:`DEFAULT_EVALS`) and
    ``scope`` (one of :data:`SCOPES`, default ``head``); with ``supervised``, every
    modality must be one of the supervision heads' modalities.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, entry in spec.items():
        unknown = set(entry) - {"km", "evals", "scope"}
        if unknown:
            raise ValueError(f"near-eval mask for {name!r}: unknown keys {unknown}")
        if supervised is not None and name not in supervised:
            raise ValueError(
                f"near-eval mask for {name!r}: not a supervision head modality "
                f"({sorted(supervised)})"
            )
        km = float(entry["km"])
        evals = [str(e) for e in entry.get("evals") or DEFAULT_EVALS]
        scope = str(entry.get("scope", "head"))
        if not km > 0:
            raise ValueError(f"near-eval mask for {name!r}: km must be > 0, got {km}")
        if scope not in SCOPES:
            raise ValueError(
                f"near-eval mask for {name!r}: scope must be one of {SCOPES}, got "
                f"{scope!r}"
            )
        out[name] = {"km": km, "evals": evals, "scope": scope}
    return out


def resolve_columns(
    spec: Mapping[str, Mapping[str, Any]], metas: Sequence[Mapping[str, Any]]
) -> dict[str, list[int]]:
    """Per masked modality, its evals' column indices in the ``eval_dist_km`` layers.

    ``metas``: every source's row-layer ``meta.json``; they must list the same columns
    (the loader only checks the width) and cover every eval, within their exact range.
    """
    if not metas:
        raise ValueError(f"no source carries the {EVAL_DIST!r} row layer")
    columns = list(metas[0].get(COLUMNS_KEY) or [])
    for meta in metas[1:]:
        if list(meta.get(COLUMNS_KEY) or []) != columns:
            raise ValueError(
                f"the sources' {EVAL_DIST!r} layers list different columns: {columns} "
                f"vs {meta.get(COLUMNS_KEY)}"
            )
    out: dict[str, list[int]] = {}
    for name, entry in spec.items():
        missing = sorted(set(entry["evals"]) - set(columns))
        if missing:
            raise ValueError(
                f"near-eval mask for {name!r}: no {EVAL_DIST!r} column for {missing} "
                f"(columns {columns})"
            )
        for meta in metas:
            exact = meta.get("exact_below_km")
            if exact is not None and entry["km"] > float(exact):
                raise ValueError(
                    f"near-eval mask for {name!r}: {entry['km']} km is beyond the "
                    f"layer's exact range ({exact} km)"
                )
        out[name] = [columns.index(e) for e in entry["evals"]]
    return out


def near_eval_rows(dist: Tensor, valid: Tensor, columns: Tensor, km: float) -> Tensor:
    """``[B]`` rows within ``km`` of any of ``columns``' evals (rows of unknown distance too).

    ``dist``: ``[B, E]`` the step's ``eval_dist_km`` rows; ``valid``: ``[B]`` their
    validity (a row without a known distance counts as near: the mask errs on the safe
    side); ``columns``: index tensor of the evals' columns.
    """
    near = (dist.index_select(1, columns).float() < km).any(dim=1)
    return near | ~valid


def mask_rows(x: Tensor, near: Tensor) -> Tensor:
    """``x`` (``[B, ...]``) with every value of the ``near`` rows ``MISSING_VALUE``."""
    shape = (near.shape[0],) + (1,) * (x.dim() - 1)
    return torch.where(near.view(shape), float(MISSING_VALUE), x)
