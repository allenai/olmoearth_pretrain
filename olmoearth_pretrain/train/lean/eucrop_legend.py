"""The EUCROP crop-type legend: EuroCrops HCAT3 flat IDs -> fine and coarse classes.

Torch-free (numpy and the standard library only), so the side-layer builder
(``scripts/fast_recipe/build_eucrop.py``) and the lean head
(:mod:`olmoearth_pretrain.train.lean.eucrop`) share one table.

The EuroCrops ``eurocrops`` raster of the helios H5 set stores, per pixel, the flat ID
(1-384, 0 = no parcel) of the parcel's HCAT3 class in the order of
``data/eurocrops_hcat3_mapping.json`` (``dataset_creation/rslearn_to_olmoearth/eurocrops.py``).
The side layer maps each pixel to:

* a **fine** class (:data:`FINE_CLASSES`, 42 crop types, season-agnostic: the
  declarations of many countries give no sowing season, e.g. ``barley`` holds more
  pixels than ``winter_barley`` and ``spring_barley`` together), 255 for generic or
  unknown codes (``arable_crops``, ``cereal``, ``not_known_and_other``, ``unmaintained``,
  ``other_*`` parents, ...);
* a **coarse** group (:data:`COARSE_CLASSES`, 10): winter vs spring cereal where the
  declaration names the season (cereals of unknown season are 255 here), maize,
  oilseed / industrial, pulses, root crops and vegetables, grassland and fodder,
  fruit / nut / berry, vineyard / olive, other land. Generic parents that sit inside
  one group (``other_plants_harvested_green``, ``industrial_nonfood_crops``,
  ``winter_unspecified_cereals``, ...) map to that group; codes above every group
  (``arable_crops``, ``permanent_crops_perennial``, ``not_known_and_other``) are 255.

Annual codes (:func:`tables` ``annual``) are only valid where the imagery year matches
the declaration year of the sample's country / state (the builder checks it); permanent
codes (permanent grassland, vineyard, olive, orchards, nuts, berries, citrus, nursery,
forest and energy plantations, greenhouses, kitchen gardens, hops, asparagus, rhubarb,
artichoke, shrubs) are valid in every year.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable

import numpy as np

# The side layer's name (``<side dir>/eucrop.npy``) and its channels.
EUCROP = "eucrop"
CH_FINE = 0
CH_COARSE = 1
CH_EDGE = 2  # parcel-edge bit; 255 (ignore) on the EuroCrops H5 rows (no parcel IDs)
NUM_CHANNELS = 3
IGNORE = 255
# Flat IDs of the HCAT3 table (1-384) and the "no parcel" value.
NUM_FLAT_IDS = 384
NO_PARCEL = 0

# The repo's HCAT3 table (flat_id, hcat_code, hcat_name).
HCAT3_MAPPING = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "data", "eurocrops_hcat3_mapping.json"
)


def _ids(*spans: int | tuple[int, int]) -> list[int]:
    """Flat IDs from single IDs and inclusive ``(first, last)`` ranges."""
    out: list[int] = []
    for span in spans:
        if isinstance(span, tuple):
            out.extend(range(span[0], span[1] + 1))
        else:
            out.append(span)
    return out


# Fine classes: (name, flat IDs). Order = class index.
FINE: list[tuple[str, list[int]]] = [
    ("soft_wheat", _ids((5, 8))),
    ("durum_wheat", _ids((9, 12))),
    ("barley", _ids((17, 20))),
    ("rye", _ids((13, 16))),
    ("oats", _ids((21, 24))),
    ("triticale", _ids((29, 32))),
    ("hulled_wheat", _ids((38, 41), (46, 53))),  # spelt, emmer, einkorn
    ("meslin", _ids((42, 45))),  # mixed cereal
    ("maize", _ids(25, 26, 219)),  # grain and silage maize
    ("sorghum_millet", _ids((33, 37))),
    ("rice", _ids(27, 28)),
    ("pseudocereal", _ids((232, 235))),  # buckwheat, amaranth, quinoa
    ("rapeseed", _ids((80, 84))),
    ("sunflower", _ids(85)),
    ("soy", _ids(236)),
    ("flax_hemp", _ids((89, 91), 94, 95, 96)),
    ("other_oilseed", _ids((86, 88), 92, 93, 141, 184, 242)),  # poppy, camelina, ...
    ("industrial_herbs", _ids(77, 78, 79, (97, 140), 239)),  # tobacco, hops, herbs
    ("peas", _ids(69)),
    ("beans", _ids(64)),
    ("other_pulses", _ids(65, 67, 68, 70)),  # chickpeas, fenugreek, lentils, lupins
    ("potatoes", _ids(73, 74)),
    ("sugar_beet", _ids(282)),
    ("fodder_roots", _ids(75, 279)),
    (
        "vegetables",
        _ids(
            144, (225, 231), (237, 238), (240, 241), (243, 278), (280, 281), (283, 297)
        ),
    ),
    ("strawberries", _ids(224)),
    ("flowers", _ids((145, 174), (176, 183), (185, 199))),
    ("grassland", _ids(299)),  # permanent pasture / meadow
    ("temporary_grass", _ids((201, 211))),
    ("legume_fodder", _ids(66, 142, (212, 218))),  # alfalfa, clover, vetch, sainfoin
    ("vineyard", _ids(345)),
    ("olive", _ids((342, 344))),
    ("citrus", _ids(341)),
    ("orchard_fruit", _ids((301, 317), (355, 360))),
    ("nuts", _ids((334, 340))),
    ("berries", _ids((318, 333))),
    ("nursery", _ids(346)),
    ("fallow", _ids(222)),
    ("forest_trees", _ids((371, 381))),
    ("energy_crops", _ids(175, 364, 366, 367)),  # miscanthus, sida, ...
    ("greenhouse", _ids(370)),
    ("kitchen_garden", _ids(223)),
]
FINE_CLASSES: tuple[str, ...] = tuple(name for name, _ in FINE)

_SEASON_UNKNOWN_CEREALS = _ids(
    4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 29, 32, 38, 41, 42, 45, 46, 49, 50, 53,
    (54, 56), (60, 62),
)  # fmt: skip
# Coarse groups: (name, flat IDs). Order = class index.
COARSE: list[tuple[str, list[int]]] = [
    ("winter_cereal", _ids(6, 10, 14, 18, 22, 30, 34, 39, 43, 47, 51, 57)),
    (
        "spring_cereal",
        _ids(7, 11, 15, 19, 23, 31, 35, 40, 44, 48, 52, 58, 59, 33, 36, 37, (232, 235)),
    ),
    ("maize", _ids(25, 26, 219)),
    (
        "oilseed_industrial",
        _ids((76, 141), 143, 184, 236, 239, 242),
    ),
    ("pulses", _ids(63, 64, 65, (67, 72))),
    (
        "root_vegetable",
        _ids((73, 75), 144, (224, 231), (237, 238), (240, 241), (243, 297)),
    ),
    ("grassland_fodder", _ids(66, 142, (200, 218), 220, 299)),
    ("fruit_nut", _ids((301, 341), (355, 360))),
    ("vine_olive", _ids((342, 345))),
    (
        "other_land",
        _ids(
            27, 28, (145, 183), (185, 199), 221, 222, 223, (346, 354), (363, 381), 382
        ),
    ),
]
COARSE_CLASSES: tuple[str, ...] = tuple(name for name, _ in COARSE)

# Permanent codes (valid whatever the imagery year).
PERMANENT: list[int] = _ids(
    78,  # hops
    175,  # miscanthus
    223,  # kitchen gardens
    240,  # asparagus
    267,  # rhubarb
    273,  # artichoke
    299,  # permanent pasture / meadow
    (300, 362),  # permanent crops: orchards, berries, nuts, citrus, olive, vine, ...
    364,  # energy crops (mostly perennial: short rotation coppice, miscanthus)
    366,
    367,
    (370, 382),  # greenhouses, tree / wood / forest plantations, peat
)

# Spot checks of the flat-ID order (data/eurocrops_hcat3_mapping.json).
_EXPECTED_NAMES = {
    5: "common_soft_wheat",
    17: "barley",
    25: "grain_maize_corn_popcorn",
    29: "triticale",
    42: "meslin",
    80: "rapeseed_rape",
    85: "sunflower",
    175: "miscanthus_silvergrass",
    184: "safflower",
    219: "green_silo_maize",
    222: "fallow_land_not_crop",
    224: "strawberries",
    236: "soy_soybeans",
    242: "mustard",
    279: "mangelwurzel_fodder_beet",
    282: "sugar_beet",
    299: "pasture_meadow_grassland_grass",
    301: "orchards_fruits",
    341: "citrus_plantations",
    342: "olive_plantations",
    345: "vineyards_wine_vine_rebland_grapes",
    346: "nurseries_nursery",
    370: "greenhouse_foil_film",
    371: "tree_wood_forest",
    383: "unmaintained",
    384: "not_known_and_other",
}


def hcat_names(path: str = HCAT3_MAPPING) -> dict[int, str]:
    """Flat ID -> HCAT3 name, checked against the spot checks above."""
    with open(path) as f:
        rows = json.load(f)
    names = {int(r["flat_id"]): str(r["hcat_name"]) for r in rows}
    if sorted(names) != list(range(1, NUM_FLAT_IDS + 1)):
        raise ValueError(f"{path}: flat IDs are not 1..{NUM_FLAT_IDS}")
    for flat_id, name in _EXPECTED_NAMES.items():
        if names[flat_id] != name:
            raise ValueError(
                f"{path}: flat ID {flat_id} is {names[flat_id]!r}, expected {name!r}"
            )
    return names


def _lut(groups: Iterable[tuple[str, list[int]]]) -> np.ndarray:
    lut = np.full(NUM_FLAT_IDS + 1, IGNORE, dtype=np.uint8)
    for index, (name, ids) in enumerate(groups):
        for flat_id in ids:
            if not 1 <= flat_id <= NUM_FLAT_IDS:
                raise ValueError(f"{name}: flat ID {flat_id} out of range")
            if lut[flat_id] != IGNORE:
                raise ValueError(f"flat ID {flat_id} is in two classes")
            lut[flat_id] = index
    return lut


def tables() -> dict[str, np.ndarray]:
    """Lookup tables indexed by flat ID (0..384; index 0 = no parcel).

    ``fine`` / ``coarse``: uint8 class index or 255; ``annual``: bool, a code that is
    only valid in its declaration year (False for permanent codes and for 0);
    ``labelled``: bool, a parcel (any flat ID).
    """
    fine = _lut(FINE)
    coarse = _lut(COARSE)
    for flat_id in _SEASON_UNKNOWN_CEREALS:
        if coarse[flat_id] != IGNORE:
            raise ValueError(f"season-unknown cereal {flat_id} has a coarse group")
    annual = np.ones(NUM_FLAT_IDS + 1, dtype=bool)
    annual[NO_PARCEL] = False
    annual[PERMANENT] = False
    labelled = np.ones(NUM_FLAT_IDS + 1, dtype=bool)
    labelled[NO_PARCEL] = False
    return {"fine": fine, "coarse": coarse, "annual": annual, "labelled": labelled}


def legend_records(names: dict[int, str] | None = None) -> list[dict[str, object]]:
    """Per flat ID: its HCAT3 name, fine / coarse class (name or None) and annual flag.

    For the side layer's ``meta.json``.
    """
    names = names if names is not None else hcat_names()
    t = tables()
    out = []
    for flat_id in range(1, NUM_FLAT_IDS + 1):
        f, c = int(t["fine"][flat_id]), int(t["coarse"][flat_id])
        out.append(
            {
                "flat_id": flat_id,
                "hcat_name": names[flat_id],
                "fine": None if f == IGNORE else FINE_CLASSES[f],
                "coarse": None if c == IGNORE else COARSE_CLASSES[c],
                "annual": bool(t["annual"][flat_id]),
            }
        )
    return out


def side_labels(
    flat_ids: np.ndarray, year_matched: bool | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(fine, coarse)`` uint8 labels of a raster of flat IDs (255: ignore).

    ``year_matched``: whether the imagery year is the declaration year (a bool, or one
    per leading-axis row); where it is False, annual codes are 255 in both.
    """
    t = tables()
    ids = np.asarray(flat_ids)
    if ids.min(initial=0) < 0 or ids.max(initial=0) > NUM_FLAT_IDS:
        raise ValueError(f"flat IDs must be in [0, {NUM_FLAT_IDS}]")
    ids = ids.astype(np.int64)
    fine = t["fine"][ids]
    coarse = t["coarse"][ids]
    matched = np.asarray(year_matched, dtype=bool)
    if matched.ndim:
        matched = matched.reshape(matched.shape + (1,) * (ids.ndim - matched.ndim))
    drop = t["annual"][ids] & ~matched
    fine = np.where(drop, IGNORE, fine).astype(np.uint8)
    coarse = np.where(drop, IGNORE, coarse).astype(np.uint8)
    return fine, coarse
