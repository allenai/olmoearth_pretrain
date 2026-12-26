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

The same legend also labels USDA NASS Cropland Data Layer pixels (the H5 ``cdl`` raster
of US samples, raw CDL codes; ``scripts/fast_recipe/build_cdl_dense.py``), so one head
learns from both sources: :data:`CDL_FINE` / :data:`CDL_COARSE` map **crop codes only**
(CDL codes 1-61, 66-77, 204-250 and 254) to the classes above, each code to the HCAT3
class EuroCrops gives the same crop (e.g. sweet potatoes -> ``potatoes``, cotton ->
``industrial_herbs``, switchgrass and sod -> ``temporary_grass``). The CDL's non-crop
classes (grassland / pasture, forest, shrubland, developed, water, wetlands, barren:
NLCD-derived), double crops and the generic codes (other small grains, other crops) are
255 (:data:`CDL_IGNORED`). CDL names no sowing season except for wheat, so only winter
wheat and rye are winter cereals and spring wheat a spring cereal; barley, durum and oats
are spring cereals north of :data:`CDL_SPRING_NORTH_LAT` (their US acreage there is
spring-sown) and season-unknown (coarse 255) south of it. The CDL is an annual map of
the window's year (the builder keeps only rows whose imagery covers the CDL year's
growing season). Within 2 km of a US-trees eval window only annual crop codes keep a
label (:data:`CDL_PERENNIAL` codes, the tree crops :data:`CDL_TREE_CROPS` among them,
are 255 there): that eval's label space is tree genera.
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


# --------------------------------------------------------------------------- CDL

# USDA NASS Cropland Data Layer codes (the 2016-2024 legend; raw codes in the H5 ``cdl``
# raster, 0 = background / outside the US).
CDL_NAMES: dict[int, str] = {
    1: "corn",
    2: "cotton",
    3: "rice",
    4: "sorghum",
    5: "soybeans",
    6: "sunflower",
    10: "peanuts",
    11: "tobacco",
    12: "sweet_corn",
    13: "pop_or_orn_corn",
    14: "mint",
    21: "barley",
    22: "durum_wheat",
    23: "spring_wheat",
    24: "winter_wheat",
    25: "other_small_grains",
    26: "dbl_crop_winwht_soybeans",
    27: "rye",
    28: "oats",
    29: "millet",
    30: "speltz",
    31: "canola",
    32: "flaxseed",
    33: "safflower",
    34: "rape_seed",
    35: "mustard",
    36: "alfalfa",
    37: "other_hay_non_alfalfa",
    38: "camelina",
    39: "buckwheat",
    41: "sugarbeets",
    42: "dry_beans",
    43: "potatoes",
    44: "other_crops",
    45: "sugarcane",
    46: "sweet_potatoes",
    47: "misc_vegs_and_fruits",
    48: "watermelons",
    49: "onions",
    50: "cucumbers",
    51: "chick_peas",
    52: "lentils",
    53: "peas",
    54: "tomatoes",
    55: "caneberries",
    56: "hops",
    57: "herbs",
    58: "clover_wildflowers",
    59: "sod_grass_seed",
    60: "switchgrass",
    61: "fallow_idle_cropland",
    62: "pasture_grass",
    63: "forest",
    64: "shrubland",
    65: "barren",
    66: "cherries",
    67: "peaches",
    68: "apples",
    69: "grapes",
    70: "christmas_trees",
    71: "other_tree_crops",
    72: "citrus",
    74: "pecans",
    75: "almonds",
    76: "walnuts",
    77: "pears",
    81: "clouds_no_data",
    82: "developed",
    83: "water",
    87: "wetlands",
    88: "nonag_undefined",
    92: "aquaculture",
    111: "open_water",
    112: "perennial_ice_snow",
    121: "developed_open_space",
    122: "developed_low_intensity",
    123: "developed_med_intensity",
    124: "developed_high_intensity",
    131: "barren",
    141: "deciduous_forest",
    142: "evergreen_forest",
    143: "mixed_forest",
    152: "shrubland",
    176: "grassland_pasture",
    190: "woody_wetlands",
    195: "herbaceous_wetlands",
    204: "pistachios",
    205: "triticale",
    206: "carrots",
    207: "asparagus",
    208: "garlic",
    209: "cantaloupes",
    210: "prunes",
    211: "olives",
    212: "oranges",
    213: "honeydew_melons",
    214: "broccoli",
    215: "avocados",
    216: "peppers",
    217: "pomegranates",
    218: "nectarines",
    219: "greens",
    220: "plums",
    221: "strawberries",
    222: "squash",
    223: "apricots",
    224: "vetch",
    225: "dbl_crop_winwht_corn",
    226: "dbl_crop_oats_corn",
    227: "lettuce",
    228: "dbl_crop_triticale_corn",
    229: "pumpkins",
    230: "dbl_crop_lettuce_durum_wht",
    231: "dbl_crop_lettuce_cantaloupe",
    232: "dbl_crop_lettuce_cotton",
    233: "dbl_crop_lettuce_barley",
    234: "dbl_crop_durum_wht_sorghum",
    235: "dbl_crop_barley_sorghum",
    236: "dbl_crop_winwht_sorghum",
    237: "dbl_crop_barley_corn",
    238: "dbl_crop_winwht_cotton",
    239: "dbl_crop_soybeans_cotton",
    240: "dbl_crop_soybeans_oats",
    241: "dbl_crop_corn_soybeans",
    242: "blueberries",
    243: "cabbage",
    244: "cauliflower",
    245: "celery",
    246: "radishes",
    247: "turnips",
    248: "eggplants",
    249: "gourds",
    250: "cranberries",
    254: "dbl_crop_barley_soybeans",
}
NUM_CDL_CODES = 256

_CDL_VEGETABLES = [47, 48, 49, 50, 54, 206, 207, 208, 209, 213, 214, 216, 219, 222,
                   227, 229, 243, 244, 245, 246, 247, 248, 249]  # fmt: skip
_CDL_ORCHARD = [66, 67, 68, 77, 210, 215, 217, 218, 220, 223]
_CDL_NUTS = [74, 75, 76, 204]
_CDL_BERRIES = [55, 242, 250]
_CDL_CITRUS = [72, 212]
# CDL crop codes -> fine classes (names of FINE; order free). Each code goes to the
# HCAT3 class of the same crop: sweet potatoes are HCAT3 ``potatoes``, cotton / mint /
# hops / herbs / tobacco ``industrial_herbs``, sod and switchgrass ``temporary_grass``,
# avocados and pomegranates ``orchard_fruit``; peanuts are an oilseed; "other hay" (grass
# hay) is ``temporary_grass``; Christmas tree plantations are ``nursery``.
CDL_FINE: list[tuple[str, list[int]]] = [
    ("soft_wheat", [23, 24]),
    ("durum_wheat", [22]),
    ("barley", [21]),
    ("rye", [27]),
    ("oats", [28]),
    ("triticale", [205]),
    ("hulled_wheat", [30]),
    ("maize", [1, 12, 13]),
    ("sorghum_millet", [4, 29]),
    ("rice", [3]),
    ("pseudocereal", [39]),
    ("rapeseed", [31, 34]),
    ("sunflower", [6]),
    ("soy", [5]),
    ("flax_hemp", [32]),
    ("other_oilseed", [10, 33, 35, 38]),
    ("industrial_herbs", [2, 11, 14, 56, 57]),
    ("peas", [53]),
    ("beans", [42]),
    ("other_pulses", [51, 52]),
    ("potatoes", [43, 46]),
    ("sugar_beet", [41]),
    ("vegetables", _CDL_VEGETABLES),
    ("strawberries", [221]),
    ("temporary_grass", [37, 59, 60]),
    ("legume_fodder", [36, 58, 224]),
    ("vineyard", [69]),
    ("olive", [211]),
    ("citrus", _CDL_CITRUS),
    ("orchard_fruit", _CDL_ORCHARD),
    ("nuts", _CDL_NUTS),
    ("berries", _CDL_BERRIES),
    ("nursery", [70]),
    ("fallow", [61]),
]
# CDL codes -> coarse groups (names of COARSE). Sugarcane and "other tree crops" have a
# group but no fine class. Barley, durum and oats: CDL_SPRING_NORTH.
CDL_COARSE: list[tuple[str, list[int]]] = [
    ("winter_cereal", [24, 27]),
    ("spring_cereal", [23, 4, 29, 39]),
    ("maize", [1, 12, 13]),
    (
        "oilseed_industrial",
        [2, 5, 6, 10, 11, 14, 31, 32, 33, 34, 35, 38, 45, 56, 57],
    ),
    ("pulses", [42, 51, 52, 53]),
    ("root_vegetable", [41, 43, 46, 221, *_CDL_VEGETABLES]),
    ("grassland_fodder", [36, 37, 58, 59, 60, 224]),
    ("fruit_nut", [71, *_CDL_ORCHARD, *_CDL_NUTS, *_CDL_BERRIES, *_CDL_CITRUS]),
    ("vine_olive", [69, 211]),
    ("other_land", [3, 61, 70]),  # rice, fallow, nursery (HCAT3's groups)
]
# Spring cereals north of CDL_SPRING_NORTH_LAT (row centre latitude), coarse 255 south.
CDL_SPRING_NORTH: list[int] = [21, 22, 28]  # barley, durum wheat, oats
CDL_SPRING_NORTH_LAT = 42.0
# Named CDL codes with no fine class: the non-crop (NLCD-derived) classes, double crops
# and generic codes; sugarcane and other tree crops keep a coarse group.
CDL_IGNORED: list[int] = [
    25,  # other small grains
    26,  # double crop winter wheat / soybeans
    44,  # other crops
    45,  # sugarcane (coarse oilseed_industrial)
    62, 63, 64, 65,  # pasture/grass, forest, shrubland, barren (pre-2008 codes)
    71,  # other tree crops (coarse fruit_nut)
    81, 82, 83, 87, 88, 92,
    111, 112, 121, 122, 123, 124, 131, 141, 142, 143, 152, 176, 190, 195,
    225, 226, 228, *range(230, 242), 254,  # double crops
]  # fmt: skip
# Crop codes that are not annual: orchards, nuts, citrus, olives, vines, berries,
# Christmas trees, other tree crops, sugarcane and perennial forage / herbs / sod.
# Near a US-trees eval window only annual codes keep a label (cdl_side_labels
# ``near_us_trees``): that eval's labels are tree genera, which annual crops cannot
# reveal; tree crops (CDL_TREE_CROPS) could.
CDL_PERENNIAL: list[int] = [
    14, 36, 37, 45, 55, 56, 57, 58, 59, 60,
    66, 67, 68, 69, 70, 71, 72, 74, 75, 76, 77,
    204, 207, 210, 211, 212, 215, 217, 218, 220, 221, 223, 242, 250,
]  # fmt: skip
# The tree-crop codes the leakage review (research/v2_levers.md, critic section 4,
# build 2, rule L4) requires to be 255 within 2 km of a US-trees window; all perennial.
CDL_TREE_CROPS: list[int] = [66, 67, 70, 71, 74, 75, 76, 210, 218, 220, 223]


def _code_lut(
    groups: Iterable[tuple[str, list[int]]], classes: tuple[str, ...]
) -> np.ndarray:
    """``[256]`` uint8: each CDL code's class index in ``classes`` (255: none)."""
    lut = np.full(NUM_CDL_CODES, IGNORE, dtype=np.uint8)
    for name, codes in groups:
        index = classes.index(name)
        for code in codes:
            if code not in CDL_NAMES:
                raise ValueError(f"{name}: {code} is not a CDL code")
            if lut[code] != IGNORE:
                raise ValueError(f"CDL code {code} is in two classes")
            lut[code] = index
    return lut


def cdl_tables() -> dict[str, np.ndarray]:
    """Lookup tables indexed by raw CDL code (0..255).

    ``fine`` / ``coarse``: uint8 class index or 255 (``coarse`` south of
    :data:`CDL_SPRING_NORTH_LAT`); ``coarse_north``: the coarse groups north of it
    (barley, durum and oats spring cereals); ``crop``: bool, a code with a fine class;
    ``annual``: bool, a code with a fine or coarse class that is not
    :data:`CDL_PERENNIAL`.
    """
    fine = _code_lut(CDL_FINE, FINE_CLASSES)
    coarse = _code_lut(CDL_COARSE, COARSE_CLASSES)
    coarse_north = coarse.copy()
    for code in CDL_SPRING_NORTH:
        if coarse[code] != IGNORE:
            raise ValueError(f"CDL code {code} has a coarse group in both tables")
        coarse_north[code] = COARSE_CLASSES.index("spring_cereal")
    if not set(CDL_TREE_CROPS) <= set(CDL_PERENNIAL):
        raise ValueError("a tree-crop code is not in CDL_PERENNIAL")
    annual = (fine != IGNORE) | (coarse_north != IGNORE)
    annual[CDL_PERENNIAL] = False
    return {
        "fine": fine,
        "coarse": coarse,
        "coarse_north": coarse_north,
        "crop": fine != IGNORE,
        "annual": annual,
    }


def cdl_side_labels(
    codes: np.ndarray,
    lat: float | np.ndarray,
    near_us_trees: bool | np.ndarray = False,
) -> tuple[np.ndarray, np.ndarray]:
    """``(fine, coarse)`` uint8 labels of a raster of raw CDL codes (255: ignore).

    ``lat``: the row's latitude (a float, or one per leading-axis row), which picks
    the coarse table (:data:`CDL_SPRING_NORTH_LAT`). ``near_us_trees`` (a bool, or one
    per leading-axis row): the row is within the US-trees keep-out, where only annual
    codes keep a label (every perennial code, the tree crops among them, is 255).
    """
    t = cdl_tables()
    ids = np.asarray(codes)
    if ids.min(initial=0) < 0 or ids.max(initial=0) >= NUM_CDL_CODES:
        raise ValueError(f"CDL codes must be in [0, {NUM_CDL_CODES - 1}]")
    ids = ids.astype(np.int64)
    north = np.asarray(lat, dtype=np.float64) >= CDL_SPRING_NORTH_LAT
    if north.ndim:
        north = north.reshape(north.shape + (1,) * (ids.ndim - north.ndim))
    fine = t["fine"][ids]
    coarse = np.where(north, t["coarse_north"][ids], t["coarse"][ids]).astype(np.uint8)
    near = np.asarray(near_us_trees, dtype=bool)
    if near.ndim:
        near = near.reshape(near.shape + (1,) * (ids.ndim - near.ndim))
    drop = near & ~t["annual"][ids]
    if drop.any():
        fine = np.where(drop, IGNORE, fine).astype(np.uint8)
        coarse = np.where(drop, IGNORE, coarse).astype(np.uint8)
    return fine, coarse


def cdl_legend_records() -> list[dict[str, object]]:
    """Per named CDL code: its name, fine / coarse class (south, north) or None.

    For the side layer's ``meta.json``.
    """
    t = cdl_tables()

    def name(table: str, code: int, classes: tuple[str, ...]) -> str | None:
        k = int(t[table][code])
        return None if k == IGNORE else classes[k]

    return [
        {
            "cdl_code": code,
            "cdl_name": cdl_name,
            "fine": name("fine", code, FINE_CLASSES),
            "coarse": name("coarse", code, COARSE_CLASSES),
            "coarse_north": name("coarse_north", code, COARSE_CLASSES),
            "annual": bool(t["annual"][code]),
            "tree_crop": code in CDL_TREE_CROPS,
        }
        for code, cdl_name in sorted(CDL_NAMES.items())
    ]
