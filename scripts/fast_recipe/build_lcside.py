#!/usr/bin/env python3
r"""Build LCSIDE: a GLANCE-legend land-cover side layer for fast-recipe compact crop sets (CPU).

Lever A4a of ``research/v2_levers.md`` (fast-recipe folder), with the critic's rulings
L1 and L8. For every row of a compact crop set (``fr_c32``, ``fr_c64``, ``fr_c32x2``),
label each 10 m pixel of the row's stored window in the GLANCE (GLanCE) legend, from
the row's stored ESA WorldCover band (the gate) refined by a coarser map: CORINE Land
Cover 2018 (100 m) inside its coverage, else ESA CCI-LC 2015 (300 m). No model is
involved. Writes a side directory next to the sets (never inside them)::

    <out>/lcside.npy          (N, crop, crop, 1, 4) uint8   class index, 255 = ignore
    <out>/valid.npy           (N,) bool                     rows the loss may use
    <out>/stats/lcside_px.npz per-class pixel counts (overall, by region, per row)
    <out>/meta.json           parent build_id, legend, crosswalk, sources, masks, counts
    <out>/provenance/         a copy of this script

Channels (:data:`CHANNELS`; class lists below; 255 = ignore in every channel):

====  ==========  ========================================================================
chan  name        content
====  ==========  ========================================================================
0     glance_l2   GLanCE Level 2 (13 classes, codes 1..13 -> 0..12) + herbaceous_wetland
1     glance_l1   GLanCE Level 1 (7 classes, codes 1..7 -> 0..6); ``coarse_map`` of ch0
2     leaf_type   deciduous / evergreen / mixed: ch0 restricted to its three tree classes
3     leaf_form   broadleaf / needleleaf / mixed, on tree pixels
====  ==========  ========================================================================

The GLANCE eval scores 11 of the Level-2 classes (all but ice_snow and moss_lichen);
``herbaceous_wetland`` is an extension (GLanCE has wetland only as a modifier) whose
Level-1 class is herbaceous.

Crosswalk (written from class definitions only: the GLanCE legend, the CCI-LC LCCS
legend v2.0.7 and the CORINE nomenclature; ruling L8 of the critic review: no table here
was fitted to, or tuned against, any eval label; the WorldCover x CCI GLANCE oracle of
``research/v2_levers/landcover_trees`` is analysis-only and was not used):

* ``glance_l1`` is a function of WorldCover alone (:data:`WC_TO_L1`).
* ``glance_l2``: water, ice/snow and developed come from WorldCover alone (sharp 10 m
  classes a 100-300 m map cannot confirm), mangroves (WorldCover 95) are evergreen;
  every other class needs the secondary map (CORINE inside its coverage, else CCI) to
  name a compatible class: leaf type and bare type come from it (:data:`CCI_L2`,
  :data:`CLC_L2`), and shrub, grassland, agriculture, herbaceous wetland and
  moss/lichen need it to agree with WorldCover's life form. Where it does not, the pixel
  keeps its Level-1 label and ``glance_l2`` is 255.
* Phenology rules where the source names only the leaf form: CORINE 311 (broad-leaved)
  is deciduous and CORINE 313 (mixed) is mixed only in Koppen-Geiger Cf, D and E
  climates (no evergreen broadleaf forest there), else ignored; CORINE 312
  (coniferous) is evergreen unless CCI names needleleaved deciduous (80-82, Larix);
  CCI 90 (mixed leaf type) is mixed only in D and E climates. Soil has no source (CCI
  202 and 200 do not split sand from soil): it is never labelled.

Geometry (``build_osm_landuse.row_windows``): row ``r`` of a set is H5 sample ``s =
index/source_index[r]``; ``--grid`` (``research/eurolu_data/h5_sample_grid.npz``) gives
its UTM grid tile and 128 px subtile, so the window's top-left pixel is ``x0 = col*256 +
(sub%2)*128 + crop_hw[r,1]``, ``y0 = row*256 + (sub//2)*128 + crop_hw[r,0]`` (10 m
pixels of the zone, pixel row = -northing / 10). Each pixel centre is projected to
lon/lat (CCI, Koppen) and to EPSG:3035 (CORINE) and takes the nearest source pixel.

Validity (``valid.npy``; every channel of an invalid row is 255 in the array too):

* the window centre is within ``--usa-km`` (10) km of the United States (Natural Earth
  10m admin-0 ``USA``: CONUS, Alaska, Hawaii): LCMAP and US trees live there, and CDL
  already carries the NLCD leaf types;
* the row's 128 px H5 sample footprint is within ``--eval-km`` (2) km, box to box, of a
  window of any eval in the eval-distance layer (``--evaldist``, the 9-column
  ``<set>_evaldist`` of ``build_eval_distance.py``; m-eurosat has no geolocation, so no
  keep-out is applied for it);
* the row has no WorldCover band, or no labelled pixel.

Crop-class hygiene (EUCROP rule): on rows whose window centre is within ``--france-km``
(10) km of France (Natural Earth ``FRA``, overseas departments included) or whose 128 px
sample footprint overlaps a PASTIS S2 tile, every herbaceous label (glance_l1
herbaceous; glance_l2 grassland, agriculture, moss_lichen, herbaceous_wetland) is 255.

Usage (the repo venv has numpy, pyproj, rasterio, shapely, geopandas; nothing from the
repo package is imported)::

    build_lcside.py --set fr_c32=<parent dir>:<out dir> [--set ...] \
        --evaldist fr_c32=<parent>_evaldist [...] --cache-dir <dir> [--procs 48]

``--cache-dir`` holds uncompressed copies of the three rasters (``.npy``, read once).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import socket
import sys
import time
import uuid
from multiprocessing import get_context
from typing import Any

import numpy as np

FAST = "/weka/dfive-default/josiah/fast_recipe"
GRID = f"{FAST}/research/eurolu_data/h5_sample_grid.npz"
NATURAL_EARTH = f"{FAST}/research/eurolu_data/naturalearth/ne_10m_admin_0_countries.shp"
CCI_TIF = (
    f"{FAST}/research/v2_levers/landcover_trees/data/cci_lc_2015/"
    "ESACCI-LC-L4-LCCS-Map-300m-P1Y-2015-v2.0.7.tif"
)
CLC_TIF = (
    f"{FAST}/research/lcside/data/corine2018_eumap/"
    "lcv_landcover.clc_corine_c_100m_0..0cm_2018_eumap_epsg3035_v2020.tif"
)
KOPPEN_TIF = (
    f"{FAST}/research/envctx_data/koppen/1991_2020/koppen_geiger_0p00833333.tif"
)
FORMAT_VERSION = 1
LAYER = "lcside"
IGNORE = 255
SAMPLE_PX = 128
USA_KM = 10.0
EVAL_KM = 2.0
FRANCE_KM = 10.0

# --------------------------------------------------------------------------- legend

GLANCE_L2 = (
    "water",
    "ice_snow",
    "developed",
    "soil",
    "rock",
    "sand",
    "deciduous",
    "evergreen",
    "mixed",
    "shrub",
    "grassland",
    "agriculture",
    "moss_lichen",
    "herbaceous_wetland",
)
GLANCE_L1 = (
    "water",
    "ice_snow",
    "developed",
    "barren",
    "trees",
    "shrub",
    "herbaceous",
)
L2_TO_L1 = {
    "water": "water",
    "ice_snow": "ice_snow",
    "developed": "developed",
    "soil": "barren",
    "rock": "barren",
    "sand": "barren",
    "deciduous": "trees",
    "evergreen": "trees",
    "mixed": "trees",
    "shrub": "shrub",
    "grassland": "herbaceous",
    "agriculture": "herbaceous",
    "moss_lichen": "herbaceous",
    "herbaceous_wetland": "herbaceous",
}
COARSE_MAP = tuple(GLANCE_L1.index(L2_TO_L1[c]) for c in GLANCE_L2)
# The 11 Level-2 classes the GLANCE eval scores.
GLANCE_EVAL_CLASSES = (
    "water",
    "developed",
    "soil",
    "rock",
    "sand",
    "deciduous",
    "evergreen",
    "mixed",
    "shrub",
    "grassland",
    "agriculture",
)
LEAF_TYPE = ("deciduous", "evergreen", "mixed")
LEAF_FORM = ("broadleaf", "needleleaf", "mixed")
CHANNELS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "glance_l2",
        GLANCE_L2,
        "GLanCE Level 2: the 13 GLanCE classes (code k -> index k-1) + "
        "herbaceous_wetland (extension, Level 1 herbaceous)",
    ),
    ("glance_l1", GLANCE_L1, "GLanCE Level 1 (code k -> index k-1), WorldCover alone"),
    (
        "leaf_type",
        LEAF_TYPE,
        "glance_l2 restricted to its tree classes (deciduous / evergreen / mixed)",
    ),
    (
        "leaf_form",
        LEAF_FORM,
        "leaf form of tree pixels (broadleaf / needleleaf / mixed)",
    ),
)
HERBACEOUS_L2 = ("grassland", "agriculture", "moss_lichen", "herbaceous_wetland")
# GLanCE legend definitions (gee-community-catalog.org/projects/glance_training/).
GLANCE_DEFINITIONS = {
    "water": "Areas covered with water throughout the year: streams, canals, lakes, "
    "reservoirs, oceans",
    "ice_snow": "Land areas with snow and ice cover greater than 50% throughout the year",
    "developed": "Areas of intensive use; land covered with structures",
    "barren": "Natural soil, sand or rock where less than 10% of the area is vegetated",
    "soil": "Less than 10% vegetation and dominated by soil",
    "rock": "Less than 10% vegetation and dominated by rocks",
    "sand": "Less than 10% vegetation and dominated by beach/sand",
    "trees": "Tree cover greater than 30%",
    "deciduous": "Tree cover greater than 30% and all trees present are deciduous",
    "evergreen": "Tree cover greater than 30% and all trees present are evergreen",
    "mixed": "Tree cover greater than 30% and neither deciduous nor evergreen trees "
    "dominate",
    "shrub": "Less than 30% tree cover, total vegetation cover over 10% and shrub cover "
    "over 10%",
    "herbaceous": "Vegetation cover over 10%, tree cover under 30%, shrubs under 10%",
    "grassland": "Herbaceous land covered with grass",
    "agriculture": "Herbaceous land covered with cultivated cropland",
    "moss_lichen": "Herbaceous land covered with lichen and/or moss",
    "herbaceous_wetland": "Extension (not a GLanCE class; GLanCE records wetland as a "
    "modifier): WorldCover herbaceous wetland confirmed by a wetland class of the "
    "secondary map",
}

# ------------------------------------------------------------------- source legends

WORLDCOVER = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}
WC_TO_L1 = {
    10: "trees",
    95: "trees",
    20: "shrub",
    30: "herbaceous",
    40: "herbaceous",
    90: "herbaceous",
    100: "herbaceous",
    50: "developed",
    60: "barren",
    70: "ice_snow",
    80: "water",
}
# WorldCover classes whose Level-2 class needs no secondary map.
WC_L2_DIRECT = {80: "water", 70: "ice_snow", 50: "developed", 95: "evergreen"}
WC_FORM_DIRECT = {95: "broadleaf"}  # mangroves

CCI_LCCS = {
    0: "No data",
    10: "Cropland, rainfed",
    11: "Herbaceous cover",
    12: "Tree or shrub cover",
    20: "Cropland, irrigated or post-flooding",
    30: "Mosaic cropland (>50%) / natural vegetation (<50%)",
    40: "Mosaic natural vegetation (>50%) / cropland (<50%)",
    50: "Tree cover, broadleaved, evergreen, closed to open (>15%)",
    60: "Tree cover, broadleaved, deciduous, closed to open (>15%)",
    61: "Tree cover, broadleaved, deciduous, closed (>40%)",
    62: "Tree cover, broadleaved, deciduous, open (15-40%)",
    70: "Tree cover, needleleaved, evergreen, closed to open (>15%)",
    71: "Tree cover, needleleaved, evergreen, closed (>40%)",
    72: "Tree cover, needleleaved, evergreen, open (15-40%)",
    80: "Tree cover, needleleaved, deciduous, closed to open (>15%)",
    81: "Tree cover, needleleaved, deciduous, closed (>40%)",
    82: "Tree cover, needleleaved, deciduous, open (15-40%)",
    90: "Tree cover, mixed leaf type (broadleaved and needleleaved)",
    100: "Mosaic tree and shrub (>50%) / herbaceous cover (<50%)",
    110: "Mosaic herbaceous cover (>50%) / tree and shrub (<50%)",
    120: "Shrubland",
    121: "Shrubland, evergreen",
    122: "Shrubland, deciduous",
    130: "Grassland",
    140: "Lichens and mosses",
    150: "Sparse vegetation (tree, shrub, herbaceous cover) (<15%)",
    151: "Sparse tree (<15%)",
    152: "Sparse shrub (<15%)",
    153: "Sparse herbaceous cover (<15%)",
    160: "Tree cover, flooded, fresh or brakish water",
    170: "Tree cover, flooded, saline water",
    180: "Shrub or herbaceous cover, flooded, fresh/saline/brakish water",
    190: "Urban areas",
    200: "Bare areas",
    201: "Consolidated bare areas",
    202: "Unconsolidated bare areas",
    210: "Water bodies",
    220: "Permanent snow and ice",
}
# CORINE Land Cover nomenclature: raster grid code (1..44) -> (CLC code, name).
CLC = {
    1: (111, "Continuous urban fabric"),
    2: (112, "Discontinuous urban fabric"),
    3: (121, "Industrial or commercial units"),
    4: (122, "Road and rail networks and associated land"),
    5: (123, "Port areas"),
    6: (124, "Airports"),
    7: (131, "Mineral extraction sites"),
    8: (132, "Dump sites"),
    9: (133, "Construction sites"),
    10: (141, "Green urban areas"),
    11: (142, "Sport and leisure facilities"),
    12: (211, "Non-irrigated arable land"),
    13: (212, "Permanently irrigated land"),
    14: (213, "Rice fields"),
    15: (221, "Vineyards"),
    16: (222, "Fruit trees and berry plantations"),
    17: (223, "Olive groves"),
    18: (231, "Pastures"),
    19: (241, "Annual crops associated with permanent crops"),
    20: (242, "Complex cultivation patterns"),
    21: (
        243,
        "Land principally occupied by agriculture, with significant areas of natural "
        "vegetation",
    ),
    22: (244, "Agro-forestry areas"),
    23: (311, "Broad-leaved forest"),
    24: (312, "Coniferous forest"),
    25: (313, "Mixed forest"),
    26: (321, "Natural grasslands"),
    27: (322, "Moors and heathland"),
    28: (323, "Sclerophyllous vegetation"),
    29: (324, "Transitional woodland-shrub"),
    30: (331, "Beaches, dunes, sands"),
    31: (332, "Bare rocks"),
    32: (333, "Sparsely vegetated areas"),
    33: (334, "Burnt areas"),
    34: (335, "Glaciers and perpetual snow"),
    35: (411, "Inland marshes"),
    36: (412, "Peat bogs"),
    37: (421, "Salt marshes"),
    38: (422, "Salines"),
    39: (423, "Intertidal flats"),
    40: (511, "Water courses"),
    41: (512, "Water bodies"),
    42: (521, "Coastal lagoons"),
    43: (522, "Estuaries"),
    44: (523, "Sea and ocean"),
}
CLC_GRID = {code: grid for grid, (code, _) in CLC.items()}
CLC_NODATA = (48, 128)  # 999 NODATA; outside the CORINE area
KOPPEN = (
    "Af", "Am", "Aw", "BWh", "BWk", "BSh", "BSk", "Csa", "Csb", "Csc", "Cwa", "Cwb",
    "Cwc", "Cfa", "Cfb", "Cfc", "Dsa", "Dsb", "Dsc", "Dsd", "Dwa", "Dwb", "Dwc", "Dwd",
    "Dfa", "Dfb", "Dfc", "Dfd", "ET", "EF",
)  # fmt: skip
# Climates without evergreen broadleaf forest: Cf (temperate, no dry season), D, E.
KOPPEN_TEMPERATE = tuple(
    i + 1 for i, k in enumerate(KOPPEN) if k[:2] == "Cf" or k[0] in "DE"
)
KOPPEN_COLD = tuple(i + 1 for i, k in enumerate(KOPPEN) if k[0] in "DE")

# Rules that need the climate or CCI: tokens resolved in :func:`label_pixels`.
DECIDUOUS_IF_TEMPERATE = "deciduous if Koppen Cf/D/E, else ignore"
MIXED_IF_TEMPERATE = "mixed if Koppen Cf/D/E, else ignore"
MIXED_IF_COLD = "mixed if Koppen D/E, else ignore"
EVERGREEN_UNLESS_LARCH = (
    "evergreen, deciduous if CCI is 80/81/82 (needleleaved deciduous)"
)
DEFER_TO_CCI = "CORINE has no such class: use the CCI rule"
RULES = (
    DECIDUOUS_IF_TEMPERATE,
    MIXED_IF_TEMPERATE,
    MIXED_IF_COLD,
    EVERGREEN_UNLESS_LARCH,
    DEFER_TO_CCI,
)
RULE_CODE = {r: 240 + i for i, r in enumerate(RULES)}
DEFER = RULE_CODE[DEFER_TO_CCI]

# Secondary-map crosswalks: WorldCover class -> {secondary code -> Level-2 class or rule}.
# Pairs not listed are 255 (the secondary map does not confirm the life form, or does
# not name the subtype). WC_L2_DIRECT classes do not look at the secondary map.
CCI_L2: dict[int, dict[int, str]] = {
    10: {
        50: "evergreen",
        60: "deciduous",
        61: "deciduous",
        62: "deciduous",
        70: "evergreen",
        71: "evergreen",
        72: "evergreen",
        80: "deciduous",
        81: "deciduous",
        82: "deciduous",
        90: MIXED_IF_COLD,
        170: "evergreen",  # mangroves
    },
    20: {100: "shrub", 120: "shrub", 121: "shrub", 122: "shrub", 152: "shrub"},
    30: {110: "grassland", 130: "grassland"},
    40: {10: "agriculture", 11: "agriculture", 20: "agriculture", 30: "agriculture"},
    60: {201: "rock"},
    90: {180: "herbaceous_wetland"},
    100: {140: "moss_lichen"},
}
CLC_L2: dict[int, dict[int, str]] = {
    10: {311: DECIDUOUS_IF_TEMPERATE, 312: EVERGREEN_UNLESS_LARCH, 313: MIXED_IF_TEMPERATE},
    20: {322: "shrub", 323: "shrub", 324: "shrub"},
    30: {231: "grassland", 321: "grassland"},
    40: {211: "agriculture", 212: "agriculture", 213: "agriculture",
         241: "agriculture", 242: "agriculture", 243: "agriculture"},
    60: {331: "sand", 332: "rock"},
    90: {411: "herbaceous_wetland", 412: "herbaceous_wetland", 421: "herbaceous_wetland"},
    100: {code: DEFER_TO_CCI for code in CLC_GRID},  # no moss/lichen class in CORINE
}  # fmt: skip
CCI_FORM = {
    50: "broadleaf",
    60: "broadleaf",
    61: "broadleaf",
    62: "broadleaf",
    70: "needleleaf",
    71: "needleleaf",
    72: "needleleaf",
    80: "needleleaf",
    81: "needleleaf",
    82: "needleleaf",
    90: "mixed",
    170: "broadleaf",
}
CLC_FORM = {311: "broadleaf", 312: "needleleaf", 313: "mixed"}
LARCH_CCI = (80, 81, 82)
# Rough lon/lat box of the CORINE raster's data (EEA39 incl. Macaronesia): rows outside
# never read it.
CLC_LONLAT_BOX = (-32.0, 26.0, 46.0, 72.5)

BANNED_PRODUCTS = (
    "MCD12Q1 and derivatives",
    "ABoVE land-cover products",
    "GLanCE maps and training data",
    "GLC_FCS30 / GLC_FCS30D / GWL_FCS30",
    "CGLS-LC100",
    "LCMAP",
    "Annual NLCD",
    "LCMS",
    "Urban Atlas",
)


# --------------------------------------------------------------------------- crosswalk


def build_luts() -> dict[str, np.ndarray]:
    """Lookup tables ``[worldcover, code] -> class index / rule code / 255``.

    ``cci_l2`` and ``clc_l2`` are indexed by the CCI code and the CORINE grid code;
    ``wc_l1`` by the WorldCover code; ``cci_form`` / ``clc_form`` give the leaf form.
    """
    l2 = {name: i for i, name in enumerate(GLANCE_L2)}
    forms = {name: i for i, name in enumerate(LEAF_FORM)}

    def code(value: str) -> int:
        return RULE_CODE[value] if value in RULE_CODE else l2[value]

    wc_l1 = np.full(256, IGNORE, np.uint8)
    for w, c in WC_TO_L1.items():
        wc_l1[w] = GLANCE_L1.index(c)
    cci_l2 = np.full((256, 256), IGNORE, np.uint8)
    clc_l2 = np.full((256, 256), IGNORE, np.uint8)
    for w, table in CCI_L2.items():
        for k, v in table.items():
            cci_l2[w, k] = code(v)
    for w, table in CLC_L2.items():
        for c, v in table.items():
            clc_l2[w, CLC_GRID[c]] = code(v)
    for w, v in WC_L2_DIRECT.items():
        cci_l2[w, :] = l2[v]
        clc_l2[w, :] = l2[v]
    cci_form = np.full((256, 256), IGNORE, np.uint8)
    clc_form = np.full((256, 256), IGNORE, np.uint8)
    for k, v in CCI_FORM.items():
        cci_form[10, k] = forms[v]
    for c, v in CLC_FORM.items():
        clc_form[10, CLC_GRID[c]] = forms[v]
    for w, v in WC_FORM_DIRECT.items():
        cci_form[w, :] = forms[v]
        clc_form[w, :] = forms[v]
    return dict(
        wc_l1=wc_l1, cci_l2=cci_l2, clc_l2=clc_l2, cci_form=cci_form, clc_form=clc_form
    )


LUTS = build_luts()


def label_pixels(
    wc: np.ndarray, cci: np.ndarray, clc: np.ndarray, koppen: np.ndarray
) -> np.ndarray:
    """The four channels (``(..., 4)`` uint8) of pixels with these source codes.

    ``wc``: WorldCover code (0 = none); ``cci``: CCI-LC code; ``clc``: CORINE raster
    grid code (0, 48 or 128 = no CORINE, use CCI); ``koppen``: Koppen-Geiger class
    1..30 (0 = none). All the same shape.
    """
    wc = np.asarray(wc, np.uint8)
    cci = np.asarray(cci, np.uint8)
    clc = np.asarray(clc, np.uint8)
    koppen = np.asarray(koppen, np.uint8)
    has_clc = (clc >= 1) & (clc <= 44)
    l2 = np.where(has_clc, LUTS["clc_l2"][wc, clc], LUTS["cci_l2"][wc, cci])
    defer = l2 == DEFER
    l2[defer] = LUTS["cci_l2"][wc[defer], cci[defer]]
    temperate = np.isin(koppen, KOPPEN_TEMPERATE)
    cold = np.isin(koppen, KOPPEN_COLD)
    dec, evg, mix = (GLANCE_L2.index(c) for c in LEAF_TYPE)
    rule = l2 == RULE_CODE[DECIDUOUS_IF_TEMPERATE]
    l2[rule] = np.where(temperate[rule], dec, IGNORE)
    rule = l2 == RULE_CODE[MIXED_IF_TEMPERATE]
    l2[rule] = np.where(temperate[rule], mix, IGNORE)
    rule = l2 == RULE_CODE[MIXED_IF_COLD]
    l2[rule] = np.where(cold[rule], mix, IGNORE)
    rule = l2 == RULE_CODE[EVERGREEN_UNLESS_LARCH]
    l2[rule] = np.where(np.isin(cci[rule], LARCH_CCI), dec, evg)
    if ((l2 >= min(RULE_CODE.values())) & (l2 != IGNORE)).any():  # pragma: no cover
        raise AssertionError("unresolved crosswalk rule")
    l1 = LUTS["wc_l1"][wc]
    leaf_type = np.where((l2 >= dec) & (l2 <= mix), l2 - dec, IGNORE).astype(np.uint8)
    form = np.where(has_clc, LUTS["clc_form"][wc, clc], LUTS["cci_form"][wc, cci])
    return np.stack([l2, l1, leaf_type, form], axis=-1).astype(np.uint8)


def block_herbaceous(labels: np.ndarray) -> np.ndarray:
    """``labels`` with every herbaceous label set to 255 (crop-class hygiene)."""
    out = labels.copy()
    herb_l2 = np.isin(out[..., 0], [GLANCE_L2.index(c) for c in HERBACEOUS_L2])
    out[..., 0][herb_l2] = IGNORE
    out[..., 1][out[..., 1] == GLANCE_L1.index("herbaceous")] = IGNORE
    return out


def crosswalk_tables() -> dict[str, Any]:
    """The crosswalk, spelled out with source names (for ``meta.json``)."""

    def cci_name(k: int) -> str:
        return f"{k} {CCI_LCCS[k]}"

    def clc_name(c: int) -> str:
        return f"{c} {CLC[CLC_GRID[c]][1]}"

    def wc_name(w: int) -> str:
        return f"{w} {WORLDCOVER[w]}"

    return {
        "principle": (
            "glance_l1 = f(WorldCover). glance_l2: WorldCover alone for water, ice_snow, "
            "developed (and mangroves -> evergreen); every other class needs the "
            "secondary map (CORINE 2018 where it has data, else CCI-LC 2015) to name a "
            "compatible class: leaf type and bare type come from it; shrub, grassland, "
            "agriculture, herbaceous_wetland and moss_lichen need its agreement. Pairs "
            "not listed are 255 (pixel keeps its glance_l1 label). Nearest-pixel "
            "sampling at each 10 m pixel centre."
        ),
        "worldcover_to_glance_l1": {wc_name(w): c for w, c in WC_TO_L1.items()},
        "worldcover_direct_glance_l2": {wc_name(w): c for w, c in WC_L2_DIRECT.items()},
        "cci_to_glance_l2_by_worldcover": {
            wc_name(w): {cci_name(k): v for k, v in t.items()}
            for w, t in CCI_L2.items()
        },
        "corine_to_glance_l2_by_worldcover": {
            wc_name(w): (
                {clc_name(c): v for c, v in t.items()}
                if w != 100
                else "every CORINE class: " + DEFER_TO_CCI
            )
            for w, t in CLC_L2.items()
        },
        "leaf_form": {
            "worldcover 95 Mangroves": "broadleaf",
            "cci (on worldcover 10)": {cci_name(k): v for k, v in CCI_FORM.items()},
            "corine (on worldcover 10)": {clc_name(c): v for c, v in CLC_FORM.items()},
        },
        "rules": {
            "koppen_temperate (Cf, D, E)": [KOPPEN[i - 1] for i in KOPPEN_TEMPERATE],
            "koppen_cold (D, E)": [KOPPEN[i - 1] for i in KOPPEN_COLD],
            "why": (
                "CORINE 311/313 and CCI 90 name the leaf form, not the phenology. "
                "Broad-leaved forest is deciduous where the climate has no evergreen "
                "broadleaf forest (Cf, D, E; Europe's Cs/B/A zones hold holm and cork "
                "oak, laurel forest and eucalyptus); CCI's mixed class is called mixed "
                "only in D/E climates, where broadleaved trees are deciduous. Conifers "
                "are evergreen except Larix (CCI 80-82)."
            ),
            "tokens": list(RULES),
        },
        "never_labelled": {
            "soil": "no source class: CCI 200/202 do not split soil from sand",
            "sand outside CORINE": "CCI has no sand class",
        },
    }


# --------------------------------------------------------------------------- rasters


def raster_cache(cache_dir: str, name: str, tif: str) -> tuple[np.ndarray, dict]:
    """``tif`` band 1 as a memory-mapped ``.npy`` in ``cache_dir`` (built once)."""
    import rasterio

    os.makedirs(cache_dir, exist_ok=True)
    npy = os.path.join(cache_dir, f"{name}.npy")
    info_path = os.path.join(cache_dir, f"{name}.json")
    st = os.stat(tif)
    if os.path.exists(npy) and os.path.exists(info_path):
        info = json.load(open(info_path))
        if info["source"] == tif and info["size"] == st.st_size:
            return np.load(npy, mmap_mode="r"), info
    started = time.time()
    os.environ.setdefault("GDAL_NUM_THREADS", "16")
    with rasterio.open(tif) as ds:
        arr = ds.read(1)
        t = ds.transform
        info = dict(
            source=tif,
            size=st.st_size,
            crs=ds.crs.to_string(),
            transform=[t.a, t.b, t.c, t.d, t.e, t.f],
            shape=list(arr.shape),
            dtype=str(arr.dtype),
            nodata=ds.nodata,
        )
    info["sha256"] = sha256(tif)
    tmp = npy + f".tmp{os.getpid()}.npy"
    np.save(tmp, arr)
    os.replace(tmp, npy)
    info["seconds"] = round(time.time() - started, 1)
    save_json(info_path, info)
    del arr
    return np.load(npy, mmap_mode="r"), info


def sha256(path: str) -> str:
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def pixel_index(
    x: np.ndarray, y: np.ndarray, transform: list[float], shape: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row, col, inside) of points in a north-up raster (nearest pixel)."""
    a, _, c, _, e, f = transform
    col = np.floor((x - c) / a).astype(np.int64)
    row = np.floor((y - f) / e).astype(np.int64)
    inside = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    return np.clip(row, 0, shape[0] - 1), np.clip(col, 0, shape[1] - 1), inside


# --------------------------------------------------------------------------- regions

REGIONS = (
    "Europe",
    "CONUS",
    "Canada/Alaska",
    "LatAm",
    "Africa",
    "Oceania",
    "Asia/other",
)


def region_of(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Region index (:data:`REGIONS`) of each point.

    The lat/lon boxes of the landcover lens's ``eval_breakdown.py`` (first match wins),
    so the counts line up with its table of GLANCE eval points per region.
    """
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    out = np.full(lat.shape, REGIONS.index("Asia/other"), np.int8)
    boxes = (
        ("Oceania", (-50 <= lat) & (lat <= -10) & (110 <= lon) & (lon <= 180)),
        ("Africa", (-36 <= lat) & (lat < 34) & (-20 <= lon) & (lon <= 52)),
        ("LatAm", (-56 <= lat) & (lat < 24) & (-120 <= lon) & (lon <= -30)),
        ("Canada/Alaska", (lat > 50) & (-170 <= lon) & (lon <= -52)),
        ("CONUS", (24 <= lat) & (lat <= 50) & (-125 <= lon) & (lon <= -66)),
        ("Europe", (34 <= lat) & (lat <= 72) & (-25 <= lon) & (lon <= 45)),
    )
    for name, m in boxes:  # reverse priority: later boxes overwrite earlier ones
        out[m] = REGIONS.index(name)
    return out


# --------------------------------------------------------------------------- row masks


def masks_module() -> Any:
    """``build_osm_landuse`` (row windows, PASTIS footprints, ground buffers)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import build_osm_landuse

    return build_osm_landuse


def sample_footprints(win: dict, hw: np.ndarray) -> dict[str, np.ndarray]:
    """Centre and corners (lon/lat) of each row's 128 px H5 sample footprint."""
    from pyproj import Transformer

    x0 = win["x0"] - hw[:, 1]
    y0 = win["y0"] - hw[:, 0]
    n = len(x0)
    out = dict(
        lon=np.zeros(n), lat=np.zeros(n), corners_lon=np.zeros((n, 4)),
        corners_lat=np.zeros((n, 4)),
    )  # fmt: skip
    for e in np.unique(win["epsg"]):
        m = win["epsg"] == e
        tr = Transformer.from_crs(f"EPSG:{e}", "EPSG:4326", always_xy=True)
        lo, la = tr.transform(
            (x0[m] + SAMPLE_PX / 2) * 10.0, -(y0[m] + SAMPLE_PX / 2) * 10.0
        )
        out["lon"][m], out["lat"][m] = lo, la
        for k, (dx, dy) in enumerate(
            ((0, 0), (SAMPLE_PX, 0), (0, SAMPLE_PX), (SAMPLE_PX, SAMPLE_PX))
        ):
            lo, la = tr.transform((x0[m] + dx) * 10.0, -(y0[m] + dy) * 10.0)
            out["corners_lon"][m, k], out["corners_lat"][m, k] = lo, la
    return out


def country_buffer_mask(
    lon: np.ndarray, lat: np.ndarray, shp: str, adm0: str, km: float
) -> np.ndarray:
    """Points within ``km`` (ground distance) of a Natural Earth admin-0 country."""
    import geopandas as gpd
    import shapely

    ne = gpd.read_file(shp)[["ADM0_A3", "geometry"]]
    geom = ne[ne.ADM0_A3 == adm0].to_crs("EPSG:4326").geometry.union_all()
    grown = masks_module().buffer_ground_km(geom, km)
    shapely.prepare(grown)
    return shapely.contains_xy(grown, lon, lat)


def check_evaldist(path: str, parent_meta: dict, required: list[str]) -> dict:
    """The eval-distance layer's meta.json; checks parent, rows and columns."""
    meta = json.load(open(os.path.join(path, "meta.json")))
    if meta["parent_build_id"] != parent_meta["build_id"]:
        raise ValueError(f"{path}: parent_build_id {meta['parent_build_id']} != parent")
    if int(meta["num_rows"]) != int(parent_meta["num_rows"]):
        raise ValueError(
            f"{path}: {meta['num_rows']} rows, parent has {parent_meta['num_rows']}"
        )
    missing = [c for c in required if c not in meta["columns"]]
    if missing:
        raise ValueError(
            f"{path}: no column for {missing} (need the 9-column EVD-v2 layer)"
        )
    return meta


def load_evaldist(
    path: str, parent_meta: dict, required: list[str]
) -> tuple[np.ndarray, dict]:
    """The eval-distance layer of a set (:func:`check_evaldist`) and its array."""
    meta = check_evaldist(path, parent_meta, required)
    arr = np.load(os.path.join(path, meta["array"]["file"]), mmap_mode="r")
    return np.asarray(arr), meta


# --------------------------------------------------------------------------- workers

_G: dict[str, Any] = {}


def _transformer(src: int, dst: str) -> Any:
    from pyproj import Transformer

    key = (src, dst)
    cache = _G.setdefault("_tr", {})
    if key not in cache:
        cache[key] = Transformer.from_crs(f"EPSG:{src}", dst, always_xy=True)
    return cache[key]


def chunk_codes(rows: np.ndarray, s: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CCI, CORINE and Koppen codes ``(n, crop, crop)`` at the rows' pixel centres."""
    crop = s["crop"]
    n = len(rows)
    cci = np.zeros((n, crop, crop), np.uint8)
    clc = np.zeros((n, crop, crop), np.uint8)
    kop = np.zeros((n, crop, crop), np.uint8)
    off = np.arange(crop) + 0.5
    for e in np.unique(s["epsg"][rows]):
        sel = np.flatnonzero(s["epsg"][rows] == e)
        r = rows[sel]
        xs = (s["x0"][r][:, None, None] + off[None, None, :]) * 10.0
        ys = -(s["y0"][r][:, None, None] + off[None, :, None]) * 10.0
        xs, ys = (
            np.broadcast_to(xs, (len(r), crop, crop)),
            np.broadcast_to(ys, (len(r), crop, crop)),
        )
        lon, lat = _transformer(int(e), "EPSG:4326").transform(xs, ys)
        ri, ci, inside = pixel_index(
            lon, lat, _G["cci_info"]["transform"], _G["cci_info"]["shape"]
        )
        cci[sel] = np.where(inside, _G["cci"][ri, ci], 0)
        ri, ci, inside = pixel_index(
            lon, lat, _G["kop_info"]["transform"], _G["kop_info"]["shape"]
        )
        kop[sel] = np.where(inside, _G["kop"][ri, ci], 0)
        near = s["in_clc_box"][r]
        if near.any():
            sub = np.flatnonzero(near)
            ex, ny = _transformer(int(e), "EPSG:3035").transform(xs[sub], ys[sub])
            ri, ci, inside = pixel_index(
                ex, ny, _G["clc_info"]["transform"], _G["clc_info"]["shape"]
            )
            clc[sel[sub]] = np.where(inside, _G["clc"][ri, ci], 0)
    return cci, clc, kop


def work_chunk(args: tuple[str, int, int]) -> dict[str, Any]:
    """Label rows ``[start, stop)`` of a set, apply the masks, write them, count."""
    name, start, stop = args
    s = _G["sets"][name]
    rows = np.arange(start, stop)
    crop = s["crop"]
    wc = np.asarray(s["worldcover"][start:stop]).reshape(len(rows), crop, crop)
    cci, clc, kop = chunk_codes(rows, s)
    labels = label_pixels(wc, cci, clc, kop)  # (n, crop, crop, 4)
    status = s["status"][start:stop]  # 0 ok, else the mask that removes the row
    herb = s["herb_block"][start:stop] & (status == 0)
    nch = len(CHANNELS)
    ncls = [len(c[1]) for c in CHANNELS]
    nreg = len(REGIONS)
    removed = {
        m: [np.zeros(k, np.int64) for k in ncls] for m in range(len(_G["mask_names"]))
    }
    flat = labels.reshape(len(rows), -1, nch)
    for m in np.unique(status[status > 0]):
        sel = status == m
        for ch in range(nch):
            v = flat[sel, :, ch].ravel()
            removed[int(m)][ch] += np.bincount(v[v != IGNORE], minlength=ncls[ch])
    if herb.any():
        before = flat[herb]
        after = block_herbaceous(before)
        hm = _G["mask_names"].index("france_pastis_herbaceous")
        for ch in range(nch):
            v = before[..., ch][after[..., ch] != before[..., ch]]
            removed[hm][ch] += np.bincount(v, minlength=ncls[ch])
        flat[herb] = after
    flat[status > 0] = IGNORE
    labels = flat.reshape(labels.shape)
    out = np.load(s["out_npy"], mmap_mode="r+")
    out[start:stop, :, :, 0, :] = labels
    out.flush()
    del out
    reg = s["region"][start:stop].astype(np.int64)
    by_region = []
    row_px = np.zeros((len(rows), nch), np.int32)
    for ch in range(nch):
        v = flat[..., ch]
        ok = v != IGNORE
        idx = (reg[:, None] * ncls[ch] + v)[ok]
        by_region.append(
            np.bincount(idx, minlength=nreg * ncls[ch]).reshape(nreg, ncls[ch])
        )
        row_px[:, ch] = ok.sum(1)
    v0 = flat[..., 0].astype(np.int64)
    ok0 = v0 != IGNORE
    row_idx = np.broadcast_to(np.arange(len(rows))[:, None], v0.shape)
    row_l2 = np.bincount(
        (row_idx * ncls[0] + v0)[ok0], minlength=len(rows) * ncls[0]
    ).reshape(len(rows), ncls[0])
    # Source diagnostics: which secondary map labelled the row's tree pixels.
    has_clc = (clc >= 1) & (clc <= 44)
    tree = np.isin(wc, (10, 95))
    return dict(
        name=name,
        start=start,
        stop=stop,
        by_region=by_region,
        removed=removed,
        row_px=row_px,
        row_l2=row_l2.astype(np.uint16),
        clc_px=int(has_clc[status == 0].sum()),
        tree_px=int(tree[status == 0].sum()),
        tree_clc_px=int((tree & has_clc)[status == 0].sum()),
    )


# --------------------------------------------------------------------------- main


def save_json(path: str, obj: Any) -> None:
    """Write ``obj`` as JSON (atomically)."""
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def prepare_set(
    name: str,
    parent: str,
    out: str,
    evaldist: str,
    args: argparse.Namespace,
    grid: dict,
) -> dict[str, Any]:
    """Row geometry, masks and the output memmap of one set."""
    mm = masks_module()
    pmeta = json.load(open(os.path.join(parent, "meta.json")))
    n = int(pmeta["num_rows"])
    if args.limit_rows:
        n = min(n, args.limit_rows)
    win = mm.row_windows(parent, grid)
    hw = np.load(os.path.join(parent, "index", "crop_hw.npy")).astype(np.int64)
    if args.limit_rows:
        win = {k: (v[:n] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(hw) else v)
               for k, v in win.items()}  # fmt: skip
        hw = hw[:n]
    crop = int(pmeta["crop_px"])
    mods = [m["name"] for m in pmeta["modalities"]]
    present = np.load(os.path.join(parent, "index", "present.npy"), mmap_mode="r")
    if present.shape[1] != len(mods):
        raise ValueError(
            f"{parent}: present has {present.shape[1]} columns, {len(mods)} modalities"
        )
    has_wc = np.asarray(present[:n, mods.index("worldcover")])
    wc_mod = pmeta["modalities"][mods.index("worldcover")]
    if wc_mod["storage_dtype"] != "uint8" or wc_mod["shape_per_row"] != [
        crop,
        crop,
        1,
        1,
    ]:
        raise ValueError(f"{parent}: unexpected worldcover storage {wc_mod}")
    worldcover = np.load(os.path.join(parent, "worldcover.npy"), mmap_mode="r")

    windows = json.load(open(args.eval_windows))
    required = sorted(windows)
    dist, dmeta = load_evaldist(evaldist, pmeta, required)
    dist = dist[:n]
    cols = list(dmeta["columns"])
    near_eval = (dist <= args.eval_km).any(1)
    fp = sample_footprints(win, hw)
    t0 = time.time()
    in_usa = country_buffer_mask(
        win["lon"], win["lat"], args.naturalearth, "USA", args.usa_km
    )
    in_france = mm.france_mask(
        win["lon"], win["lat"], args.naturalearth, args.france_km
    )
    in_pastis, pastis_tiles = mm.pastis_mask(fp)
    print(f"{name}: country/PASTIS masks {time.time() - t0:.0f}s", flush=True)
    # Row status: the first mask (in this order) that removes the row.
    mask_names = [
        "ok",
        "usa_10km",
        "eval_2km",
        "no_worldcover",
        "france_pastis_herbaceous",
    ]
    status = np.zeros(n, np.int8)
    status[~has_wc] = mask_names.index("no_worldcover")
    status[near_eval] = mask_names.index("eval_2km")
    status[in_usa] = mask_names.index("usa_10km")
    herb_block = in_france | in_pastis
    lo0, la0, lo1, la1 = CLC_LONLAT_BOX
    in_clc_box = (
        (win["lon"] >= lo0)
        & (win["lon"] <= lo1)
        & (win["lat"] >= la0)
        & (win["lat"] <= la1)
    )

    os.makedirs(out, exist_ok=True)
    if any(os.scandir(out)):
        raise FileExistsError(f"{out} exists and is not empty")
    out_npy = os.path.join(out, f"{LAYER}.npy")
    arr = np.lib.format.open_memmap(
        out_npy, mode="w+", dtype=np.uint8, shape=(n, crop, crop, 1, len(CHANNELS))
    )
    del arr
    per_eval = {
        c: {
            "rows_within_km": int((dist[:, i] <= args.eval_km).sum()),
            "rows_within_km_outside_usa": int(
                ((dist[:, i] <= args.eval_km) & ~in_usa).sum()
            ),
        }
        for i, c in enumerate(cols)
    }
    return dict(
        name=name,
        parent=parent,
        out=out,
        out_npy=out_npy,
        pmeta=pmeta,
        dmeta=dmeta,
        evaldist=evaldist,
        n=n,
        crop=crop,
        epsg=win["epsg"][:n],
        x0=win["x0"][:n],
        y0=win["y0"][:n],
        lon=win["lon"][:n],
        lat=win["lat"][:n],
        worldcover=worldcover,
        status=status,
        herb_block=herb_block,
        in_clc_box=in_clc_box,
        region=region_of(win["lat"][:n], win["lon"][:n]),
        mask_names=mask_names,
        counts=dict(
            rows=n,
            usa_10km=int(in_usa.sum()),
            eval_2km=int(near_eval.sum()),
            eval_2km_outside_usa=int((near_eval & ~in_usa).sum()),
            no_worldcover=int((~has_wc).sum()),
            france_10km=int(in_france.sum()),
            pastis_footprint=int(in_pastis.sum()),
            pastis_footprint_outside_france=int((in_pastis & ~in_france).sum()),
            pastis_by_tile=pastis_tiles,
            herbaceous_blocked_rows_valid=int((herb_block & (status == 0)).sum()),
            per_eval=per_eval,
            max_window_centre_offset_deg=float(win["max_centre_offset_deg"]),
        ),
    )


def finish_set(
    s: dict, results: list[dict], args: argparse.Namespace, rasters: dict
) -> dict:
    """Write valid.npy, stats and meta.json of one set."""
    n = s["n"]
    nch = len(CHANNELS)
    ncls = [len(c[1]) for c in CHANNELS]
    by_region = [np.zeros((len(REGIONS), k), np.int64) for k in ncls]
    removed = {
        m: [np.zeros(k, np.int64) for k in ncls] for m in range(len(s["mask_names"]))
    }
    row_px = np.zeros((n, nch), np.int32)
    row_l2 = np.zeros((n, ncls[0]), np.uint16)
    clc_px = tree_px = tree_clc_px = 0
    for r in results:
        for ch in range(nch):
            by_region[ch] += r["by_region"][ch]
            for m in removed:
                removed[m][ch] += r["removed"][m][ch]
        row_px[r["start"] : r["stop"]] = r["row_px"]
        row_l2[r["start"] : r["stop"]] = r["row_l2"]
        clc_px += r["clc_px"]
        tree_px += r["tree_px"]
        tree_clc_px += r["tree_clc_px"]
    valid = (s["status"] == 0) & (row_px.max(1) > 0)
    np.save(os.path.join(s["out"], "valid.npy"), valid)
    os.makedirs(os.path.join(s["out"], "stats"), exist_ok=True)
    stats: dict[str, Any] = dict(
        build_id=np.array(s["build_id"]),
        num_rows=np.int64(n),
        regions=np.array(REGIONS),
        region=s["region"],
        lon=s["lon"].astype(np.float32),
        lat=s["lat"].astype(np.float32),
        row_status=s["status"],
        herbaceous_blocked=s["herb_block"],
        row_glance_l2_px=row_l2,
    )
    for ch, (cname, classes, _) in enumerate(CHANNELS):
        stats[f"{cname}_classes"] = np.array(classes)
        stats[f"{cname}_px"] = by_region[ch].sum(0)
        stats[f"{cname}_px_by_region"] = by_region[ch]
        stats[f"row_{cname}_px"] = row_px[:, ch]
    np.savez(os.path.join(s["out"], "stats", f"{LAYER}_px.npz"), **stats)

    def named(vec: np.ndarray, classes: tuple[str, ...]) -> dict[str, int]:
        return {c: int(v) for c, v in zip(classes, vec)}

    px_per_row = s["crop"] * s["crop"]
    summary: dict[str, Any] = {
        "valid_rows": int(valid.sum()),
        "valid_rows_by_region": {
            REGIONS[i]: int((valid & (s["region"] == i)).sum())
            for i in range(len(REGIONS))
        },
        "labelled_px_share_of_valid_rows": {
            cname: float(row_px[valid, ch].sum() / max(1, valid.sum() * px_per_row))
            for ch, (cname, _, _) in enumerate(CHANNELS)
        },
        "class_px": {
            cname: named(by_region[ch].sum(0), classes)
            for ch, (cname, classes, _) in enumerate(CHANNELS)
        },
        "class_px_by_region": {
            cname: {
                REGIONS[i]: named(by_region[ch][i], classes)
                for i in range(len(REGIONS))
            }
            for ch, (cname, classes, _) in enumerate(CHANNELS)
        },
        "class_rows_any_glance_l2": named((row_l2[valid] > 0).sum(0), GLANCE_L2),
        "corine_share_of_valid_px": float(clc_px / max(1, valid.sum() * px_per_row)),
        "tree_px_valid_rows": int(tree_px),
        "tree_px_with_corine": int(tree_clc_px),
    }
    masks = {
        "rules": {
            "usa_10km": f"row invalid: window centre within {args.usa_km:g} km (ground) of "
            "Natural Earth 10m admin-0 USA (CONUS, Alaska, Hawaii): LCMAP and US trees "
            "live there",
            "eval_2km": f"row invalid: 128 px sample footprint within {args.eval_km:g} km "
            "(box to box) of a window of any eval column of the eval-distance layer "
            f"({', '.join(s['dmeta']['columns'])}); m-eurosat: no geolocation, keep-out not "
            "applied",
            "no_worldcover": "row invalid: no stored WorldCover band (no gate)",
            "france_pastis_herbaceous": f"window centre within {args.france_km:g} km of "
            "Natural Earth FRA (overseas departments included) or 128 px sample footprint "
            "overlapping a PASTIS S2 tile (T30UXV, T31TFJ, T31TFM, T32ULU): every "
            "herbaceous label (glance_l1 herbaceous; glance_l2 "
            + ", ".join(HERBACEOUS_L2)
            + ") -> 255",
            "attribution": "a row hit by several row masks is counted under the first of "
            "usa_10km, eval_2km, no_worldcover",
            "array": "every channel of an invalid row is 255 in lcside.npy as well",
        },
        "counts": s["counts"],
        "rows_removed_exclusive": {
            m: int((s["status"] == i).sum())
            for i, m in enumerate(s["mask_names"])
            if i > 0
        },
        "label_px_removed": {
            s["mask_names"][m]: {
                cname: named(removed[m][ch], classes)
                for ch, (cname, classes, _) in enumerate(CHANNELS)
            }
            for m in removed
            if m > 0
        },
        "label_px_removed_glance_l2_total": {
            s["mask_names"][m]: int(removed[m][0].sum()) for m in removed if m > 0
        },
    }
    channels = [
        dict(
            channel=ch,
            name=cname,
            ignore=IGNORE,
            classes=list(classes),
            description=desc,
        )
        for ch, (cname, classes, desc) in enumerate(CHANNELS)
    ]
    meta = {
        "format_version": FORMAT_VERSION,
        "layer": LAYER,
        "build_id": s["build_id"],
        "parent_dir": os.path.abspath(s["parent"]),
        "parent_build_id": s["pmeta"]["build_id"],
        "num_rows": n,
        "crop_px": s["crop"],
        "array": {
            "file": f"{LAYER}.npy",
            "shape": [n, s["crop"], s["crop"], 1, len(CHANNELS)],
            "dtype": "uint8",
            "layout": "(row, h, w, 1, channel): class index per channel, 255 = ignore; "
            "same window as the parent's maps",
        },
        "valid": {
            "file": "valid.npy",
            "rule": "row not removed by usa_10km / eval_2km / no_worldcover, and at least "
            "one labelled pixel in some channel",
        },
        "ignore": IGNORE,
        "channels": channels,
        "fine_classes": list(GLANCE_L2),
        "coarse_classes": list(GLANCE_L1),
        "legend": {
            "ignore": IGNORE,
            "channels": {cname: list(classes) for cname, classes, _ in CHANNELS},
            "coarse_map": {
                "from": "glance_l2",
                "to": "glance_l1",
                "map": list(COARSE_MAP),
                "named": dict(L2_TO_L1),
                "note": "glance_l1 == map[glance_l2] wherever glance_l2 != 255",
            },
            "leaf_type": "leaf_type == glance_l2 - 6 where glance_l2 in (deciduous, "
            "evergreen, mixed), else 255",
            "glance_eval_classes": list(GLANCE_EVAL_CLASSES),
            "glance_l2_not_in_eval": ["ice_snow", "moss_lichen", "herbaceous_wetland"],
            "glance_codes": {
                "glance_l2": "GLanCE Level-2 code k (1..13) -> index k-1; index 13 "
                "herbaceous_wetland is an extension",
                "glance_l1": "GLanCE Level-1 code k (1..7) -> index k-1",
            },
            "definitions": GLANCE_DEFINITIONS,
            "never_labelled": ["soil"],
            "stats": f"stats/{LAYER}_px.npz: <channel>_px, <channel>_px_by_region, "
            "row_<channel>_px, row_glance_l2_px (per-row class pixel counts)",
        },
        "crosswalk": crosswalk_tables(),
        "sources": {
            "worldcover": "the parent set's stored worldcover band (ESA WorldCover 10 m, "
            "the #705 H5's worldcover modality; codes 10..100, 0 = none); CC BY 4.0",
            "cci_lc": {
                "file": rasters["cci"]["source"],
                "sha256": rasters["cci"]["sha256"],
                "product": "ESA CCI Land Cover 2015, v2.0.7, 300 m (LCCS legend)",
                "url": "https://dap.ceda.ac.uk/neodc/esacci/land_cover/data/land_cover_maps/v2.0.7/",
                "licence": "ESA CCI Land Cover licence (free use with citation: ESA Land "
                "Cover CCI project team; Defourny et al. 2017)",
            },
            "corine": {
                "file": rasters["clc"]["source"],
                "sha256": rasters["clc"]["sha256"],
                "product": "CORINE Land Cover 2018, raster 100 m, version V2020_20u1 "
                "(EEA / Copernicus Land Monitoring Service, DOI "
                "10.2909/960998c1-1870-4e82-8051-6485205ebbac), EPSG:3035, grid codes 1..44",
                "url": "https://s3.eu-central-1.wasabisys.com/eumap/lcv/"
                "lcv_landcover.clc_corine_c_100m_0..0cm_2018_eumap_epsg3035_v2020.tif "
                "(OpenGeoHub EU data cube copy of the CLMS raster)",
                "verified": "pixel-identical (120,713,103 of 120,713,103 px) to 56 blocks "
                "of the GEE asset COPERNICUS/CORINE/V20/100m/2018 cached at "
                "helios/dataset_creation/open_set_segmentation/raw/corine_land_cover/blocks",
                "licence": "Copernicus Land Monitoring Service data policy: full, open "
                "and free access (attribution: European Union, Copernicus Land "
                "Monitoring Service 2018, European Environment Agency)",
            },
            "koppen": {
                "file": rasters["kop"]["source"],
                "product": "Beck et al. (2023) Koppen-Geiger 1991-2020, 1 km",
                "licence": "CC BY 4.0",
            },
            "geometry": {
                "grid": args.grid,
                "rule": "x0 = col*256 + (sub%2)*128 + crop_hw[r,1], y0 = row*256 + "
                "(sub//2)*128 + crop_hw[r,0]; pixel centres projected with pyproj; nearest "
                "source pixel",
            },
            "eval_distance": {
                "dir": os.path.abspath(s["evaldist"]),
                "build_id": s["dmeta"]["build_id"],
                "columns": s["dmeta"]["columns"],
                "eval_windows": os.path.abspath(args.eval_windows),
                "km": args.eval_km,
                "m-eurosat": "no geolocation (placeholder points): keep-out not applied",
            },
        },
        "rulings": {
            "L8": "crosswalks written from class definitions only (GLanCE legend, CCI-LC "
            "LCCS legend v2.0.7, CORINE nomenclature, WorldCover v200 legend, Koppen "
            "climate classes); no table was fitted to, tuned against or checked on any "
            "eval label. The WorldCover x CCI GLANCE oracle of "
            "research/v2_levers/landcover_trees (53.1 -> 59.5) is analysis-only and its "
            "fitted lookup was not read",
            "banned_products_not_used": list(BANNED_PRODUCTS),
            "conus": "every United States row (CONUS, Alaska, Hawaii) is invalid",
            "eucrop_hygiene": masks["rules"]["france_pastis_herbaceous"],
        },
        "masks": masks,
        "summary": summary,
        "build": {
            "argv": sys.argv,
            "git_commit": args.git_commit,
            "script_sha256": sha256(os.path.abspath(__file__)),
            "host": socket.gethostname(),
            "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "seconds": round(time.time() - s["started"], 1),
            "procs": args.procs,
            "limit_rows": args.limit_rows,
        },
    }
    os.makedirs(os.path.join(s["out"], "provenance"), exist_ok=True)
    shutil.copy2(os.path.abspath(__file__), os.path.join(s["out"], "provenance"))
    save_json(os.path.join(s["out"], "meta.json"), meta)
    return meta


def check_output(s: dict) -> dict[str, Any]:
    """Re-read the written array: legend ranges, coarse consistency, masks."""
    arr = np.load(s["out_npy"], mmap_mode="r")
    valid = np.load(os.path.join(s["out"], "valid.npy"))
    out = {"rows_checked": 0, "bad_range": 0, "coarse_mismatch": 0, "leaf_mismatch": 0,
           "invalid_rows_with_labels": 0}  # fmt: skip
    coarse = np.array(list(COARSE_MAP) + [IGNORE] * (256 - len(COARSE_MAP)), np.uint8)
    ncls = [len(c[1]) for c in CHANNELS]
    step = 4096
    for a in range(0, s["n"], step):
        b = min(s["n"], a + step)
        x = np.asarray(arr[a:b, :, :, 0, :])
        for ch in range(len(CHANNELS)):
            v = x[..., ch]
            out["bad_range"] += int(((v >= ncls[ch]) & (v != IGNORE)).sum())
        l2, l1, lt = x[..., 0], x[..., 1], x[..., 2]
        has = l2 != IGNORE
        out["coarse_mismatch"] += int((coarse[l2[has]] != l1[has]).sum())
        tree = (l2 >= 6) & (l2 <= 8)
        out["leaf_mismatch"] += int((np.where(tree, l2 - 6, IGNORE) != lt).sum())
        inv = ~valid[a:b]
        out["invalid_rows_with_labels"] += int(
            (x[inv] != IGNORE).any(axis=(1, 2, 3)).sum()
        )
        out["rows_checked"] += b - a
    bad = {k: v for k, v in out.items() if k != "rows_checked" and v}
    if bad:
        raise AssertionError(f"{s['out']}: output check failed {bad}")
    return out


def main() -> None:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--set", action="append", required=True, help="name=<parent dir>:<out dir>"
    )
    p.add_argument(
        "--evaldist",
        action="append",
        default=[],
        help="name=<dir> (default <parent>_evaldist)",
    )
    p.add_argument("--eval-windows", default=f"{FAST}/datasets/eval_windows_v2.json")
    p.add_argument("--grid", default=GRID)
    p.add_argument("--naturalearth", default=NATURAL_EARTH)
    p.add_argument("--cci", default=CCI_TIF)
    p.add_argument("--corine", default=CLC_TIF)
    p.add_argument("--koppen", default=KOPPEN_TIF)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--procs", type=int, default=48)
    p.add_argument("--chunk-px", type=int, default=2_000_000, help="pixels per task")
    p.add_argument("--usa-km", type=float, default=USA_KM)
    p.add_argument("--eval-km", type=float, default=EVAL_KM)
    p.add_argument("--france-km", type=float, default=FRANCE_KM)
    p.add_argument(
        "--limit-rows", type=int, default=0, help="first k rows only (test runs)"
    )
    p.add_argument("--git-commit", default="unknown")
    args = p.parse_args()

    evaldist = dict(e.split("=", 1) for e in args.evaldist)
    sets = []
    for spec in args.set:
        name, dirs = spec.split("=", 1)
        parent, out = dirs.split(":", 1)
        sets.append(
            (name, parent, out, evaldist.get(name, parent.rstrip("/") + "_evaldist"))
        )
    required = sorted(json.load(open(args.eval_windows)))
    for _, parent, out, ed in sets:
        if os.path.exists(out) and any(os.scandir(out)):
            raise FileExistsError(f"{out} exists and is not empty")
        # Fail before writing anything if an eval-distance layer is not ready.
        check_evaldist(ed, json.load(open(os.path.join(parent, "meta.json"))), required)

    t0 = time.time()
    rasters = {}
    for key, tif in (("cci", args.cci), ("clc", args.corine), ("kop", args.koppen)):
        _G[key], rasters[key] = raster_cache(args.cache_dir, key, tif)
        _G[f"{key}_info"] = rasters[key]
        print(
            f"raster {key}: {rasters[key]['shape']} ({time.time() - t0:.0f}s)",
            flush=True,
        )
    grid = dict(np.load(args.grid))
    _G["sets"] = {}
    for name, parent, out, ed in sets:
        s = prepare_set(name, parent, out, ed, args, grid)
        s["build_id"] = uuid.uuid4().hex
        s["started"] = time.time()
        _G["sets"][name] = s
        _G["mask_names"] = s["mask_names"]
        print(f"{name}: {s['n']} rows, masks {s['counts']['usa_10km']} usa, "
              f"{s['counts']['eval_2km']} eval, {s['counts']['no_worldcover']} no wc", flush=True)  # fmt: skip
    for name, _, _, _ in sets:
        s = _G["sets"][name]
        step = max(64, args.chunk_px // (s["crop"] * s["crop"]))
        tasks = [(name, a, min(s["n"], a + step)) for a in range(0, s["n"], step)]
        results = []
        with get_context("fork").Pool(args.procs) as pool:
            for i, r in enumerate(pool.imap_unordered(work_chunk, tasks)):
                results.append(r)
                if (i + 1) % max(1, len(tasks) // 20) == 0:
                    print(
                        f"{name}: {i + 1}/{len(tasks)} chunks ({time.time() - s['started']:.0f}s)",
                        flush=True,
                    )
        meta = finish_set(s, results, args, rasters)
        check = check_output(s)
        meta["checks"] = check
        save_json(os.path.join(s["out"], "meta.json"), meta)
        print(f"{name}: valid {meta['summary']['valid_rows']} rows, checks {check}, "
              f"{time.time() - s['started']:.0f}s", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
