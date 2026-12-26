"""Unit tests of the LCSIDE crosswalk (``scripts/fast_recipe/build_lcside.py``).

The crosswalk is written from class definitions (GLanCE, CCI-LC LCCS, CORINE,
WorldCover); these tests pin its rules on hand-made pixels and check the legend's
internal consistency (coarse map, leaf-type channel, reachable classes).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
sys.path.insert(0, str(FAST_RECIPE))

import build_lcside as lc  # noqa: E402

L2 = {c: i for i, c in enumerate(lc.GLANCE_L2)}
L1 = {c: i for i, c in enumerate(lc.GLANCE_L1)}
FORM = {c: i for i, c in enumerate(lc.LEAF_FORM)}
IGN = lc.IGNORE
NO_CLC = 128  # outside the CORINE raster
CFB, CSA, DFB, AW = (lc.KOPPEN.index(k) + 1 for k in ("Cfb", "Csa", "Dfb", "Aw"))


def clc(code: int) -> int:
    """CORINE raster grid code of a CLC code."""
    return lc.CLC_GRID[code]


def one(wc: int, cci: int, clc_grid: int = NO_CLC, koppen: int = CFB) -> tuple:
    """(glance_l2, glance_l1, leaf_type, leaf_form) of a single pixel."""
    out = lc.label_pixels(
        np.array([wc]), np.array([cci]), np.array([clc_grid]), np.array([koppen])
    )
    return tuple(int(v) for v in out[0])


@pytest.mark.parametrize(
    ("cci", "l2", "form"),
    [
        (50, "evergreen", "broadleaf"),
        (60, "deciduous", "broadleaf"),
        (62, "deciduous", "broadleaf"),
        (70, "evergreen", "needleleaf"),
        (80, "deciduous", "needleleaf"),  # Larix
        (170, "evergreen", "broadleaf"),  # mangroves
    ],
)
def test_cci_leaf_type_on_worldcover_trees(cci: int, l2: str, form: str) -> None:
    """CCI names leaf type and form; WorldCover tree is the gate."""
    assert one(10, cci) == (L2[l2], L1["trees"], L2[l2] - L2["deciduous"], FORM[form])


def test_cci_mixed_only_in_cold_climates() -> None:
    """CCI 90 names the leaf form only: mixed phenology only in D/E climates."""
    assert one(10, 90, koppen=DFB) == (L2["mixed"], L1["trees"], 2, FORM["mixed"])
    assert one(10, 90, koppen=CFB) == (IGN, L1["trees"], IGN, FORM["mixed"])
    assert one(10, 90, koppen=AW) == (IGN, L1["trees"], IGN, FORM["mixed"])


def test_tree_without_a_tree_class_keeps_only_level1() -> None:
    """WorldCover tree on a CCI non-tree pixel (or 160, flooded) has no leaf type."""
    for cci in (10, 30, 100, 130, 160, 190, 210):
        assert one(10, cci) == (IGN, L1["trees"], IGN, IGN), cci


def test_corine_overrides_cci_with_climate_rules() -> None:
    """CORINE (where present) wins; 311/313 phenology depends on the climate."""
    assert one(10, 50, clc(311), CFB) == (
        L2["deciduous"],
        L1["trees"],
        0,
        FORM["broadleaf"],
    )
    assert one(10, 60, clc(311), CSA) == (IGN, L1["trees"], IGN, FORM["broadleaf"])
    assert one(10, 60, clc(313), DFB) == (L2["mixed"], L1["trees"], 2, FORM["mixed"])
    assert one(10, 60, clc(313), CSA) == (IGN, L1["trees"], IGN, FORM["mixed"])
    assert one(10, 70, clc(312), CSA) == (
        L2["evergreen"],
        L1["trees"],
        1,
        FORM["needleleaf"],
    )
    assert one(10, 81, clc(312), DFB) == (
        L2["deciduous"],
        L1["trees"],
        0,
        FORM["needleleaf"],
    )
    # A CORINE non-forest class does not fall back to CCI.
    assert one(10, 60, clc(211), CFB) == (IGN, L1["trees"], IGN, IGN)
    # CORINE no-data (48) and outside (128 / 0) use CCI.
    for grid in (0, 48, 128):
        assert one(10, 60, grid, CSA)[0] == L2["deciduous"]


def test_life_form_agreement() -> None:
    """Shrub, grassland, agriculture, wetland need the secondary map to agree."""
    assert one(20, 120) == (L2["shrub"], L1["shrub"], IGN, IGN)
    assert one(20, 130) == (IGN, L1["shrub"], IGN, IGN)
    assert one(20, 0, clc(323)) == (L2["shrub"], L1["shrub"], IGN, IGN)
    assert one(30, 130) == (L2["grassland"], L1["herbaceous"], IGN, IGN)
    assert one(30, 120) == (IGN, L1["herbaceous"], IGN, IGN)
    assert one(30, 0, clc(231)) == (L2["grassland"], L1["herbaceous"], IGN, IGN)
    assert one(40, 10) == (L2["agriculture"], L1["herbaceous"], IGN, IGN)
    assert one(40, 0, clc(221)) == (IGN, L1["herbaceous"], IGN, IGN)  # vineyards
    assert one(90, 180) == (L2["herbaceous_wetland"], L1["herbaceous"], IGN, IGN)
    assert one(90, 0, clc(412)) == (
        L2["herbaceous_wetland"],
        L1["herbaceous"],
        IGN,
        IGN,
    )


def test_moss_defers_to_cci_inside_corine() -> None:
    """CORINE has no moss/lichen class: WorldCover moss uses CCI 140 everywhere."""
    assert one(100, 140, clc(333)) == (L2["moss_lichen"], L1["herbaceous"], IGN, IGN)
    assert one(100, 130, clc(333)) == (IGN, L1["herbaceous"], IGN, IGN)


def test_bare_type() -> None:
    """Rock from CCI 201 / CORINE 332, sand from CORINE 331; soil never."""
    assert one(60, 201) == (L2["rock"], L1["barren"], IGN, IGN)
    assert one(60, 202) == (IGN, L1["barren"], IGN, IGN)
    assert one(60, 200) == (IGN, L1["barren"], IGN, IGN)
    assert one(60, 0, clc(331)) == (L2["sand"], L1["barren"], IGN, IGN)
    assert one(60, 201, clc(332)) == (L2["rock"], L1["barren"], IGN, IGN)


def test_worldcover_direct_classes_ignore_the_secondary_map() -> None:
    """Water, snow, built-up and mangroves do not look at CCI or CORINE."""
    for cci, grid in ((0, NO_CLC), (10, NO_CLC), (50, clc(523)), (210, clc(111))):
        assert one(80, cci, grid) == (L2["water"], L1["water"], IGN, IGN)
        assert one(70, cci, grid) == (L2["ice_snow"], L1["ice_snow"], IGN, IGN)
        assert one(50, cci, grid) == (L2["developed"], L1["developed"], IGN, IGN)
        assert one(95, cci, grid) == (
            L2["evergreen"],
            L1["trees"],
            1,
            FORM["broadleaf"],
        )


def test_no_worldcover_is_ignored() -> None:
    """WorldCover 0 (no data) gives 255 in every channel."""
    for cci in (0, 50, 130):
        assert one(0, cci) == (IGN, IGN, IGN, IGN)


def test_exhaustive_consistency() -> None:
    """Over every source code combination: ranges, coarse map, leaf channel, reach."""
    wcs = np.array([0, *lc.WORLDCOVER])
    ccis = np.array(sorted(lc.CCI_LCCS))
    clcs = np.array([0, 48, 128, *lc.CLC])
    kops = np.arange(0, 31)
    w, k, c, z = (a.ravel() for a in np.meshgrid(wcs, ccis, clcs, kops, indexing="ij"))
    out = lc.label_pixels(w, k, c, z)
    for ch, (_, classes, _) in enumerate(lc.CHANNELS):
        v = out[:, ch]
        assert ((v < len(classes)) | (v == IGN)).all()
    l2, l1, lt, form = out.T
    has = l2 != IGN
    assert (np.array(lc.COARSE_MAP)[l2[has]] == l1[has]).all()
    tree = (l2 >= L2["deciduous"]) & (l2 <= L2["mixed"])
    assert (lt[tree] == l2[tree] - L2["deciduous"]).all()
    assert (lt[~tree] == IGN).all()
    # Leaf form only on tree pixels (Level 1 trees).
    assert (l1[form != IGN] == L1["trees"]).all()
    # Level 1 depends on WorldCover alone.
    for wc in wcs:
        assert len(np.unique(l1[w == wc])) == 1
    reached = {lc.GLANCE_L2[i] for i in np.unique(l2[has])}
    assert reached == set(lc.GLANCE_L2) - {"soil"}


def test_block_herbaceous() -> None:
    """Crop-class hygiene removes every herbaceous label and nothing else."""
    w = np.array([10, 20, 30, 40, 60, 80, 90, 100])
    k = np.array([60, 120, 130, 10, 201, 210, 180, 140])
    out = lc.label_pixels(w, k, np.full(8, NO_CLC), np.full(8, DFB))
    blocked = lc.block_herbaceous(out)
    herb = np.isin(w, (30, 40, 90, 100))
    assert (blocked[herb][:, :2] == IGN).all()
    assert (blocked[~herb] == out[~herb]).all()
    assert (blocked[:, 2:] == out[:, 2:]).all()


def test_legend_tables_use_known_codes() -> None:
    """Every crosswalk key is a real code of its legend (no typos)."""
    for w, table in lc.CCI_L2.items():
        assert w in lc.WORLDCOVER
        assert set(table) <= set(lc.CCI_LCCS)
    for w, table in lc.CLC_L2.items():
        assert w in lc.WORLDCOVER
        assert set(table) <= set(lc.CLC_GRID)
    assert set(lc.CCI_FORM) <= set(lc.CCI_LCCS)
    assert set(lc.CLC_FORM) <= set(lc.CLC_GRID)
    assert set(lc.WC_TO_L1) == set(lc.WORLDCOVER)
    assert len(lc.COARSE_MAP) == len(lc.GLANCE_L2)
    assert set(lc.GLANCE_EVAL_CLASSES) <= set(lc.GLANCE_L2)


def test_region_boxes() -> None:
    """Region boxes follow eval_breakdown.py's first-match order."""
    pts = {
        "Europe": (48.0, 10.0),
        "CONUS": (40.0, -100.0),
        "Canada/Alaska": (60.0, -110.0),
        "LatAm": (-10.0, -60.0),
        "Africa": (0.0, 20.0),
        "Oceania": (-25.0, 135.0),
        "Asia/other": (35.0, 105.0),
    }
    lat = np.array([p[0] for p in pts.values()])
    lon = np.array([p[1] for p in pts.values()])
    got = [lc.REGIONS[i] for i in lc.region_of(lat, lon)]
    assert got == list(pts)
    # Turkey (inside the Europe box, lon <= 45) and North Africa (lat < 34).
    got = lc.region_of(np.array([39.0, 33.0]), np.array([35.0, 10.0]))
    assert [lc.REGIONS[i] for i in got] == ["Europe", "Africa"]
