"""Unit tests for the TROPICS-PALM builders (``scripts/fast_recipe/build_tropics*.py``).

The OSM tag classes, the per-pixel label precedence, the window choice and the open-set
slug refusals; no data on disk is read.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
sys.path.insert(0, str(FAST_RECIPE))

import build_tropics as bt  # noqa: E402
import build_tropics_osm as bo  # noqa: E402

F = bt.FINE_INDEX


def test_legends_agree() -> None:
    """The OSM script's class list is the side layer's fine legend."""
    assert bo.FINE_CLASSES == bt.FINE_CLASSES
    assert sorted(bo.BURN_ORDER) == list(range(len(bt.FINE_CLASSES)))
    lg = bt.legend()
    assert [c["name"] for c in lg["channels"]] == ["palm", "palm_any", "fine", "crop"]
    coarse = lg["channels"][bt.CH_FINE]["coarse"]
    assert len(coarse["map"]) == len(bt.FINE_CLASSES)
    assert max(coarse["map"]) < len(coarse["classes"])


@pytest.mark.parametrize(
    "tags, want",
    [
        ({"landuse": "orchard", "trees": "oil_palms"}, "oil_palm"),
        ({"landuse": "farmland", "crop": "kelapa sawit"}, "oil_palm"),
        ({"landuse": "orchard", "trees": "coconut_palms"}, "coconut"),
        ({"landuse": "orchard", "trees": "cacao_trees"}, "cocoa"),
        ({"landuse": "plantation", "crop": "rubber"}, "rubber"),
        ({"landuse": "orchard", "crop": "tea"}, "tea"),
        ({"landuse": "forest", "trees": "teak"}, "timber_plantation"),
        ({"landuse": "orchard", "trees": "areca_palms"}, "other_tree_plantation"),
        ({"landuse": "farmland", "crop": "rice"}, "rice"),
        ({"landuse": "farmland"}, "other_cropland"),
        ({"natural": "wood"}, "forest"),
        ({"landuse": "residential"}, "built"),
        ({"natural": "water"}, "water"),
        ({"natural": "wetland", "wetland": "mangrove"}, "wetland"),
        ({"landuse": "orchard"}, None),  # tree crop of unknown type
        ({"landuse": "forest"}, None),  # a designation, not a cover
        ({"landuse": "orchard", "trees": "palms"}, None),  # oil palm or coconut?
        ({"landuse": "orchard", "crop": "oil_palm;rubber"}, None),  # mixed
        ({"landuse": "forest", "crop": "rice"}, None),  # field crop on a forest
    ],
)
def test_osm_classes(tags: dict, want: str | None) -> None:
    """Sub-type values and cover tags map to the fine legend (or nothing)."""
    cls, _ = bo.classify(tags)
    assert cls == (None if want is None else F[want])


def test_banned_slugs() -> None:
    """Eval-derived and eval-copy slugs are refused; the three used ones are not."""
    for slug in (
        "concept:oil_palm_industrial",
        "olmoearth_tolbi_agroforestry",
        "olmoearth_fields_of_the_world",
        "descals_global_oil_palm_extent_planting_year",
        "sdpt_v2_spatial_database_of_planted_trees",
        "cropharvest",
        "ethiopian_crop_type_2020_ethct2020",
    ):
        assert bt.banned_slug(slug), slug
    for slug in bt.OPEN_SET_SLUGS:
        assert bt.banned_slug(slug) is None


def _full(v: int) -> np.ndarray:
    return np.full((bt.SAMPLE_PX, bt.SAMPLE_PX), v)


def test_label_precedence() -> None:
    """Open-set > Danylo > OSM; conflicts and stale negatives are 255."""
    dan = _full(0).astype(np.int16)
    dan[:10] = 30  # palm first detected 2010
    dan[10:20] = 37  # 2017
    osm = _full(bt.IGNORE).astype(np.uint8)
    osm[5:8] = F["rubber"]  # OSM rubber on Danylo palm: conflict
    osm[30:40] = F["oil_palm"]  # OSM palm where Danylo maps none: conflict
    osm[50:60] = F["coconut"]  # coconut where Danylo maps none: not palm
    conc = np.zeros(dan.shape, bool)
    conc[:3] = True
    oset = _full(bt.OPEN_SET_NODATA).astype(np.int64)
    oset[100:110] = 1157  # ForestNet small-scale oil palm
    oset[110:115] = 2999  # rubber map non-rubber: unknown, other sources stand
    lab, _ = bt.combine_labels(2016, dan, conc, osm, oset)
    palm, pany, fine = lab[..., 0], lab[..., 1], lab[..., 2]
    assert (pany[:3] == 1).all() and (palm[:3] == 1).all()  # palm in a concession
    assert (pany[3:5] == 1).all() and (palm[3:5] == bt.IGNORE).all()  # type unknown
    assert (pany[5:8] == bt.IGNORE).all() and (fine[5:8] == bt.IGNORE).all()
    assert (pany[10:20] == bt.IGNORE).all()  # detected 2017, imagery 2016: too young
    assert (pany[30:40] == bt.IGNORE).all()
    assert (pany[50:60] == 0).all() and (fine[50:60] == F["coconut"]).all()
    assert (pany[100:110] == 1).all() and (palm[100:110] == 2).all()
    assert (pany[110:115] == 0).all()  # Danylo's negative stands
    assert (lab[..., 3] == bt.IGNORE).all()
    # After 2019 Danylo gives no negatives.
    lab, _ = bt.combine_labels(2022, dan, None, None, None)
    assert (lab[60:, :, 1] == bt.IGNORE).all() and (lab[:10, :, 1] == 1).all()


def test_best_windows() -> None:
    """Highest-score windows first, never overlapping, each with enough labels."""
    score = np.zeros((bt.SAMPLE_PX, bt.SAMPLE_PX))
    score[0:32, 0:32] = 2
    score[40:72, 40:72] = 1
    labelled = score > 0
    wins = bt.best_windows(score, labelled, 3)
    assert wins[:2] == [(0, 0), (40, 40)]
    for i, (h, w) in enumerate(wins):
        for h2, w2 in wins[i + 1 :]:
            assert abs(h - h2) >= 32 or abs(w - w2) >= 32
    assert bt.best_windows(np.zeros_like(score), np.zeros_like(labelled), 2) == []
