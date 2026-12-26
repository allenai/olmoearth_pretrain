"""Tests of the CDL -> EUCROP legend table and the CDL-DENSE / E-US-A builder (CPU).

``eucrop_legend.cdl_tables`` maps USDA Cropland Data Layer crop codes into the shared
EuroCrops legend (non-crop codes 255); ``scripts/fast_recipe/build_cdl_dense.py`` builds
``eucrop`` side layers from it, for the main sets' US rows (E-US-A) and for crop-dense
extra-row sets (CDL-DENSE). The EuroCrops tables and every training code path are
unchanged: the new sets are opt-in through the existing ``FR_LEAN_EXTRA_ROWS`` /
``FR_EUCROP_DIR`` options.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from olmoearth_pretrain.train.lean import eucrop_legend as legend
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from olmoearth_pretrain.train.lean.eucrop import EUCROP, check_legend
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    compact_dir,
    write_compact_set,
)
from tests.unit.train.test_lean_eucrop import extra_loader, source

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
sys.path.insert(0, str(FAST_RECIPE))

import build_cdl_dense as builder  # noqa: E402

# sha256 of eucrop_legend.tables() (keys sorted, arrays' bytes) before the CDL table
# existed (josiah/fast-recipe 43d8b934a): the EuroCrops side labels are unchanged.
EUROCROPS_TABLES_SHA256 = (
    "0a7c307f6bc1174cd45644267dfe531bcb899117e7b56dbe4d101daffcc1242d"
)


def tables_digest() -> str:
    """sha256 of the HCAT3 lookup tables (keys sorted)."""
    t = legend.tables()
    h = hashlib.sha256()
    for key in sorted(t):
        h.update(key.encode())
        h.update(np.ascontiguousarray(t[key]).tobytes())
    return h.hexdigest()


def test_eurocrops_tables_unchanged() -> None:
    """The HCAT3 tables and the class lists are bitwise the ones before the CDL table."""
    assert tables_digest() == EUROCROPS_TABLES_SHA256
    assert len(legend.FINE_CLASSES) == 42 and len(legend.COARSE_CLASSES) == 10
    assert legend.FINE_CLASSES[:3] == ("soft_wheat", "durum_wheat", "barley")
    assert legend.COARSE_CLASSES[-1] == "other_land"


def test_cdl_lut_covers_every_named_code() -> None:
    """Every named CDL code has a fine class or is listed as ignored, never both."""
    t = legend.cdl_tables()
    mapped = set(np.flatnonzero(t["fine"] != legend.IGNORE).tolist())
    ignored = set(legend.CDL_IGNORED)
    named = set(legend.CDL_NAMES)
    assert mapped | ignored == named
    assert not mapped & ignored
    # Unnamed codes (and 0, background) are 255 in every table.
    for code in set(range(256)) - named:
        for key in ("fine", "coarse", "coarse_north"):
            assert t[key][code] == legend.IGNORE, (key, code)
    # Crop codes have a fine class except the generic / double-crop ones and two
    # coarse-only crops; non-crop (NLCD-derived) codes have nothing.
    crop_codes = [c for c in named if c <= 61 or 66 <= c <= 77 or 204 <= c <= 254]
    generic = {25, 26, 44, 45, 62, 71} | set(range(225, 242)) - {227, 229} | {254}
    for code in crop_codes:
        assert (code in mapped) == (code not in generic), code
    for code in (62, 63, 64, 65, 81, 82, 83, 87, 88, 92, 111, 121, 141, 152, 176, 190):
        for key in ("fine", "coarse", "coarse_north"):
            assert t[key][code] == legend.IGNORE, (key, code)
    assert t["crop"].sum() == len(mapped)
    # Coarse-only: sugarcane (industrial), other tree crops (fruit / nut).
    assert t["fine"][45] == legend.IGNORE
    assert legend.COARSE_CLASSES[t["coarse"][45]] == "oilseed_industrial"
    assert legend.COARSE_CLASSES[t["coarse"][71]] == "fruit_nut"


@pytest.mark.parametrize(
    "code,fine,coarse,north",
    [
        (1, "maize", "maize", "maize"),
        (5, "soy", "oilseed_industrial", "oilseed_industrial"),
        (24, "soft_wheat", "winter_cereal", "winter_cereal"),
        (23, "soft_wheat", "spring_cereal", "spring_cereal"),
        (21, "barley", None, "spring_cereal"),
        (28, "oats", None, "spring_cereal"),
        (22, "durum_wheat", None, "spring_cereal"),
        (27, "rye", "winter_cereal", "winter_cereal"),
        (205, "triticale", None, None),
        (31, "rapeseed", "oilseed_industrial", "oilseed_industrial"),
        (43, "potatoes", "root_vegetable", "root_vegetable"),
        (46, "potatoes", "root_vegetable", "root_vegetable"),
        (42, "beans", "pulses", "pulses"),
        (52, "other_pulses", "pulses", "pulses"),
        (242, "berries", "fruit_nut", "fruit_nut"),
        (250, "berries", "fruit_nut", "fruit_nut"),
        (68, "orchard_fruit", "fruit_nut", "fruit_nut"),
        (75, "nuts", "fruit_nut", "fruit_nut"),
        (69, "vineyard", "vine_olive", "vine_olive"),
        (221, "strawberries", "root_vegetable", "root_vegetable"),
        (36, "legume_fodder", "grassland_fodder", "grassland_fodder"),
        (37, "temporary_grass", "grassland_fodder", "grassland_fodder"),
        (61, "fallow", "other_land", "other_land"),
        (176, None, None, None),
        (152, None, None, None),
        (241, None, None, None),
    ],
)
def test_cdl_codes(code: int, fine: str, coarse: str, north: str) -> None:
    """Spot checks of the CDL table (south / north coarse tables)."""
    t = legend.cdl_tables()

    def name(key: str, classes: tuple[str, ...]) -> str | None:
        k = int(t[key][code])
        return None if k == legend.IGNORE else classes[k]

    assert name("fine", legend.FINE_CLASSES) == fine
    assert name("coarse", legend.COARSE_CLASSES) == coarse
    assert name("coarse_north", legend.COARSE_CLASSES) == north


def test_cdl_coarse_groups_agree_with_hcat3() -> None:
    """A CDL code's coarse group is one HCAT3 gives its fine class (or 255)."""
    h = legend.tables()
    c = legend.cdl_tables()
    for k, name in enumerate(legend.FINE_CLASSES):
        groups = set(h["coarse"][h["fine"] == k].tolist()) - {legend.IGNORE}
        for code in np.flatnonzero(c["fine"] == k):
            for key in ("coarse", "coarse_north"):
                g = int(c[key][code])
                assert g == legend.IGNORE or g in groups, (name, code, key)


def test_cdl_side_labels() -> None:
    """Labels of a raster per row latitude; codes out of range are refused."""
    codes = np.array([[[21, 24], [176, 0]], [[21, 24], [176, 0]]], dtype=np.uint8)
    fine, coarse = legend.cdl_side_labels(codes, np.array([45.0, 35.0]))
    barley = legend.FINE_CLASSES.index("barley")
    wheat = legend.FINE_CLASSES.index("soft_wheat")
    spring = legend.COARSE_CLASSES.index("spring_cereal")
    winter = legend.COARSE_CLASSES.index("winter_cereal")
    ig = legend.IGNORE
    np.testing.assert_array_equal(fine[0], [[barley, wheat], [ig, ig]])
    np.testing.assert_array_equal(fine[1], fine[0])
    np.testing.assert_array_equal(coarse[0], [[spring, winter], [ig, ig]])
    np.testing.assert_array_equal(coarse[1], [[ig, winter], [ig, ig]])
    assert fine.dtype == np.uint8 and coarse.dtype == np.uint8
    f2, c2 = legend.cdl_side_labels(codes[0], legend.CDL_SPRING_NORTH_LAT)
    np.testing.assert_array_equal(c2, coarse[0])
    with pytest.raises(ValueError):
        legend.cdl_side_labels(np.array([256]), 45.0)
    records = legend.cdl_legend_records()
    assert len(records) == len(legend.CDL_NAMES)
    assert {r["cdl_code"]: r["fine"] for r in records}[43] == "potatoes"


def test_choose_window() -> None:
    """Tier A (>= 50% labelled) first, rarity-weighted; tier B (>= 25%) only below it."""
    ig = legend.IGNORE
    weight = np.ones(len(legend.FINE_CLASSES))
    rare = legend.FINE_CLASSES.index("potatoes")
    weight[rare] = 10.0
    tile = np.full((128, 128), ig, np.uint8)
    tile[0:32, 0:32] = 0  # a dense common block
    tile[80:112, 80:112] = 0  # another one ...
    tile[80:96, 80:112] = rare  # ... half rare: the higher score
    r = builder.choose_window(tile, weight)
    assert r is not None and r["tier"] == "A"
    assert (r["h"], r["w"]) == (80, 80) and r["n"] == 1024
    sparse = np.full((128, 128), ig, np.uint8)
    sparse[10:42, 10:42][::2, :] = 0
    sparse[10:42, 10:42][::2, ::2] = ig  # 256 labelled px in the best window
    r = builder.choose_window(sparse, weight)
    assert r is not None and r["tier"] == "B" and r["n"] == 256
    sparse[10:42, 10:42][::2, 1::4] = ig
    assert builder.choose_window(sparse, weight) is None


def test_us_trees_rule_keeps_annual_codes_only() -> None:
    """Near a US-trees window: annual codes keep their labels, perennial ones are 255."""
    t = legend.cdl_tables()
    assert set(legend.CDL_TREE_CROPS) == {
        66,
        67,
        70,
        71,
        74,
        75,
        76,
        210,
        218,
        220,
        223,
    }
    assert set(legend.CDL_TREE_CROPS) <= set(legend.CDL_PERENNIAL)
    labelled = (t["fine"] != legend.IGNORE) | (t["coarse_north"] != legend.IGNORE)
    assert set(legend.CDL_PERENNIAL) <= set(np.flatnonzero(labelled).tolist())
    assert not t["annual"][legend.CDL_PERENNIAL].any()
    assert (
        t["annual"] == (labelled & ~np.isin(np.arange(256), legend.CDL_PERENNIAL))
    ).all()
    for code in (1, 5, 21, 23, 24, 28, 31, 42, 43, 53, 61, 205, 227):
        assert t["annual"][code], code
    codes = np.array(sorted(legend.CDL_NAMES), np.uint8)[None, None, :]
    codes = np.repeat(codes, 2, axis=0)  # row 0 near US trees, row 1 not
    fine, coarse = legend.cdl_side_labels(codes, 45.0, np.array([True, False]))
    far_fine, far_coarse = legend.cdl_side_labels(codes[1], 45.0)
    np.testing.assert_array_equal(fine[1], far_fine)
    np.testing.assert_array_equal(coarse[1], far_coarse)
    annual = t["annual"][codes[0]]
    np.testing.assert_array_equal(fine[0][annual], far_fine[annual])
    assert (fine[0][~annual] == legend.IGNORE).all()
    assert (coarse[0][~annual] == legend.IGNORE).all()
    tree = np.isin(codes[0], legend.CDL_TREE_CROPS)
    assert tree.sum() == len(legend.CDL_TREE_CROPS)
    assert (fine[0][tree] == legend.IGNORE).all() and (
        coarse[0][tree] == legend.IGNORE
    ).all()


def test_eval_boxes_merge_duplicates() -> None:
    """Boxes from corners: duplicates merged, centre and half-diagonal per box."""
    fp = builder.boxes_lonlat(np.full(3, 32615), np.array([50000, 50000, 50100]),
                              np.full(3, -450000), 32)  # fmt: skip
    boxes = builder.boxes_from_corners(fp["corners_lon"], fp["corners_lat"])
    assert len(boxes["lat"]) == 2
    assert abs(boxes["half_diag_km"][0] - 0.32 * np.sqrt(2) / 2) < 1e-3
    assert abs(boxes["lat"][0] - fp["lat"][0]) < 1e-4


def test_box_distances() -> None:
    """Box-to-box ground km: 0 on overlap, the gap otherwise; nearest_box_km exact."""
    epsg = np.array([32615, 32615])
    fp = builder.boxes_lonlat(
        epsg, np.array([50000, 50300]), np.array([-450000, -450000]), 128
    )
    # Second box starts 300 - 128 = 172 px (1.72 km) east of the first's east edge.
    box = np.array([[50000 * 10.0, 4500000 - 1280.0, 50128 * 10.0, 4500000.0]])
    d = builder.box_distance_km(
        epsg[:1], box, fp["corners_lon"][1:], fp["corners_lat"][1:]
    )
    assert abs(d[0] - 1.72) < 0.01
    d0 = builder.box_distance_km(
        epsg[:1], box, fp["corners_lon"][:1], fp["corners_lat"][:1]
    )
    assert d0[0] == 0.0
    rng = np.random.default_rng(0)
    n, m = 60, 40
    rows = {
        "epsg": np.full(n, 32615),
        "x0": rng.integers(49000, 52000, n),
        "y0": rng.integers(-452000, -449000, n),
        "size": 128,
    }
    rows.update(
        {
            k: v
            for k, v in builder.boxes_lonlat(
                rows["epsg"], rows["x0"], rows["y0"], 128
            ).items()
            if k in ("lat", "lon")
        }
    )
    wx0, wy0 = rng.integers(49000, 52000, m), rng.integers(-452000, -449000, m)
    wins = builder.boxes_lonlat(np.full(m, 32615), wx0, wy0, 32)
    wins["half_diag_km"] = np.full(m, 32 * 10 * np.sqrt(2) / 2000)
    got, arg = builder.nearest_box_km(rows, wins)
    for i in range(n):
        b = np.array(
            [
                [
                    rows["x0"][i] * 10.0,
                    -(rows["y0"][i] + 128) * 10.0,
                    (rows["x0"][i] + 128) * 10.0,
                    -rows["y0"][i] * 10.0,
                ]
            ]
        )
        brute = builder.box_distance_km(
            np.full(m, 32615),
            np.repeat(b, m, 0),
            wins["corners_lon"],
            wins["corners_lat"],
        )
        assert abs(got[i] - brute.min()) < 1e-4, i
        assert abs(brute[arg[i]] - brute.min()) < 1e-4


def test_season_months_and_years() -> None:
    """April-September months of the CDL year in the timeline (H5 months 0-based)."""
    ts = np.zeros((2, 12, 3), np.int32)
    ts[0, :, 1] = np.arange(12)
    ts[0, :, 2] = 2020
    ts[1, :, 1] = (np.arange(12) + 7) % 12  # Aug 2019 .. Jul 2020
    ts[1, :, 2] = np.where(np.arange(12) < 5, 2019, 2020)
    got = builder.season_months(ts, np.array([12, 12]), np.array([2020, 2020]))
    np.testing.assert_array_equal(got, [6, 4])  # Apr-Jul 2020 for the second
    np.testing.assert_array_equal(
        builder.majority_year(ts, np.array([12, 12])), [2020, 2020]
    )
    assert builder.season_months(ts[:1], np.array([3]), np.array([2020]))[0] == 0


def test_side_layer_feeds_the_loader(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A builder side layer passes the loader's and the head's checks; labels align."""
    cd = write_compact_set(tmp_path / "cd", rows=24, seed=21)
    meta = json.loads((cd / "meta.json").read_text())
    side = tmp_path / "cd_eucrop"
    n, crop = meta["num_rows"], meta["crop_px"]
    cdl = np.load(cd / "cdl.npy", mmap_mode="r")
    lat = np.where(np.arange(n) % 2 == 0, 45.0, 35.0)
    rows = np.arange(n)
    near = np.arange(n) % 3 == 0
    counts = builder._write_side(
        str(side),
        n,
        crop,
        legend,
        rows,
        lambda a, b: np.asarray(cdl[a:b, :, :, 0, 0]),
        lat,
        near,
    )
    valid = counts["row_fine_px"] > 0
    valid[::5] = False
    side_meta = builder._finish_side(
        str(side), str(cd), meta, legend, counts, valid,
        {"lat": lat.astype(np.float32)}, {"product": "test"}, "test", time.time(),
    )  # fmt: skip
    check_legend(side_meta)
    with np.load(side / "stats" / "eucrop_px.npz") as f:
        assert int(f["fine_px"].sum()) == int(counts["row_fine_px"][valid].sum())
    loader = extra_loader(
        compact_dir, [LeanBucket(2, 2, 4, 1)], {"cd": source(cd, side)}, {"cd": 0.5}
    )
    src = loader.extra_sources["cd"]
    seen = 0
    for i in range(loader.total_batches):
        b = loader._make_batch(i)
        if b.data.extra_rows != "cd":
            continue
        t = b.data.tensors()
        x = t[f"side/{EUCROP}"].numpy()
        np.testing.assert_array_equal(
            t[f"side_valid/{EUCROP}"].numpy(), valid[b.data.rows]
        )
        present = b.data.present[:, src.static.index("cdl")]
        raw = b.data.raw["cdl"][..., 0, 0].numpy()
        for r, row in enumerate(b.data.rows):
            if not present[r]:
                continue
            fine, coarse = legend.cdl_side_labels(raw[r], lat[row], near[row])
            np.testing.assert_array_equal(x[r, :, :, 0, 0], fine)
            np.testing.assert_array_equal(x[r, :, :, 0, 1], coarse)
            seen += 1
        assert (x[..., 0, 2] == legend.IGNORE).all()
    assert seen > 0
