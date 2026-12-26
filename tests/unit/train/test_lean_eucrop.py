"""Tests of EUCROP-B: EuroCrops extra rows and the crop-type head on the lean path (CPU).

``FR_LEAN_EXTRA_ROWS`` draws, per step, whether the step's rows come from an extra set of
the same crop width (the EuroCrops rows of ``scripts/fast_recipe/build_eucrop.py``);
``FR_EUCROP`` adds a zero-initialized head on the location tokens scored by a
class-balanced soft-target cross-entropy against the rows' ``eucrop`` side layer (fine
crop class, coarse group; 255 = ignore). Rows without the layer (the main set) carry no
loss.

The ``test_real_*`` tests read the built sets on Weka (skipped without them).
"""

import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.lean_loader import (
    CompactSourceConfig,
    LeanDataLoader,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.nn.supervision_head import class_balance_weights
from olmoearth_pretrain.train.lean import eucrop_legend as legend
from olmoearth_pretrain.train.lean.buckets import WIDE_SOURCE, LeanBucket
from olmoearth_pretrain.train.lean.eucrop import (
    COARSE_CLASSES,
    EUCROP,
    FINE_CLASSES,
    EuCropTargets,
    check_legend,
    eucrop_ce,
    head_dim,
    load_class_weights,
)
from olmoearth_pretrain.train.train_module.lean_latent_mim import HEAD_SUM_METRICS
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MODALITIES,
    compact_dir,
    masking_config,
    write_compact_set,
)
from tests.unit.train.test_lean_osmlu import lean_module as osmlu_lean_module
from tests.unit.train.test_lean_osmlu import (  # noqa: F401
    side_dir,  # noqa: F401  (fixture)
    step_digest,
    wide_dirs,
)
from tests.unit.train.test_lean_osmlu import tiny_model as osmlu_tiny_model
from tests.unit.train.test_lean_osmlu import wide_loader as osmlu_wide_loader
from tests.unit.train.test_lean_pheno import EXACT
from tests.unit.train.test_lean_pheno import lean_module as pheno_lean_module
from tests.unit.train.test_lean_pheno import tiny_model as pheno_tiny_model
from tests.unit.train.test_lean_speedups import (  # noqa: F401  (fixtures)
    digest_threads,
    highest_precision,
    step,
)

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
sys.path.insert(0, str(FAST_RECIPE))

import build_eucrop as builder  # noqa: E402
import lean_bench  # noqa: E402
import recipe_common as rc  # noqa: E402

DATASETS = Path("/weka/dfive-default/josiah/fast_recipe/datasets")
# Digests of one lean step of the tiny model (metric names + values + named gradients)
# and of every batch of the osmlu side-layer loader with a 16 px wide source, from the
# code before the option existed (commit 753656e5a, the josiah/fast-recipe head this
# branch starts from; scratch script goldens.py of the EUCROP build): plain, with the
# phenology target, with the OSM land-use term (heads perturbed), per bucket. The
# steps with test_lean_speedups.DIGEST_THREADS (4) intra-op threads, full fp32 matmuls.
GOLDEN_STEPS = {
    "2,3,5,1,plain": "e39bbf17dde10952",
    "2,3,5,1,pheno": "8a7efcbefd4516b9",
    "2,3,5,1,osmlu": "cd6467e83a1bd708",
    "1,4,3,1,plain": "05a4e1637e93f65a",
    "1,4,3,1,pheno": "c58d18667d21f79c",
    "1,4,3,1,osmlu": "c28c418abee64a75",
    "4,2,6,2,plain": "db81d9133f044f69",
    "4,2,6,2,pheno": "1fb65e7a9d5d13ee",
    "4,2,6,2,osmlu": "1d5454d503dd1a87",
}
GOLDEN_WIDE_LOADER = "6fb9ec450524fc05"
EC_ROWS = 30


# ------------------------------------------------------------------ fixtures


def write_eucrop_layer(compact: Path, root: Path, seed: int = 0) -> Path:
    """An ``eucrop`` side layer: fine = worldcover % 50, coarse = cdl % 12, edge 255.

    So values >= 42 (fine) / >= 10 (coarse) fall outside the legend, and a batch's
    side crop can be checked against the batch's raw maps.
    """
    meta = json.loads((compact / "meta.json").read_text())
    rows, crop = meta["num_rows"], meta["crop_px"]
    root.mkdir(parents=True)
    wc = np.load(compact / "worldcover.npy")[..., 0, 0]
    cdl = np.load(compact / "cdl.npy")[..., 0, 0]
    layer = np.stack(
        [wc % 50, cdl % 12, np.full_like(wc, legend.IGNORE)], axis=-1
    ).astype(np.uint8)[:, :, :, None, :]
    np.save(root / f"{EUCROP}.npy", layer)
    valid = np.random.default_rng(seed).random(rows) > 0.25
    np.save(root / "valid.npy", valid)
    (root / "stats").mkdir()
    np.savez(
        root / "stats" / "eucrop_px.npz",
        fine_px=np.arange(1, len(FINE_CLASSES) + 1) ** 2,
        coarse_px=np.arange(1, len(COARSE_CLASSES) + 1),
        fine_classes=np.array(FINE_CLASSES),
        coarse_classes=np.array(COARSE_CLASSES),
    )
    side_meta = {
        "format_version": 1,
        "layer": EUCROP,
        "build_id": f"eucrop-{seed}",
        "parent_build_id": meta["build_id"],
        "num_rows": rows,
        "crop_px": crop,
        "fine_classes": list(FINE_CLASSES),
        "coarse_classes": list(COARSE_CLASSES),
    }
    (root / "meta.json").write_text(json.dumps(side_meta))
    return root


@pytest.fixture(scope="module")
def ec_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """An 8 px extra set (the main fixture set's width) and its eucrop layer."""
    ec = write_compact_set(tmp_path_factory.mktemp("ec"), rows=EC_ROWS, seed=11)
    return ec, write_eucrop_layer(ec, tmp_path_factory.mktemp("ec_side") / "eucrop")


@pytest.fixture(scope="module")
def ec_wide_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A 16 px extra set (the wide fixture set's width) and its eucrop layer."""
    ec = write_compact_set(tmp_path_factory.mktemp("ecw"), crop=16, rows=20, seed=12)
    return ec, write_eucrop_layer(ec, tmp_path_factory.mktemp("ecw_side") / "e", 1)


def source(compact: Path, side: Path | None = None) -> CompactSourceConfig:
    """A source config with the eucrop layer or none."""
    return CompactSourceConfig(
        compact_dir=str(compact),
        training_modalities=MODALITIES,
        side_layers=None if side is None else {EUCROP: str(side)},
    )


def extra_loader(
    main: Path,
    buckets: list[LeanBucket],
    extra: dict[str, CompactSourceConfig],
    extra_rows: dict[str, float] | None,
    batch: int = 4,
    timeline: bool = False,
) -> LeanDataLoader:
    """A loader over the main fixture set (no side layer) with extra sources."""
    loader = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=batch,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=buckets,
        num_io_threads=2,
        prefetch_batches=2,
        extra_sources=extra,
        extra_rows=extra_rows,
        timeline_inputs=timeline,
    ).build(source(main).build())
    loader.reshuffle(1)
    return loader


def batch_digest(batch: Any, skip_side: bool = False) -> str:
    """Rows and every tensor of a batch (side layers too unless ``skip_side``)."""
    h = hashlib.sha256()
    h.update(np.asarray(batch.data.rows).tobytes())
    for key, value in sorted(batch.data.tensors().items()):
        if skip_side and key.startswith("side"):
            continue
        h.update(key.encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ the builder


def test_refuses_the_french_rpg_folder() -> None:
    """Any path into the tile store's 2018 folder is refused; other years pass."""
    store = builder.TILE_STORE
    for path in (f"{store}/2018/1_2.geojson", f"{store}/2018", f"{store}/2018/"):
        with pytest.raises(ValueError, match="French RPG"):
            builder.refuse_2018(path)
    for year in ("2019", "2020", "2021", "2023"):
        assert builder.refuse_2018(f"{store}/{year}/1_2.geojson")
    assert builder.FRENCH_RPG_YEAR == 2018


def test_label_years_per_country_and_state() -> None:
    """Years from the country / state: DE west 2021, DE east 2023, Navarra 2020 or 2023."""
    iso = np.array(["DEU", "DEU", "ESP", "ESP", "FIN", "DNK", "CHE"])
    lon = np.array([8.0, 13.5, -1.6, -4.0, 25.0, 9.5, 8.0])
    lat = np.array([52.0, 52.4, 42.8, 39.5, 62.0, 56.0, 47.0])
    y0, y1, counts = builder.label_years(iso, lon, lat, np.arange(len(iso)))
    assert y0.tolist() == [2021, 2023, 2023, 2023, 2020, 2019, -1]
    assert y1.tolist() == [-1, -1, 2020, -1, -1, -1, -1]
    assert counts["de_west_by_lon"] == 1 and counts["es_navarra_samples"] == 1
    assert "FRA" not in builder.LABEL_YEARS


def test_legend_tables_and_year_rule() -> None:
    """Every class is reachable; generic codes 255; the year rule for annual codes.

    Annual codes are dropped where the year does not match, permanent ones kept.
    """
    names = legend.hcat_names()
    t = legend.tables()
    assert set(t["fine"][1:]) - {legend.IGNORE} == set(range(len(FINE_CLASSES)))
    assert set(t["coarse"][1:]) - {legend.IGNORE} == set(range(len(COARSE_CLASSES)))
    assert t["fine"][0] == t["coarse"][0] == legend.IGNORE  # no parcel
    by_name = {n: i for i, n in names.items()}
    for generic in ("arable_crops", "cereal", "not_known_and_other", "unmaintained"):
        assert t["fine"][by_name[generic]] == legend.IGNORE, generic
    assert FINE_CLASSES[t["fine"][by_name["winter_barley"]]] == "barley"
    assert COARSE_CLASSES[t["coarse"][by_name["winter_barley"]]] == "winter_cereal"
    assert COARSE_CLASSES[t["coarse"][by_name["spring_barley"]]] == "spring_cereal"
    assert t["coarse"][by_name["barley"]] == legend.IGNORE  # season unknown
    assert t["fine"][by_name["winter_unspecified_cereals"]] == legend.IGNORE
    assert COARSE_CLASSES[t["coarse"][by_name["other_plants_harvested_green"]]] == (
        "grassland_fodder"
    )
    ids = np.array(
        [[by_name["winter_barley"], by_name["vineyards_wine_vine_rebland_grapes"]],
         [by_name["pasture_meadow_grassland_grass"], 0]]
    )  # fmt: skip
    fine, coarse = legend.side_labels(ids, True)
    assert fine.tolist() == [
        [FINE_CLASSES.index("barley"), FINE_CLASSES.index("vineyard")],
        [FINE_CLASSES.index("grassland"), legend.IGNORE],
    ]
    fine, coarse = legend.side_labels(ids, False)
    assert fine[0, 0] == coarse[0, 0] == legend.IGNORE  # annual, year mismatch
    assert fine[0, 1] == FINE_CLASSES.index("vineyard")  # permanent
    assert fine[1, 0] == FINE_CLASSES.index("grassland")
    # Per-row years.
    fine, _ = legend.side_labels(np.stack([ids, ids]), np.array([True, False]))
    assert fine[0, 0, 0] != legend.IGNORE and fine[1, 0, 0] == legend.IGNORE
    records = legend.legend_records(names)
    assert len(records) == legend.NUM_FLAT_IDS
    with pytest.raises(ValueError):
        legend.side_labels(np.array([385]), True)


def test_best_windows() -> None:
    """The 64 px window with the most labels; the 32 px window inside it with the most."""
    mask = np.zeros((128, 128), dtype=bool)
    mask[70:110, 10:50] = True  # 40 x 40 block
    mask[100:128, 100:128] = True  # 28 x 28 block
    h, w, n = builder.best_window(mask, 64)
    assert n == 40 * 40 and 46 <= h <= 64 and 0 <= w <= 10
    h32, w32, n32 = builder.best_window(mask, 32, (h, w), (h + 32, w + 32))
    assert n32 == 32 * 32 and h <= h32 <= h + 32 and w <= w32 <= w + 32
    assert mask[h32 : h32 + 32, w32 : w32 + 32].all()
    # Ties go to the middle.
    assert builder.best_window(np.zeros((128, 128), bool), 64)[:2] == (32, 32)


@pytest.mark.skipif(
    not Path(builder.NATURAL_EARTH).exists(), reason="Natural Earth not on Weka"
)
def test_france_pastis_and_glance_masks() -> None:
    """10 km France buffer (overseas too), exact PASTIS footprints, 2 km GLANCE."""
    lon = np.array([2.35, 8.20, 8.40, 13.4, 55.5, 7.0])
    lat = np.array([48.85, 48.95, 49.10, 52.5, -21.1, 48.3])
    near = builder.france_mask(lon, lat, 10.0)
    # Paris, ~3 km into Germany at Lauterbourg, Berlin, Reunion, Strasbourg area (FR).
    assert near.tolist() == [True, True, False, False, True, True]
    masks = builder.build_masks_module()
    from pyproj import Transformer

    # A 128 px square inside T32ULU's footprint (EPSG:32632, x 300-409.8 km, y
    # 5290.2-5400 km) on its German side (~7.7 E), one at Berlin.
    t33 = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)
    east, north = t33.transform(13.4, 52.5)
    epsg = np.array([32632, 32633])
    x0 = [405_000 // 10, int(east // 10)]
    y0 = [-5_360_000 // 10, int(-north // 10)]
    fp = builder.footprints(epsg, np.array(x0), np.array(y0), 128)
    hit, counts = masks.pastis_mask(fp)
    assert hit.tolist() == [True, False] and counts["T32ULU"] == 1
    if Path(builder.EVAL_WINDOWS).exists():
        g = json.load(open(builder.EVAL_WINDOWS))["glance"]
        g_lon, g_lat = next((r[0], r[1]) for r in g if r[0] is not None and r[1] > 40)
        e = int(32600 + np.floor((g_lon + 180) / 6) + 1)
        t = Transformer.from_crs("EPSG:4326", f"EPSG:{e}", always_xy=True)
        east, north = t.transform(g_lon, g_lat)
        # Footprints 1 km and 8 km east of the GLANCE window.
        xs = np.array([int((east + 1000) // 10), int((east + 8000) // 10)])
        ys = np.array([int(-north // 10)] * 2)
        es = np.array([e, e])
        fp = builder.footprints(es, xs, ys, 128)
        assert builder.glance_near(fp, es, xs, ys, 128, 2.0).tolist() == [True, False]


def test_glance_distance_is_box_to_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A footprint diagonal to a GLANCE window, 1.97 km corner to corner, is near.

    (Code review B6.) The disc approximation (window centre minus 160 m) measured
    2.03 km there; a footprint 2.05 km straight east stays out, one at 1.95 km is in.
    """
    from pyproj import Transformer

    epsg = 32632
    t = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    gx, gy = 400_000.0, 5_400_000.0
    g_lon, g_lat = t.transform(gx, gy)
    windows = tmp_path / "eval_windows.json"
    windows.write_text(json.dumps({"glance": [[g_lon, g_lat]]}))
    monkeypatch.setattr(builder, "EVAL_WINDOWS", str(windows))
    half, size = builder.GLANCE_HALF_M, 128
    gap = 1393.0  # per axis: hypot = 1.970 km
    cases = [
        # (west edge, north edge) of the footprint in metres, expected.
        (gx + half + gap, gy - half - gap, True),  # diagonal, 1.97 km
        (gx + half + 2050.0, gy + 600.0, False),  # straight east, 2.05 km
        (gx + half + 1950.0, gy + 600.0, True),  # straight east, 1.95 km
    ]
    x0 = np.array([int(c[0] // 10) for c in cases])
    y0 = np.array([int(-c[1] // 10) for c in cases])
    es = np.full(len(cases), epsg)
    fp = builder.footprints(es, x0, y0, size)
    got = builder.glance_near(fp, es, x0, y0, size, 2.0)
    assert got.tolist() == [c[2] for c in cases]


def test_france_buffer_is_ground_distance() -> None:
    """The buffer reaches its km east-west at 49 N (code review B7).

    In EPSG:8857 (equal area) a 10 km buffer reached ~9 km along the parallels.
    """
    import shapely
    from pyproj import Geod

    masks = builder.build_masks_module()
    geod = Geod(ellps="WGS84")
    square = shapely.box(7.0, 48.9, 7.1, 49.1)
    grown = masks.buffer_ground_km(square, 10.0)
    for km, inside in [(9.8, True), (10.2, False)]:
        for azimuth, (lon0, lat0) in [(90, (7.1, 49.0)), (0, (7.05, 49.1))]:
            lon, lat, _ = geod.fwd(lon0, lat0, azimuth, km * 1000)
            assert shapely.contains_xy(grown, lon, lat) == inside, (km, azimuth)
    import geopandas as gpd

    old = (
        gpd.GeoSeries([square], crs="EPSG:4326")
        .to_crs("EPSG:8857")
        .buffer(10_000)
        .to_crs("EPSG:4326")
        .iloc[0]
    )
    lon, lat, _ = geod.fwd(7.1, 49.0, 90, 9_500)
    assert not shapely.contains_xy(old, lon, lat)  # the bug: 9.5 km east was out


# ------------------------------------------------------------------ the loader


def test_off_loader_is_the_one_before(
    compact_dir: Path,  # noqa: F811
    side_dir: Path,  # noqa: F811
    wide_dirs: tuple[Path, Path],  # noqa: F811
) -> None:
    """No extra rows: every batch (side layers included) of the base commit's loader."""
    wide, wide_side = wide_dirs
    buckets = [
        LeanBucket(2, 2, 4, 1),
        LeanBucket(4, 4, 3, 2, batch_fraction=0.5, source=WIDE_SOURCE),
    ]
    loader = osmlu_wide_loader(compact_dir, side_dir, wide, wide_side, buckets)
    assert loader.extra_rows == {}
    h = hashlib.sha256()
    for epoch in (1, 2):
        loader.reshuffle(epoch)
        for i in range(loader.total_batches):
            batch = loader._make_batch(i)
            assert batch.data.extra_rows is None
            h.update(np.asarray(batch.data.rows).tobytes())
            h.update(str(batch.data.bucket_index).encode())
            for k, v in sorted(batch.data.tensors().items()):
                h.update(k.encode())
                h.update(v.numpy().tobytes())
    assert h.hexdigest()[:16] == GOLDEN_WIDE_LOADER
    assert "extra_rows" not in loader.state_dict()


def test_extra_rows_draw_and_align(
    compact_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],
) -> None:
    """Share f of the steps read the extra set, aligned; the others are unchanged.

    The other steps are bitwise the loader's without extra rows; extra steps' side
    layers sit at the maps' window.
    """
    ec, ec_side = ec_dirs
    buckets = [LeanBucket(2, 2, 4, 1), LeanBucket(1, 4, 3, 1)]
    plain = extra_loader(compact_dir, buckets, {"ec": source(ec, ec_side)}, None)
    mixed = extra_loader(compact_dir, buckets, {"ec": source(ec, ec_side)}, {"ec": 0.4})
    assert mixed.state_dict()["extra_rows"] == {"ec": 0.4}
    file_valid = np.load(ec_side / "valid.npy")
    src = mixed.extra_sources["ec"]
    drawn = 0
    steps = 0
    for epoch in (1, 2, 3):
        plain.reshuffle(epoch)
        mixed.reshuffle(epoch)
        for i in range(plain.total_batches):
            a, b = plain._make_batch(i), mixed._make_batch(i)
            steps += 1
            assert a.data.bucket_index == b.data.bucket_index
            if b.data.extra_rows is None:
                assert batch_digest(a) == batch_digest(b)
                t = b.data.tensors()
                assert not t[f"side/{EUCROP}"].any()
                assert not t[f"side_valid/{EUCROP}"].any()
                continue
            drawn += 1
            assert b.data.extra_rows == "ec"
            data = b.data
            t = data.tensors()
            assert data.rows.max() < EC_ROWS
            np.testing.assert_array_equal(
                t[f"side_valid/{EUCROP}"].numpy(), file_valid[data.rows]
            )
            x = t[f"side/{EUCROP}"]
            for j, name, mod in ((0, "worldcover", 50), (1, "cdl", 12)):
                present = data.present[:, src.static.index(name)]
                raw = data.raw[name][..., 0, 0]
                for r in range(x.shape[0]):
                    if present[r]:
                        assert torch.equal(x[r, :, :, 0, j], raw[r] % mod), (name, r)
            assert (x[..., 0, 2] == legend.IGNORE).all()
    assert 0.2 < drawn / steps < 0.6, (drawn, steps)


def test_extra_rows_by_crop_width(
    compact_dir: Path,  # noqa: F811
    wide_dirs: tuple[Path, Path],  # noqa: F811
    ec_dirs: tuple[Path, Path],
    ec_wide_dirs: tuple[Path, Path],
) -> None:
    """The 8 px extra set serves the 8 px buckets, the 16 px one the wide buckets."""
    wide, _ = wide_dirs
    ec, ec_side = ec_dirs
    ecw, ecw_side = ec_wide_dirs
    buckets = [
        LeanBucket(2, 2, 4, 1),
        LeanBucket(4, 4, 3, 2, batch_fraction=0.5, source=WIDE_SOURCE),
    ]
    loader = extra_loader(
        compact_dir,
        buckets,
        {
            WIDE_SOURCE: source(wide),
            "ec": source(ec, ec_side),
            "ec_wide": source(ecw, ecw_side),
        },
        {"ec": 0.3, "ec_wide": 0.5},
    )
    seen = set()
    for epoch in (1, 2, 3, 4):
        loader.reshuffle(epoch)
        for i in range(loader.total_batches):
            data = loader._make_batch(i).data
            wide_step = data.bucket.source == WIDE_SOURCE
            seen.add((wide_step, data.extra_rows))
            if data.extra_rows is not None:
                assert data.extra_rows == ("ec_wide" if wide_step else "ec")
                assert data.raw["worldcover"].shape[2] == (16 if wide_step else 8)
    assert seen == {
        (False, None),
        (False, "ec"),
        (True, None),
        (True, "ec_wide"),
    }


def test_extra_rows_settings_are_checked(
    compact_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],
    ec_wide_dirs: tuple[Path, Path],
) -> None:
    """Unknown names, bad shares, a bucket's own source and other widths are refused."""
    ec, ec_side = ec_dirs
    ecw, _ = ec_wide_dirs
    b = [LeanBucket(2, 2, 4, 1)]
    extra = {"ec": source(ec, ec_side)}
    with pytest.raises(ValueError, match="not an extra source"):
        extra_loader(compact_dir, b, extra, {"nope": 0.1})
    for share in (0.0, 1.0, -0.2):
        with pytest.raises(ValueError, match=r"must be in \(0, 1\)"):
            extra_loader(compact_dir, b, extra, {"ec": share})
    two = {"ec": source(ec, ec_side), "ec2": source(ec)}
    with pytest.raises(ValueError, match="sum to"):
        extra_loader(compact_dir, b, two, {"ec": 0.6, "ec2": 0.5})
    with pytest.raises(ValueError, match="also a bucket's source"):
        extra_loader(
            compact_dir, [LeanBucket(2, 2, 4, 1, source="ec")], extra, {"ec": 0.2}
        )
    with pytest.raises(ValueError, match="16 px crops"):
        extra_loader(compact_dir, b, {"w": source(ecw)}, {"w": 0.2})


# ------------------------------------------------------------------ targets and loss


def reference_shares(
    side: np.ndarray, col0: np.ndarray, valid: np.ndarray, pixels: int, q: int, ch: int,
    k: int,
) -> np.ndarray:  # fmt: skip
    """Numpy reference of the per-cell class shares of one channel."""
    b = side.shape[0]
    n = (pixels // q) ** 2
    out = np.zeros((b, n, k))
    for i in range(b):
        crop = side[i, :, col0[i] : col0[i] + pixels, 0, ch]
        for cy in range(pixels // q):
            for cx in range(pixels // q):
                cell = crop[cy * q : (cy + 1) * q, cx * q : (cx + 1) * q]
                for c in range(k):
                    out[i, cy * (pixels // q) + cx, c] = (cell == c).mean() * valid[i]
    return out


@pytest.mark.parametrize(("pixels", "q"), [(8, 1), (8, 4), (12, 2), (16, 8)])
def test_targets_match_the_reference(pixels: int, q: int) -> None:
    """Class shares per cell; 255 and values outside the legend count as no class."""
    rng = np.random.default_rng(pixels + q)
    b, s = 5, pixels + 3
    side = rng.integers(0, 60, size=(b, pixels, s, 1, 3)).astype(np.uint8)
    side[side % 7 == 0] = legend.IGNORE
    col0 = rng.integers(0, s - pixels + 1, size=b)
    valid = rng.random(b) > 0.3
    fine, coarse = EuCropTargets()(
        torch.from_numpy(side),
        torch.from_numpy(col0),
        torch.from_numpy(valid),
        pixels,
        q,
    )
    want_f = reference_shares(side, col0, valid, pixels, q, 0, len(FINE_CLASSES))
    want_c = reference_shares(side, col0, valid, pixels, q, 1, len(COARSE_CLASSES))
    np.testing.assert_allclose(fine.numpy(), want_f, atol=1e-6)
    np.testing.assert_allclose(coarse.numpy(), want_c, atol=1e-6)
    assert float(fine.sum(-1).max()) <= 1.0 + 1e-6


def test_ce_matches_the_reference_and_masks() -> None:
    """Class-weighted soft CE / labelled pixels; 0 without labels; accuracy."""
    rng = np.random.default_rng(0)
    b, n, k = 3, 4, 5
    logits = torch.from_numpy(rng.normal(size=(b, n, k))).float()
    counts = rng.integers(0, 3, size=(b, n, k)).astype(np.float64)
    shares = torch.from_numpy(counts / 16).float()
    w = torch.from_numpy(rng.uniform(0.5, 2.0, size=k)).float()
    loss, plain, acc = eucrop_ce(logits, shares, w)
    logp = torch.log_softmax(logits.double(), -1).numpy()
    sh = shares.double().numpy()
    want = -(sh * logp * w.double().numpy()).sum() / sh.sum()
    want_plain = -(sh * logp).sum() / sh.sum()
    pred = logits.argmax(-1).numpy()
    want_acc = np.take_along_axis(sh, pred[..., None], -1).sum() / sh.sum()
    np.testing.assert_allclose(float(loss), want, rtol=1e-5)
    np.testing.assert_allclose(float(plain), want_plain, rtol=1e-5)
    np.testing.assert_allclose(float(acc), want_acc, rtol=1e-5)
    zero = torch.zeros_like(shares)
    logits.requires_grad_(True)
    loss0, _, acc0 = eucrop_ce(logits, zero, w)
    loss0.backward()
    assert float(loss0) == 0.0 and float(acc0) == 0.0
    assert logits.grad is not None and not logits.grad.any()


def test_class_weights_and_legend_checks(tmp_path: Path) -> None:
    """Weights from the stats file (class_balance_weights); legends are checked."""
    stats = tmp_path / "eucrop_px.npz"
    fine_px = np.arange(1, len(FINE_CLASSES) + 1) ** 3
    coarse_px = np.arange(1, len(COARSE_CLASSES) + 1)
    np.savez(
        stats,
        fine_px=fine_px,
        coarse_px=coarse_px,
        fine_classes=np.array(FINE_CLASSES),
        coarse_classes=np.array(COARSE_CLASSES),
    )
    fw, cw = load_class_weights(str(stats), 0.5, 10.0)
    np.testing.assert_allclose(fw, class_balance_weights(fine_px, 0.5, 10.0))
    np.testing.assert_allclose(cw, class_balance_weights(coarse_px, 0.5, 10.0))
    assert fw.max() <= 10.0 + 1e-9
    ones_f, ones_c = load_class_weights(None, 0.5, 10.0)
    assert (ones_f == 1).all() and (ones_c == 1).all()
    check_legend({"fine_classes": FINE_CLASSES, "coarse_classes": COARSE_CLASSES})
    with pytest.raises(ValueError, match="fine_classes"):
        check_legend({"fine_classes": FINE_CLASSES[:-1], "coarse_classes": ()})
    assert head_dim() == len(FINE_CLASSES) + len(COARSE_CLASSES)


# ------------------------------------------------------------------ the module


def tiny_model(head: bool, hidden: int = 0) -> Any:
    """The tiny v1.3 model of the lean tests (2 encoder blocks), with the head or not."""
    common = lean_bench.common_components("eucrop_test")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    if head:
        config.eucrop_head_dim = head_dim()
        config.eucrop_head_hidden = hidden
    torch.manual_seed(0)
    model = config.build()
    model.encoder.blocks = model.encoder.blocks[:2]
    return model


def perturb(head: torch.nn.Module, seed: int = 5) -> None:
    """Move a zero-initialized head off zero."""
    with torch.no_grad():
        gen = torch.Generator().manual_seed(seed)
        for p in head.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=gen))


def ec_module(
    main: Path,
    ec: Path,
    ec_side: Path | None,
    bucket: LeanBucket,
    model: Any,
    share: float | None = 0.5,
    **flags: Any,
) -> tuple[Any, LeanDataLoader]:
    """The lean module (eager, fp32, CPU) on a loader with the extra set.

    Bucket 0 prepared.
    """
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("eucrop_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    loader = extra_loader(
        main,
        [bucket],
        {"ec": source(ec, ec_side)},
        None if share is None else {"ec": share},
        batch=24,
        timeline=bool(flags.get("pheno_target")),
    )
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False, **flags).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    module._state(0)
    return module, loader


def first_batch(loader: LeanDataLoader, extra: bool) -> Any:
    """The first batch of epoch 1 that did (or did not) read the extra rows."""
    for epoch in (1, 2, 3, 4, 5):
        loader.reshuffle(epoch)
        for i in range(loader.total_batches):
            batch = loader._make_batch(i)
            if (batch.data.extra_rows is not None) == extra:
                return batch
    raise AssertionError("no such batch")


@pytest.mark.parametrize("key", list(GOLDEN_STEPS))
def test_off_is_the_step_before_the_option(
    compact_dir: Path,  # noqa: F811
    side_dir: Path,  # noqa: F811
    key: str,
    highest_precision: None,  # noqa: F811
    digest_threads: None,  # noqa: F811
) -> None:
    """Off: the step (metrics, values, gradients) is bitwise the base commit's."""
    p, g, t, q, kind = key.split(",")
    bucket = LeanBucket(int(p), int(g), int(t), int(q))
    if kind == "osmlu":
        model = osmlu_tiny_model(True)
        perturb(model.landuse_head)
        module, batch = osmlu_lean_module(
            compact_dir, side_dir, bucket, model, osm_landuse=True, **EXACT
        )
    else:
        model = pheno_tiny_model(kind == "pheno")
        flags = dict(EXACT)
        if kind == "pheno":
            flags["pheno_target"] = True
            perturb(model.pheno_head)
        module, batch = pheno_lean_module(compact_dir, bucket, model, **flags)
    assert not module.eucrop and module._eucrop is None
    assert module.model.eucrop_head is None
    assert step_digest(module, batch) == GOLDEN_STEPS[key]


def test_settings_are_checked(
    compact_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],
) -> None:
    """On: needs the head (of the legend's width), a labelled source and one view."""
    ec, ec_side = ec_dirs
    bucket = LeanBucket(2, 3, 5, 1)
    with pytest.raises(ValueError, match="eucrop_head_dim"):
        ec_module(compact_dir, ec, ec_side, bucket, tiny_model(False), eucrop=True)
    wrong = tiny_model(False)
    wrong.eucrop_head = torch.nn.Sequential(torch.nn.Linear(192, 3))
    with pytest.raises(ValueError, match=f"must output {head_dim()}"):
        ec_module(compact_dir, ec, ec_side, bucket, wrong, eucrop=True)
    with pytest.raises(ValueError, match="side layer"):
        ec_module(compact_dir, ec, None, bucket, tiny_model(True), eucrop=True)
    with pytest.raises(ValueError, match="num_views"):
        ec_module(
            compact_dir, ec, ec_side, bucket, tiny_model(True), eucrop=True,
            num_views=2, view_contrast="none",
        )  # fmt: skip
    with pytest.raises(ValueError, match="eucrop_weight"):
        ec_module(
            compact_dir, ec, ec_side, bucket, tiny_model(True), eucrop=True,
            eucrop_weight=0.0, eucrop_coarse_weight=0.0,
        )  # fmt: skip


def test_head_is_zero_init_and_keeps_the_other_weights() -> None:
    """Zero output at init; a forked RNG: every other weight as without the head."""
    with_head = tiny_model(True)
    without = dict(tiny_model(False).named_parameters())
    named = dict(with_head.named_parameters())
    extra = [n for n in named if n not in without]
    assert extra and all(n.startswith("eucrop_head.") for n in extra)
    assert [n for n in named if not n.startswith("eucrop_head.")] == list(without)
    for name, p in without.items():
        assert torch.equal(p, named[name]), name
    out = with_head.eucrop_head(torch.randn(3, 5, 192))
    assert out.shape == (3, 5, head_dim()) and not out.any()


@pytest.mark.parametrize(
    "bucket", [LeanBucket(2, 3, 5, 1), LeanBucket(1, 4, 3, 1), LeanBucket(4, 2, 6, 2)]
)
def test_zero_init_head_keeps_the_step_but_the_term(
    compact_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],
    bucket: LeanBucket,
    highest_precision: None,  # noqa: F811
) -> None:
    """At init, on an extra-rows step: everything but the term bitwise unchanged.

    The v1.3 losses, metrics and every other gradient; the term is the CE of logit 0
    (log K per labelled pixel, class weighted); only the head's Linear gets a gradient.
    """
    ec, ec_side = ec_dirs
    plain, loader = ec_module(
        compact_dir, ec, ec_side, bucket, tiny_model(False), **EXACT
    )
    on, _ = ec_module(
        compact_dir, ec, ec_side, bucket, tiny_model(True), eucrop=True, **EXACT
    )
    batch = first_batch(loader, extra=True)
    out_p, _ = step(plain, batch)
    torch.manual_seed(1234)
    out_o = on.run_lean_step(batch)
    names_p, names_o = plain._states[0].metric_names, on._states[0].metric_names
    ec_names = [n for n in names_o if n.startswith("eucrop/")]
    assert ec_names == [
        "eucrop/loss_fine",
        "eucrop/loss_coarse",
        "eucrop/loss_fine_unweighted",
        "eucrop/acc_fine",
        "eucrop/acc_coarse",
        "eucrop/valid_rows",
        "eucrop/valid_frac",
        *HEAD_SUM_METRICS["eucrop"],
    ]
    assert [n for n in names_o if n not in ec_names] == names_p
    values = dict(zip(names_o, out_o))
    for i, name in enumerate(names_p):
        assert torch.equal(values[name], out_p[i]), name
    grads_p = {
        n: p.grad for n, p in plain.model.named_parameters() if p.grad is not None
    }
    grads_o = {n: p.grad for n, p in on.model.named_parameters() if p.grad is not None}
    head = {n for n, _ in on.model.named_parameters() if n.startswith("eucrop_head.")}
    assert set(grads_o) - set(grads_p) == head
    for name, g in grads_p.items():
        assert torch.equal(g, grads_o[name]), name
    for name in head:
        if name.startswith("eucrop_head.1."):
            assert grads_o[name].abs().max() > 0, name
        else:  # the LayerNorm: behind a zero Linear
            assert not grads_o[name].any(), name
    # Logit 0: the unweighted fine CE is log K_fine.
    torch.testing.assert_close(
        values["eucrop/loss_fine_unweighted"],
        torch.tensor(float(np.log(len(FINE_CLASSES)))),
    )
    assert float(values["eucrop/valid_rows"]) > 0
    assert 0 < float(values["eucrop/valid_frac"]) < 1


def test_masked_and_main_set_rows_carry_no_loss(
    compact_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """Invalid rows (whatever their labels) and main-set steps (no layer): no term."""
    ec, ec_side = ec_dirs
    bucket = LeanBucket(2, 3, 5, 1)
    model = tiny_model(True)
    perturb(model.eucrop_head)
    on, loader = ec_module(
        compact_dir, ec, ec_side, bucket, copy.deepcopy(model), eucrop=True
    )
    flipped, _ = ec_module(
        compact_dir, ec, ec_side, bucket, copy.deepcopy(model), eucrop=True
    )
    batch = first_batch(loader, extra=True)
    data = batch.data
    invalid = ~data.side_valid[EUCROP]
    assert invalid.any() and (~invalid).any()
    out_a, grads_a = step(on, batch)
    data.side[EUCROP][invalid] = (data.side[EUCROP][invalid] + 7) % 42
    out_b, grads_b = step(flipped, batch)
    assert torch.equal(out_a, out_b)
    for a, b in zip(grads_a, grads_b):
        assert torch.equal(a, b)
    names = [n for n, p in flipped.model.named_parameters() if p.grad is not None]

    def check_zero(out: torch.Tensor, grads: list[torch.Tensor]) -> None:
        values = dict(zip(flipped._states[0].metric_names, out))
        for key in ("loss_fine", "loss_coarse", "valid_rows", "valid_frac"):
            assert float(values[f"eucrop/{key}"]) == 0.0, key
        for name, g in zip(names, grads):
            if name.startswith("eucrop_head."):
                assert not g.any(), name

    data.side_valid[EUCROP][:] = False
    check_zero(*step(flipped, batch))
    main = first_batch(loader, extra=False)
    assert not main.data.side_valid[EUCROP].any()
    check_zero(*step(flipped, main))


def test_the_term_trains_the_head_and_reaches_the_encoder(
    compact_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """An extra-rows step with a nonzero head: the gradient reaches the encoder."""
    ec, ec_side = ec_dirs
    bucket = LeanBucket(2, 3, 5, 1)
    plain, loader = ec_module(
        compact_dir, ec, ec_side, bucket, tiny_model(True), eucrop=True
    )
    moved, _ = ec_module(
        compact_dir, ec, ec_side, bucket, tiny_model(True), eucrop=True
    )
    perturb(moved.model.eucrop_head)
    batch = first_batch(loader, extra=True)
    _, grads_a = step(plain, batch)
    out_b, grads_b = step(moved, batch)
    names = [n for n, p in moved.model.named_parameters() if p.grad is not None]
    diff = {n for n, a, b in zip(names, grads_a, grads_b) if not torch.equal(a, b)}
    assert any(n.startswith("encoder.") for n in diff)
    assert not any(n.startswith("decoder.") for n in diff)
    assert torch.isfinite(out_b).all()


def test_with_compile_glue(
    compact_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """With the exact flags and compile_glue: the eager step's numbers."""
    ec, ec_side = ec_dirs
    bucket = LeanBucket(2, 2, 4, 1)
    flags = {**EXACT, "glue_rewrites": True, "eucrop": True}
    model = tiny_model(True)
    perturb(model.eucrop_head)
    plain, loader = ec_module(
        compact_dir, ec, ec_side, bucket, copy.deepcopy(model), **flags
    )
    compiled, _ = ec_module(
        compact_dir,
        ec,
        ec_side,
        bucket,
        copy.deepcopy(model),
        **flags,
        compile_glue=True,
    )
    batch = first_batch(loader, extra=True)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    assert plain._states[0].metric_names == compiled._states[0].metric_names
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)


def test_checkpoint_loads_without_the_head(tmp_path: Path) -> None:
    """Training-only: a model rebuilt without the head loads a checkpoint saved with it."""
    from olmo_core.distributed.checkpoint import (
        load_model_and_optim_state,
        save_model_and_optim_state,
    )

    trained = tiny_model(True)
    with torch.no_grad():
        for p in trained.parameters():
            p.add_(0.01)
    save_model_and_optim_state(tmp_path / "model_and_optim", trained)
    fresh = tiny_model(False)
    load_model_and_optim_state(tmp_path / "model_and_optim", fresh)
    named = dict(trained.named_parameters())
    for name, p in fresh.named_parameters():
        assert torch.equal(p, named[name]), name


def test_recipe_reads_the_env(
    monkeypatch: pytest.MonkeyPatch,
    ec_dirs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """FR_LEAN_EXTRA_ROWS / FR_EUCROP*: unset off everywhere; set: the settings.

    Sources, shares, side layers, head and module fields.
    """
    import lean_common as lc

    for name in (
        "FR_LEAN_EXTRA_ROWS",
        "FR_EUCROP",
        "FR_EUCROP_W",
        "FR_EUCROP_COARSE_W",
        "FR_EUCROP_CB",
        "FR_EUCROP_CB_CAP",
        "FR_EUCROP_STATS",
        "FR_EUCROP_DIR",
        "FR_EUCROP_DIR_WIDE",
        "FR_EUCROP_HIDDEN",
        "FR_LEAN_BUCKETS",
        "FR_OSM_LANDUSE",
    ):
        monkeypatch.delenv(name, raising=False)
    common = lean_bench.common_components("eucrop_test")
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.eucrop_head_dim is None
    loader = lc.build_dataloader_config(common, 8)
    assert loader.extra_rows is None and loader.extra_sources is None
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert not config.eucrop and config.eucrop_stats is None
    ec, ec_side = ec_dirs
    # Extra rows without the head (the E-B0 control): no side layers.
    monkeypatch.setenv("FR_LEAN_EXTRA_ROWS", f"eu={ec}+{tmp_path / 'w'}:0.15")
    monkeypatch.setenv("FR_LEAN_BUCKETS", "v13_like_wide2")
    loader = lc.build_dataloader_config(common, 8)
    assert loader.extra_rows == {"eu": 0.15, "eu_wide": 0.15}
    assert set(loader.extra_sources) == {WIDE_SOURCE, "eu", "eu_wide"}
    assert loader.extra_sources["eu"].compact_dir == str(ec)
    assert loader.extra_sources["eu"].side_layers is None
    assert lc.extra_rows_spec() == [("eu", [str(ec), str(tmp_path / "w")], 0.15)]
    monkeypatch.setenv("FR_LEAN_EXTRA_ROWS", "eucrop:0.2")
    assert lc.extra_rows_spec() == [("eucrop", list(lc.EXTRA_ROW_SETS["eucrop"]), 0.2)]
    # The head on.
    monkeypatch.setenv("FR_LEAN_EXTRA_ROWS", f"eu={ec}:0.15")
    monkeypatch.setenv("FR_EUCROP", "1")
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.eucrop_head_dim == head_dim() and model.eucrop_head_hidden == 0
    loader = lc.build_dataloader_config(common, 8)
    assert loader.extra_sources["eu"].side_layers == {EUCROP: str(ec) + "_eucrop"}
    assert lc.build_dataset_config(common).side_layers is None
    assert loader.extra_sources[WIDE_SOURCE].side_layers is None
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.eucrop and config.eucrop_weight == pytest.approx(0.1)
    assert config.eucrop_coarse_weight == pytest.approx(0.05)
    assert config.eucrop_class_balance == 0.5 and config.eucrop_class_balance_cap == 10
    assert config.eucrop_stats == str(ec) + "_eucrop/stats/eucrop_px.npz"
    monkeypatch.setenv("FR_EUCROP_W", "0.2")
    monkeypatch.setenv("FR_EUCROP_COARSE_W", "0")
    monkeypatch.setenv("FR_EUCROP_CB", "1.0")
    monkeypatch.setenv("FR_EUCROP_CB_CAP", "none")
    monkeypatch.setenv("FR_EUCROP_STATS", str(ec_side / "stats" / "eucrop_px.npz"))
    monkeypatch.setenv("FR_EUCROP_DIR", str(ec_side))
    monkeypatch.setenv("FR_EUCROP_HIDDEN", "32")
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.eucrop_weight == 0.2 and config.eucrop_coarse_weight == 0.0
    assert (
        config.eucrop_class_balance == 1.0 and config.eucrop_class_balance_cap is None
    )
    assert config.eucrop_stats == str(ec_side / "stats" / "eucrop_px.npz")
    assert lc.build_dataset_config(common).side_layers == {EUCROP: str(ec_side)}
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.eucrop_head_hidden == 32
    monkeypatch.setenv("FR_LEAN_EXTRA_ROWS", "nope:0.1")
    with pytest.raises(ValueError, match="no directories"):
        lc.build_dataloader_config(common, 8)
    monkeypatch.setenv("FR_LEAN_EXTRA_ROWS", f"eu={ec}")
    with pytest.raises(ValueError, match="no ':<share>'"):
        lc.extra_rows_spec()


# ------------------------------------------------------------------ the built sets

SETS = [("fr_ec32", 32), ("fr_ec64", 64)]


@pytest.mark.parametrize(("name", "crop"), SETS)
def test_real_sets(name: str, crop: int) -> None:
    """The built sets load as extra sources next to fr_c32 / fr_c64.

    Their side layers match their rows; no window is on PASTIS or near GLANCE, and no
    labelled window is within 10 km of France.
    """
    set_dir = DATASETS / name
    side = DATASETS / f"{name}_eucrop"
    parent = DATASETS / ("fr_c32" if crop == 32 else "fr_c64")
    if not (set_dir / "meta.json").exists() or not (side / "meta.json").exists():
        pytest.skip(f"{name} not built")
    from olmoearth_pretrain.data.lean_loader import _check_compatible

    modalities = [m["name"] for m in json.loads((parent / "meta.json").read_text())[
        "modalities"
    ]]  # fmt: skip
    main = CompactSourceConfig(
        compact_dir=str(parent), training_modalities=modalities, num_samples=64
    ).build()
    extra = CompactSourceConfig(
        compact_dir=str(set_dir),
        training_modalities=modalities,
        side_layers={EUCROP: str(side)},
    ).build()
    _check_compatible(main, extra, name)
    meta = json.loads((side / "meta.json").read_text())
    check_legend(meta)
    set_meta = json.loads((set_dir / "meta.json").read_text())
    assert meta["parent_build_id"] == set_meta["build_id"]
    present = {m["name"]: m["rows_present"] for m in set_meta["modalities"]}
    assert present["cdl"] == 0
    d = np.load(side / "eval_distance_km.npz")
    assert not d["in_pastis"].any() and not d["near_glance_2km"].any()
    valid = np.load(side / "valid.npy")
    assert not (valid & d["in_france_10km"]).any()  # no label within 10 km
    raw = np.load(set_dir / "raw_side" / "eurocrops.npy", mmap_mode="r")
    layer = np.load(side / f"{EUCROP}.npy", mmap_mode="r")
    rows = np.random.default_rng(0).choice(len(layer), size=64, replace=False)
    plan = np.load(Path(set_meta["plan_file"]))
    for r in rows:
        fine, coarse = legend.side_labels(raw[r, :, :, 0, 0], bool(plan["matched"][r]))
        assert np.array_equal(layer[r, :, :, 0, 0], fine)
        assert np.array_equal(layer[r, :, :, 0, 1], coarse)
        assert (layer[r, :, :, 0, 2] == legend.IGNORE).all()
    assert plan["year"].min() != builder.FRENCH_RPG_YEAR
