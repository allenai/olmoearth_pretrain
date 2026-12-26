"""Tests of the near-eval leakage controls (CPU): eval-distance layers, masked side layers, WCm.

``scripts/fast_recipe/build_eval_distance.py`` writes, per compact set, the km from each
row's 128 px sample footprint to the nearest window of each eval (``eval_dist_km`` row
layer), and copies side layers with the rows near named evals invalid (S1m: the OSM
land-use layers near Descals). ``FR_SUP_MASK_NEAR_EVAL`` (``sup_mask_near_eval``, WCm)
makes a supervision modality's target missing in the rows near named evals' windows.

The ``test_real_*`` tests read the built layers on Weka (skipped without them).
"""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.data.lean_loader import (
    CompactSourceConfig,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.train.lean.buckets import WIDE_SOURCE, LeanBucket
from olmoearth_pretrain.train.lean.eval_mask import (
    DEFAULT_EVALS,
    EVAL_DIST,
    check_spec,
    mask_rows,
    near_eval_rows,
    parse_spec,
    resolve_columns,
)
from olmoearth_pretrain.train.train_module import latent_mim as latent_mim_module
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MIS,
    MODALITIES,
    compact_dir,
    masking_config,
)
from tests.unit.train.test_lean_osmlu import GOLDEN_STEPS, NOT_IN_GOLDEN
from tests.unit.train.test_lean_pheno import EXACT, tiny_model
from tests.unit.train.test_lean_pheno import lean_module as pheno_lean_module
from tests.unit.train.test_lean_speedups import (  # noqa: F401  (fixtures)
    digest_threads,
    highest_precision,
    step,
)

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
sys.path.insert(0, str(FAST_RECIPE))

import build_eval_distance as builder  # noqa: E402
import lean_bench  # noqa: E402
import relink_masked_side_meta as relink  # noqa: E402

DATASETS = Path("/weka/dfive-default/josiah/fast_recipe/datasets")
COLUMNS = ["africa_crop_mask", "descals", "ethiopia_crops"]
PLAIN_KEYS = [k for k in GOLDEN_STEPS if k.endswith(",plain")]
WC = "worldcereal"


# ------------------------------------------------------------------ fixtures


def write_dist_layer(
    compact: Path,
    root: Path,
    seed: int = 0,
    columns: list[str] | None = None,
    exact_km: float = 25.0,
    invalid_frac: float = 0.1,
) -> Path:
    """A random ``eval_dist_km`` row layer (0..20 km) with some rows of unknown distance."""
    meta = json.loads((compact / "meta.json").read_text())
    rows = meta["num_rows"]
    columns = columns or COLUMNS
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    dist = rng.uniform(0.0, 20.0, size=(rows, len(columns))).astype(np.float32)
    np.save(root / f"{EVAL_DIST}.npy", dist)
    np.save(root / "valid.npy", rng.random(rows) >= invalid_frac)
    row_meta = {
        "format_version": 1,
        "layer": EVAL_DIST,
        "build_id": f"dist-{seed}",
        "parent_build_id": meta["build_id"],
        "num_rows": rows,
        "crop_px": meta["crop_px"],
        "columns": columns,
        "exact_below_km": exact_km,
    }
    (root / "meta.json").write_text(json.dumps(row_meta))
    return root


@pytest.fixture(scope="module")
def dist_dir(compact_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:  # noqa: F811
    """The fixture set's eval-distance row layer."""
    return write_dist_layer(compact_dir, tmp_path_factory.mktemp("dist") / "evaldist")


def dist_loader(compact: Path, dist: Path | None, bucket: LeanBucket) -> Any:
    """The pheno tests' loader (batch 24, seed 3) with the row layer or not."""
    source = CompactSourceConfig(
        compact_dir=str(compact),
        training_modalities=MODALITIES,
        row_layers={EVAL_DIST: str(dist)} if dist is not None else None,
    ).build()
    loader = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=24,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=[bucket],
        num_io_threads=2,
        prefetch_batches=2,
    ).build(source)
    loader.reshuffle(1)
    return loader


def lean_module(
    compact: Path, dist: Path | None, bucket: LeanBucket, **flags: Any
) -> tuple[Any, Any]:
    """The lean module (eager, fp32, CPU) on the tiny model, bucket 0 prepared; a batch."""
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("evalmask_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    loader = dist_loader(compact, dist, bucket)
    options: dict[str, Any] = {**EXACT, **flags}
    module = LeanLatentMIMTrainModuleConfig(
        **fields, cuda_graphs=False, **options
    ).build(tiny_model(False), device=torch.device("cpu"))
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    module._state(0)
    return module, next(iter(loader))


def digest(module: Any, batch: Any, skip: frozenset[str] = NOT_IN_GOLDEN) -> str:
    """Digest of a step's metric names, values and named gradients (``skip`` left out)."""
    values, grads = step(module, batch)
    h = hashlib.sha256()
    names = module._states[0].metric_names
    keep = [i for i, n in enumerate(names) if n not in skip]
    h.update(json.dumps([names[i] for i in keep]).encode())
    h.update(values[keep].numpy().tobytes())
    named = {id(p): n for n, p in module.model.named_parameters()}
    for p, g in zip(module._grad_params, grads):
        h.update(named[id(p)].encode())
        h.update(g.numpy().tobytes())
    return h.hexdigest()[:16]


def spec(km: float = 5.0, scope: str = "head", **kw: Any) -> dict[str, Any]:
    """``sup_mask_near_eval`` for WorldCereal."""
    return {WC: {"km": km, "evals": list(DEFAULT_EVALS), "scope": scope, **kw}}


def expected_near(dist: Path, rows: np.ndarray, km: float) -> np.ndarray:
    """The rows (file indices) near the default evals, or of unknown distance."""
    values = np.load(dist / f"{EVAL_DIST}.npy")[rows]
    valid = np.load(dist / "valid.npy")[rows]
    cols = [COLUMNS.index(e) for e in DEFAULT_EVALS]
    return (values[:, cols] < km).any(axis=1) | ~valid


def captured_targets(
    module: Any, batch: Any, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, torch.Tensor]:
    """The batch the supervision loss reads in one step, and the step's metrics."""
    seen: list[Any] = []
    original = latent_mim_module.compute_supervision_loss

    def capture(preds: Any, targets: Any, head: Any) -> Any:
        seen.append(targets)
        return original(preds, targets, head)

    monkeypatch.setattr(latent_mim_module, "compute_supervision_loss", capture)
    values, _ = step(module, batch)
    monkeypatch.setattr(latent_mim_module, "compute_supervision_loss", original)
    assert len(seen) == 1
    return seen[0], values


# ------------------------------------------------------------------ spec helpers


def test_parse_and_check_spec() -> None:
    """The env grammar, defaults and checks."""
    assert parse_spec("") == {}
    assert parse_spec("worldcereal:5") == {
        WC: {"km": 5.0, "evals": list(DEFAULT_EVALS), "scope": "head"}
    }
    assert parse_spec("worldcereal:2.5@descals+glance, cdl:1@lcmap_lu", "all") == {
        WC: {"km": 2.5, "evals": ["descals", "glance"], "scope": "all"},
        "cdl": {"km": 1.0, "evals": ["lcmap_lu"], "scope": "all"},
    }
    for bad in ("worldcereal", ":5", "worldcereal:5,worldcereal:2"):
        with pytest.raises(ValueError):
            parse_spec(bad)
    with pytest.raises(ValueError, match="scope"):
        parse_spec("worldcereal:5", "decode")
    supervised = ["worldcereal", "cdl"]
    assert check_spec(spec(), supervised) == spec()
    with pytest.raises(ValueError, match="not a supervision head"):
        check_spec({"sentinel2_l2a": spec()[WC]}, supervised)
    with pytest.raises(ValueError, match="km must be > 0"):
        check_spec(spec(km=0.0), supervised)
    with pytest.raises(ValueError, match="scope"):
        check_spec(spec(scope="x"), supervised)
    with pytest.raises(ValueError, match="unknown keys"):
        check_spec(spec(weight=1.0), supervised)


def test_resolve_columns_and_row_helpers() -> None:
    """Column lookup across sources; the near rows and the masked values."""
    meta = {"columns": COLUMNS, "exact_below_km": 25.0}
    assert resolve_columns(spec(), [meta, dict(meta)]) == {WC: [0, 2]}
    with pytest.raises(ValueError, match="different columns"):
        resolve_columns(spec(), [meta, {"columns": COLUMNS[::-1]}])
    with pytest.raises(ValueError, match="no 'eval_dist_km' column"):
        resolve_columns(spec(), [{"columns": ["descals"]}])
    with pytest.raises(ValueError, match="exact range"):
        resolve_columns(spec(km=30.0), [meta])
    with pytest.raises(ValueError, match="no source"):
        resolve_columns(spec(), [])
    dist = torch.tensor([[6.0, 0.0, 7.0], [4.9, 9.0, 9.0], [9.0, 1.0, 5.0], [9, 9, 9]])
    valid = torch.tensor([True, True, True, False])
    near = near_eval_rows(dist, valid, torch.tensor([0, 2]), 5.0)
    assert near.tolist() == [False, True, False, True]
    x = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    out = mask_rows(x, near)
    assert (out[near] == MISSING_VALUE).all()
    assert torch.equal(out[~near], x[~near])


# ------------------------------------------------------------------ the builder


def test_box_gaps_and_distances() -> None:
    """Closest box coordinates; same-zone distances equal the gap at the scale factor."""
    a, b, overlap = builder.box_gap_points(
        np.array([0.0, 0.0, 0.0]),
        np.array([10.0, 10.0, 10.0]),
        np.array([12.0, -5.0, 4.0]),
        np.array([14.0, -1.0, 20.0]),
    )
    assert a.tolist() == [10.0, 0.0, 7.0] and b.tolist() == [12.0, -1.0, 7.0]
    assert overlap.tolist() == [False, False, True]
    from pyproj import Transformer

    # A 1.28 km box at the zone's central meridian (scale 0.9996) and windows 3 km
    # east (overlapping in y), 3 km east and 4 km north (5 km), and overlapping.
    epsg = 32631
    to_ll = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    e0, n0 = 499360.0, 5_000_000.0
    row_box = np.array([[e0, n0, e0 + 1280, n0 + 1280]] * 3)
    offsets = [(1280 + 3000, 0.0), (1280 + 3000, 1280 + 4000), (640.0, 640.0)]
    lon = np.zeros((3, 4))
    lat = np.zeros((3, 4))
    for i, (dx, dy) in enumerate(offsets):
        xs = e0 + dx + np.array([0, 320, 0, 320])
        ys = n0 + dy + np.array([0, 0, 320, 320])
        lon[i], lat[i] = to_ll.transform(xs, ys)
    km = builder.box_distances_km(np.full(3, epsg), row_box, lon, lat)
    assert km[0] == pytest.approx(3.0 / 0.9996, rel=2e-4)
    assert km[1] == pytest.approx(5.0 / 0.9996, rel=2e-4)
    assert km[2] == 0.0


def brute_force_km(fp: dict[str, np.ndarray], win: dict[str, np.ndarray]) -> np.ndarray:
    """Polygon distances in an azimuthal-equidistant projection centred on each row."""
    import shapely
    from pyproj import CRS, Transformer

    out = np.zeros(len(fp["lat"]))
    for r in range(len(out)):
        e = int(fp["epsg"][r])
        x0, y0 = fp["x0"][r] * 10.0, fp["y0"][r] * 10.0
        to_ll = Transformer.from_crs(f"EPSG:{e}", "EPSG:4326", always_xy=True)
        rlon, rlat = to_ll.transform(
            [x0, x0 + 1280, x0 + 1280, x0], [-y0, -y0, -y0 - 1280, -y0 - 1280]
        )
        aeqd = CRS.from_proj4(
            f"+proj=aeqd +lat_0={np.mean(rlat)} +lon_0={np.mean(rlon)} +datum=WGS84"
        )
        fwd = Transformer.from_crs("EPSG:4326", aeqd, always_xy=True)
        poly = shapely.Polygon(list(zip(*fwd.transform(rlon, rlat))))
        best = math.inf
        for w in range(len(win["lat"])):
            ring = (
                win["corners_lon"][w][[0, 1, 3, 2]],
                win["corners_lat"][w][[0, 1, 3, 2]],
            )
            other = shapely.Polygon(list(zip(*fwd.transform(*ring))))
            best = min(best, poly.distance(other) / 1000.0)
        out[r] = best
    return out


def synthetic_windows(rng: np.random.Generator, n: int) -> list[list[Any]]:
    """32 px eval windows scattered across the UTM 31/32 zone boundary (lon 6)."""
    from pyproj import Transformer

    lon = rng.uniform(5.7, 6.3, n)
    lat = rng.uniform(45.0, 45.4, n)
    epsg = np.where(lon < 6.0, 32631, 32632)
    x0 = np.zeros(n)
    y0 = np.zeros(n)
    for e in (32631, 32632):
        m = epsg == e
        tr = Transformer.from_crs("EPSG:4326", f"EPSG:{e}", always_xy=True)
        east, north = tr.transform(lon[m], lat[m])
        x0[m] = np.floor(np.asarray(east) / 10.0)
        y0[m] = np.floor(-np.asarray(north) / 10.0)
    return [
        [None, None, "2020-01-01", "x", "val", f"EPSG:{e}", [a, b, a + 32, b + 32]]
        for e, a, b in zip(epsg.tolist(), x0.tolist(), y0.tolist())
    ]


def test_nearest_box_matches_polygon_distances(tmp_path: Path) -> None:
    """Exact below the cap (errs short only for windows of another zone); bounds above."""
    from pyproj import Transformer

    rng = np.random.default_rng(0)
    path = tmp_path / "windows.json"
    path.write_text(json.dumps({"ev": synthetic_windows(rng, 60)}))
    win = builder.load_eval_windows(str(path))["ev"]
    n = 80
    lon = rng.uniform(5.5, 6.5, n)
    lat = rng.uniform(44.9, 45.5, n)
    epsg = np.where(lon < 6.0, 32631, 32632)
    x0 = np.zeros(n, np.int64)
    y0 = np.zeros(n, np.int64)
    for e in (32631, 32632):
        m = epsg == e
        tr = Transformer.from_crs("EPSG:4326", f"EPSG:{e}", always_xy=True)
        east, north = tr.transform(lon[m], lat[m])
        x0[m] = np.floor(np.asarray(east) / 10.0).astype(np.int64)
        y0[m] = np.floor(-np.asarray(north) / 10.0).astype(np.int64)
    centre = builder.box_lonlat(epsg, x0, y0, x0 + 128, y0 + 128, corners=False)
    fp = dict(epsg=epsg, x0=x0, y0=y0, lon=centre["lon"], lat=centre["lat"])
    exact_km = 8.0
    got, stats = builder.nearest_box_km(fp, win, exact_km)
    ref = brute_force_km(fp, win)
    exact = ref <= exact_km
    assert exact.sum() > 20 and (~exact).sum() > 5 and (ref == 0).sum() >= 1
    diff = got[exact] - ref[exact]
    assert diff.max() <= 1e-3 and diff.min() >= -0.03
    # Beyond the cap: a lower bound, itself above the cap (or exact if computed).
    assert (got[~exact] <= ref[~exact] + 1e-3).all()
    assert (got[~exact] > exact_km - 1e-6).all()
    assert stats["rows_exact"] >= int(exact.sum())


def test_nearest_box_is_exact_just_below_the_cap_at_the_equator(tmp_path: Path) -> None:
    """Code review round 2, N1: the sphere's distances may not push a row past the cap.

    At the equator a diagonal ground distance is ~0.2% shorter than the sphere's, so a
    window corner to corner with the footprint, just inside the cap, needs the slack on
    the exact cut-off (without it the row got the lower bound, above the cap).
    """
    from pyproj import Transformer

    epsg, exact_km = 32631, 8.0
    to_ll = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    # The footprint at the central meridian, 0.7-2 km north of the equator.
    x0, y0 = 50_000, -200
    lon, lat = to_ll.transform((x0 + 64) * 10.0, -(y0 + 64) * 10.0)
    fp = dict(epsg=np.array([epsg]), x0=np.array([x0]), y0=np.array([y0]),
              lon=np.array([lon]), lat=np.array([lat]))  # fmt: skip
    refs = []
    for k, gap in enumerate(range(560, 568)):  # diagonal gaps of ~7.92-8.02 km
        # A 32 px window NE (even k) or SW (odd k, across the equator) of the footprint.
        wx, wy = (
            (x0 + 128 + gap, y0 - gap - 32)
            if k % 2 == 0
            else (x0 - gap - 32, y0 + 128 + gap)
        )
        path = tmp_path / f"windows{k}.json"
        row = [
            None,
            None,
            "2020-01-01",
            "x",
            "val",
            f"EPSG:{epsg}",
            [wx, wy, wx + 32, wy + 32],
        ]
        path.write_text(json.dumps({"ev": [row]}))
        win = builder.load_eval_windows(str(path))["ev"]
        got = float(builder.nearest_box_km(fp, win, exact_km)[0][0])
        ref = float(brute_force_km(fp, win)[0])
        refs.append(ref)
        if ref <= exact_km:
            assert got == pytest.approx(ref, abs=1e-3), (k, got, ref)
        else:
            assert exact_km < got <= ref + 1e-3, (k, got, ref)
    assert min(refs) < exact_km - 0.05 and max(refs) > exact_km  # straddling the cap


def test_windows_step_adds_checked_windows(tmp_path: Path) -> None:
    """Bounds recovered from the rings and checked against each window's metadata."""
    from pyproj import Transformer

    crs = "EPSG:32617"
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    root = tmp_path / "evals" / "toy_year_aligned"
    geometry: list[dict[str, Any]] = []
    for i, (group, split) in enumerate([("train", "train"), ("test", "val")]):
        x0, y0 = 60000 + 40 * i, -470000 - 50 * i
        bounds = [x0, y0, x0 + 32, y0 + 32]
        lon, lat = to_ll.transform(
            [x0 * 10.0, (x0 + 32) * 10.0, (x0 + 32) * 10.0, x0 * 10.0],
            [-y0 * 10.0, -y0 * 10.0, -(y0 + 32) * 10.0, -(y0 + 32) * 10.0],
        )
        name = f"sample_{i}"
        geometry.append(
            dict(name=name, split=split, crs=crs, ring=[list(p) for p in zip(lon, lat)],
                 lon=float(np.mean(lon)), lat=float(np.mean(lat)))
        )  # fmt: skip
        w = root / "windows" / group / name
        w.mkdir(parents=True)
        meta = {
            "projection": {"crs": crs, "x_resolution": 10, "y_resolution": -10},
            "bounds": bounds,
            "time_range": ["2022-01-01T00:00:00+00:00", "2023-01-01T00:00:00+00:00"],
            "options": {
                "lon": -79.5,
                "lat": 42.9,
                "label": "Corn",
                "eval_split": split,
            },
        }
        (w / "metadata.json").write_text(json.dumps(meta))
    base = tmp_path / "base.json"
    base.write_text(
        json.dumps({"other": [[0, 0, "2020-01-01", "x", "val", crs, [0, 0, 32, 32]]]})
    )
    geo = tmp_path / "geo.json"
    geo.write_text(json.dumps({"toy_year_aligned": geometry, "toy": geometry}))
    args = argparse.Namespace(
        base=str(base), geometry=str(geo), add=["toy"], eval_root=str(tmp_path / "evals"),
        out=str(tmp_path / "v2.json"),
    )  # fmt: skip
    builder.step_windows(args)
    out = json.loads((tmp_path / "v2.json").read_text())
    assert out["other"] == json.loads(base.read_text())["other"]
    assert out["toy"] == [
        [
            -79.5,
            42.9,
            "2022-01-01",
            "Corn",
            "train",
            crs,
            [60000, -470000, 60032, -469968],
        ],
        [
            -79.5,
            42.9,
            "2022-01-01",
            "Corn",
            "val",
            crs,
            [60040, -470050, 60072, -470018],
        ],
    ]
    with pytest.raises(FileExistsError):
        builder.step_windows(args)
    geometry[1]["split"] = "test"
    geo.write_text(json.dumps({"toy_year_aligned": geometry}))
    args.out = str(tmp_path / "v2b.json")
    with pytest.raises(ValueError, match="split"):
        builder.step_windows(args)


def write_side_dir(root: Path, rows: int, parent: str, seed: int = 0) -> Path:
    """A minimal OSM land-use side layer (files, valid, stats, meta)."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True)
    np.save(root / "osm_landuse.npy", rng.integers(0, 4, (rows, 4, 4, 1, 2), np.uint8))
    np.save(root / "valid.npy", rng.random(rows) > 0.2)
    frac = rng.random((rows, 3)).astype(np.float32) * (rng.random((rows, 1)) > 0.5)
    np.savez(
        root / "stats.npz", frac=frac, bit_names=np.array(["a", "plantation", "b"])
    )
    (root / "build_log.jsonl").write_text("{}\n")
    meta = {
        "layer": "osm_landuse",
        "build_id": "orig",
        "parent_build_id": parent,
        "num_rows": rows,
        "crop_px": 4,
        "valid_rule": "x",
    }
    (root / "meta.json").write_text(json.dumps(meta))
    return root


def test_mask_side_copies_with_near_rows_invalid(tmp_path: Path) -> None:
    """Valid = old valid and not near; the other files linked; counts in meta.json.

    A row of unknown distance (the distance layer's ``valid.npy`` False) counts as near,
    as on the train side (code review round 2, N4).
    """
    rows = 200
    side = write_side_dir(tmp_path / "side", rows, "p1")
    dist = tmp_path / "dist"
    dist.mkdir()
    rng = np.random.default_rng(1)
    values = rng.uniform(0, 12, (rows, 3)).astype(np.float32)
    known = rng.random(rows) > 0.1
    np.save(dist / f"{EVAL_DIST}.npy", values)
    np.save(dist / "valid.npy", known)
    (dist / "meta.json").write_text(
        json.dumps(
            {
                "build_id": "d1",
                "parent_build_id": "p1",
                "num_rows": rows,
                "columns": COLUMNS,
                "exact_below_km": 25.0,
            }
        )
    )
    out = tmp_path / "side_dm"
    args = argparse.Namespace(
        side=str(side), dist=str(dist), evals=["descals"], km=5.0, out=str(out),
        git_commit="abc",
    )  # fmt: skip
    builder.step_mask_side(args)
    old = np.load(side / "valid.npy")
    near = (values[:, 1] < 5.0) | ~known
    assert (old & ~known & (values[:, 1] >= 5.0)).any()
    new = np.load(out / "valid.npy")
    assert np.array_equal(new, old & ~near)
    assert (
        os.stat(out / "osm_landuse.npy").st_ino
        == os.stat(side / "osm_landuse.npy").st_ino
    )
    assert (out / "stats.npz").exists() and (out / "build_log.jsonl").exists()
    meta = json.loads((out / "meta.json").read_text())
    assert meta["build_id"] != "orig" and meta["parent_build_id"] == "p1"
    assert meta["num_rows"] == rows and meta["crop_px"] == 4
    counts = meta["eval_mask"]["counts"]
    assert counts["removed"] == int((old & near).sum())
    assert counts["valid_after"] == int(new.sum())
    frac = np.load(side / "stats.npz")["frac"][:, 1]
    mass = counts["label_mass"]["plantation"]
    assert mass["row_eq_removed"] == pytest.approx(frac[old & near].sum(), abs=1e-3)
    assert mass["pixels_removed"] == round(frac[old & near].sum() * 16)
    with pytest.raises(FileExistsError):
        builder.step_mask_side(args)
    args.dist, args.out = str(dist), str(tmp_path / "other")
    (dist / "meta.json").write_text(
        json.dumps({"parent_build_id": "p2", "num_rows": rows, "columns": COLUMNS,
                    "exact_below_km": 25.0})
    )  # fmt: skip
    with pytest.raises(ValueError, match="parent_build_id"):
        builder.step_mask_side(args)


def test_relink_masked_side_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Code review round 2, N2: a rebuilt distance layer of the same values relinks.

    Only after checking that the mask is the current distances' (else refused), and
    only meta.json changes.
    """
    rows = 120
    side = write_side_dir(tmp_path / "side", rows, "p1")
    dist = tmp_path / "dist"
    dist.mkdir()
    values = np.random.default_rng(2).uniform(0, 12, (rows, 3)).astype(np.float32)
    np.save(dist / f"{EVAL_DIST}.npy", values)
    np.save(dist / "valid.npy", np.ones(rows, dtype=bool))
    dmeta = {"build_id": "d1", "parent_build_id": "p1", "num_rows": rows,
             "columns": COLUMNS, "exact_below_km": 25.0}  # fmt: skip
    (dist / "meta.json").write_text(json.dumps(dmeta))
    out = tmp_path / "side_dm"
    builder.step_mask_side(argparse.Namespace(
        side=str(side), dist=str(dist), evals=["descals"], km=5.0, out=str(out),
        git_commit="abc",
    ))  # fmt: skip
    meta, old = relink.relinked_meta(str(out))
    assert old is None and meta == json.loads((out / "meta.json").read_text())
    # The distances rebuilt under a new build id, same values: relinked, arrays kept.
    (dist / "meta.json").write_text(json.dumps({**dmeta, "build_id": "d2"}))
    valid_before = (out / "valid.npy").read_bytes()
    meta, old = relink.relinked_meta(str(out))
    assert old == "d1" and meta["eval_mask"]["distances"]["build_id"] == "d2"
    assert meta["eval_mask"]["distances"]["relinked"]["from_build_id"] == "d1"
    saved = json.loads((out / "meta.json").read_text())
    assert saved["eval_mask"]["distances"]["build_id"] == "d1"  # not written yet
    del (
        meta["eval_mask"]["distances"]["build_id"],
        meta["eval_mask"]["distances"]["relinked"],
    )
    del saved["eval_mask"]["distances"]["build_id"]
    assert meta == saved  # nothing else changes
    monkeypatch.setattr(sys, "argv", ["relink", str(out), "--write"])
    assert relink.main() == 0
    saved = json.loads((out / "meta.json").read_text())
    assert saved["eval_mask"]["distances"]["build_id"] == "d2"
    assert relink.relinked_meta(str(out))[1] is None
    # Distances that would mask other rows: refused.
    moved = values.copy()
    moved[:, 1] = np.where(values[:, 1] < 5.0, 6.0, 1.0)
    np.save(dist / f"{EVAL_DIST}.npy", moved)
    with pytest.raises(ValueError, match="differs from the mask"):
        relink.relinked_meta(str(out))
    assert (out / "valid.npy").read_bytes() == valid_before


# ------------------------------------------------------------------ the train module


@pytest.mark.parametrize("key", PLAIN_KEYS)
def test_off_is_the_step_before_the_option(
    compact_dir: Path,  # noqa: F811
    dist_dir: Path,
    key: str,
    highest_precision: None,  # noqa: F811
    digest_threads: None,  # noqa: F811
) -> None:
    """Off: the step is bitwise the base commit's, with the row layer loaded or not."""
    p, g, t, q, _ = key.split(",")
    bucket = LeanBucket(int(p), int(g), int(t), int(q))
    module, batch = pheno_lean_module(compact_dir, bucket, tiny_model(False), **EXACT)
    assert not module.sup_mask_near_eval and module._sup_near is None
    without_layer = digest(module, batch)
    module, batch = lean_module(compact_dir, dist_dir, bucket)
    assert f"row/{EVAL_DIST}" in batch.data.tensors()
    assert not any(n.startswith("sup_mask") for n in module._states[0].metric_names)
    assert digest(module, batch) == without_layer == GOLDEN_STEPS[key]


@pytest.mark.parametrize(
    "bucket", [LeanBucket(2, 3, 5, 1), LeanBucket(1, 4, 3, 1), LeanBucket(4, 2, 6, 2)]
)
def test_head_scope_masks_exactly_the_expected_rows(
    compact_dir: Path,  # noqa: F811
    dist_dir: Path,
    bucket: LeanBucket,
    highest_precision: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On: WorldCereal's head target is missing in exactly the near rows; the rest as off."""
    off, batch = lean_module(compact_dir, dist_dir, bucket)
    on, _ = lean_module(compact_dir, dist_dir, bucket, sup_mask_near_eval=spec())
    near = expected_near(dist_dir, batch.data.rows, 5.0)
    assert near.any() and (~near).any()
    t_off, m_off = captured_targets(off, batch, monkeypatch)
    t_on, m_on = captured_targets(on, batch, monkeypatch)
    near_t = torch.from_numpy(near)
    assert (getattr(t_on, WC)[near_t] == MISSING_VALUE).all()
    assert torch.equal(getattr(t_on, WC)[~near_t], getattr(t_off, WC)[~near_t])
    for name, value in t_off._asdict().items():
        if name != WC and value is not None:
            assert torch.equal(getattr(t_on, name), value), name
    names_on = on._states[0].metric_names
    names_off = off._states[0].metric_names
    rows_metric = m_on[names_on.index(f"sup_mask/{WC}_rows")].item()
    assert rows_metric == pytest.approx(near.mean())
    # The MIM losses and the other heads' losses are the off step's (bitwise).
    changed = {f"train/{off.total_loss_name}", f"supervision/{WC}"}
    for i, name in enumerate(names_off):
        if name not in changed:
            assert m_on[names_on.index(name)].item() == m_off[i].item(), name
    assert (
        m_on[names_on.index(f"supervision/{WC}")]
        != m_off[names_off.index(f"supervision/{WC}")]
    )


def test_all_scope_makes_the_modality_missing(
    compact_dir: Path,  # noqa: F811
    dist_dir: Path,
    highest_precision: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scope all: the near rows' WorldCereal values and token masks are missing."""
    bucket = LeanBucket(2, 3, 5, 1)
    off, batch = lean_module(compact_dir, dist_dir, bucket)
    on, _ = lean_module(
        compact_dir, dist_dir, bucket, sup_mask_near_eval=spec(scope="all")
    )
    near = torch.from_numpy(expected_near(dist_dir, batch.data.rows, 5.0))
    t_off, _ = captured_targets(off, batch, monkeypatch)
    t_on, m_on = captured_targets(on, batch, monkeypatch)
    mask_name = t_on.get_masked_modality_name(WC)
    assert (getattr(t_on, WC)[near] == MISSING_VALUE).all()
    assert (getattr(t_on, mask_name)[near] == MIS).all()
    assert torch.equal(getattr(t_on, WC)[~near], getattr(t_off, WC)[~near])
    assert torch.equal(
        getattr(t_on, mask_name)[~near], getattr(t_off, mask_name)[~near]
    )
    names = on._states[0].metric_names
    assert m_on[names.index(f"sup_mask/{WC}_rows")].item() == pytest.approx(
        near.float().mean().item()
    )


def test_on_with_no_row_near_is_the_off_step(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """Every distance known and above km: bitwise the off step (bar the logged share)."""
    dist = write_dist_layer(compact_dir, tmp_path / "far", invalid_frac=0.0)
    bucket = LeanBucket(2, 3, 5, 1)
    off, batch = lean_module(compact_dir, dist, bucket)
    for scope in ("head", "all"):
        on, _ = lean_module(
            compact_dir, dist, bucket, sup_mask_near_eval=spec(km=1e-6, scope=scope)
        )
        skip = NOT_IN_GOLDEN | {f"sup_mask/{WC}_rows"}
        assert digest(on, batch, skip) == digest(off, batch, skip)


@pytest.mark.parametrize("scope", ["head", "all"])
def test_with_compile_glue(
    compact_dir: Path,  # noqa: F811
    dist_dir: Path,
    scope: str,
    highest_precision: None,  # noqa: F811
) -> None:
    """On, with the exact flags and compile_glue: the eager step's numbers."""
    bucket = LeanBucket(2, 2, 4, 1)
    flags = {"glue_rewrites": True, "sup_mask_near_eval": spec(scope=scope)}
    plain, batch = lean_module(compact_dir, dist_dir, bucket, **flags)
    compiled, _ = lean_module(compact_dir, dist_dir, bucket, **flags, compile_glue=True)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    assert plain._states[0].metric_names == compiled._states[0].metric_names
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)


def test_settings_are_checked(
    compact_dir: Path,  # noqa: F811
    dist_dir: Path,
    tmp_path: Path,
) -> None:
    """On: needs the row layer in every source, its columns, one view."""
    bucket = LeanBucket(2, 3, 5, 1)
    with pytest.raises(ValueError, match="every loader source"):
        lean_module(compact_dir, None, bucket, sup_mask_near_eval=spec())
    other = write_dist_layer(compact_dir, tmp_path / "cols", columns=["descals"])
    with pytest.raises(ValueError, match="column"):
        lean_module(compact_dir, other, bucket, sup_mask_near_eval=spec())
    with pytest.raises(ValueError, match="exact range"):
        lean_module(compact_dir, dist_dir, bucket, sup_mask_near_eval=spec(km=40))
    with pytest.raises(ValueError, match="not a supervision head"):
        lean_module(
            compact_dir,
            dist_dir,
            bucket,
            sup_mask_near_eval={"sentinel1": spec()[WC]},
        )
    with pytest.raises(ValueError, match="num_views"):
        lean_module(
            compact_dir,
            dist_dir,
            bucket,
            sup_mask_near_eval=spec(),
            num_views=2,
            view_contrast="none",
        )


def test_recipe_reads_the_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR_SUP_MASK_NEAR_EVAL*: unset off everywhere; set: every set's layer, the spec."""
    import lean_common as lc

    for name in (
        "FR_SUP_MASK_NEAR_EVAL",
        "FR_SUP_MASK_NEAR_EVAL_SCOPE",
        "FR_ENVCTX",
        "FR_EUCROP",
        "FR_OSM_LANDUSE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FR_LEAN_BUCKETS", "v13_like_wide2")
    monkeypatch.setenv("FR_LEAN_EXTRA_ROWS", "eucrop:0.15")
    common = lean_bench.common_components("evalmask_test")
    assert lc.sup_mask_spec() is None
    assert lc.build_dataset_config(common).row_layers is None
    sources = lc.build_dataloader_config(common, 8).extra_sources
    assert all(src.row_layers is None for src in sources.values())
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.sup_mask_near_eval is None
    monkeypatch.setenv("FR_SUP_MASK_NEAR_EVAL", "worldcereal:5")
    assert lc.build_dataset_config(common).row_layers == {
        EVAL_DIST: os.path.normpath(lc.COMPACT_DIR) + "_evaldist"
    }
    sources = lc.build_dataloader_config(common, 8).extra_sources
    assert set(sources) == {WIDE_SOURCE, "eucrop", "eucrop_wide"}
    for src in sources.values():
        assert src.row_layers == {EVAL_DIST: src.compact_dir + "_evaldist"}
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.sup_mask_near_eval == spec()
    monkeypatch.setenv("FR_SUP_MASK_NEAR_EVAL_SCOPE", "all")
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.sup_mask_near_eval == spec(scope="all")
    monkeypatch.setenv("FR_SUP_MASK_NEAR_EVAL", "0")
    assert lc.build_dataset_config(common).row_layers is None


# ------------------------------------------------------------------ the built layers

SETS = ["fr_c32", "fr_c64", "fr_c32x2", "fr_ec32", "fr_ec64", "fr_ec32b", "fr_ec64b"]
EVALS_V2 = [
    "africa_crop_mask",
    "canada_crops_coarse",
    "canada_crops_fine",
    "descals",
    "ethiopia_crops",
    "glance",
    "lcmap_lu",
    "pastis",
    "us_trees",
]


def test_real_eval_windows_v2() -> None:
    """The v1 windows unchanged, plus every Canada fine window (all splits)."""
    v1_path = Path(builder.EVAL_WINDOWS_V1)
    v2_path = Path(builder.EVAL_WINDOWS)
    if not (v1_path.exists() and v2_path.exists()):
        pytest.skip("eval windows files not on Weka")
    v1 = json.loads(v1_path.read_text())
    v2 = json.loads(v2_path.read_text())
    assert sorted(v2) == sorted([*v1, "canada_crops_fine"])
    assert all(v2[k] == v1[k] for k in v1)
    fine = v2["canada_crops_fine"]
    assert len(fine) == 14566
    assert {r[4] for r in fine} == {"train", "val", "test"}


@pytest.mark.parametrize("name", SETS)
def test_real_eval_distance_layers(name: str) -> None:
    """Shapes, parent, columns; a sample of near rows equals polygon distances."""
    root = DATASETS / f"{name}_evaldist"
    if not (root / "meta.json").exists():
        pytest.skip(f"{root} not built")
    meta = json.loads((root / "meta.json").read_text())
    parent = json.loads((DATASETS / name / "meta.json").read_text())
    assert meta["parent_build_id"] == parent["build_id"]
    assert meta["num_rows"] == parent["num_rows"]
    assert meta["crop_px"] == parent["crop_px"]
    assert meta["columns"] == EVALS_V2
    assert meta["m-eurosat"] == "no geolocation"
    dist = np.load(root / f"{EVAL_DIST}.npy", mmap_mode="r")
    assert dist.shape == (parent["num_rows"], len(meta["columns"]))
    assert dist.dtype == np.float32
    assert np.load(root / "valid.npy").all()
    # The lean loader takes it as a row layer of the set.
    src = CompactSourceConfig(
        compact_dir=str(DATASETS / name),
        training_modalities=MODALITIES,
        num_samples=2000,
        row_layers={EVAL_DIST: str(root)},
    ).build()
    src.prepare()
    assert np.array_equal(
        src.row_values[EVAL_DIST], np.asarray(dist[:2000])[src.sample_indices]
    )
    src.close()
    if name.startswith("fr_ec"):
        return
    fp = dict(np.load(root / "footprint.npz"))
    windows = builder.load_eval_windows(meta["eval_windows"]["file"])
    rng = np.random.default_rng(0)
    for ev in ("descals", "africa_crop_mask"):
        k = meta["columns"].index(ev)
        rows = rng.choice(
            np.flatnonzero(np.asarray(dist[:, k]) < 6.0), 8, replace=False
        )
        win = windows[ev]
        sub = {key: fp[key][rows] for key in ("epsg", "x0", "y0", "lon", "lat")}
        near = np.zeros(len(win["lat"]), bool)
        for r in range(len(rows)):
            dlat = np.abs(win["lat"] - sub["lat"][r])
            near |= dlat < 0.2
        win_sub = {key: v[near] for key, v in win.items()}
        ref = brute_force_km(sub, win_sub)
        assert np.allclose(np.asarray(dist[rows, k]), ref, atol=0.03), (ev, rows)


@pytest.mark.parametrize("name", ["fr_c32", "fr_c64", "fr_c32x2"])
def test_real_masked_osmlu(name: str) -> None:
    """``<set>_osmlu_dm``: valid = the layer's valid and not within 5 km of Descals."""
    out = DATASETS / f"{name}_osmlu_dm"
    if not (out / "meta.json").exists():
        pytest.skip(f"{out} not built")
    side = DATASETS / f"{name}_osmlu"
    dist_dir = DATASETS / f"{name}_evaldist"
    meta = json.loads((out / "meta.json").read_text())
    dmeta = json.loads((dist_dir / "meta.json").read_text())
    dist = np.load(dist_dir / f"{EVAL_DIST}.npy", mmap_mode="r")
    near = np.asarray(dist[:, dmeta["columns"].index("descals")]) < 5.0
    old = np.load(side / "valid.npy")
    assert np.array_equal(np.load(out / "valid.npy"), old & ~near)
    smeta = json.loads((side / "meta.json").read_text())
    assert meta["parent_build_id"] == smeta["parent_build_id"]
    assert meta["build_id"] != smeta["build_id"]
    assert meta["eval_mask"]["evals"] == ["descals"] and meta["eval_mask"]["km"] == 5.0
    assert meta["eval_mask"]["counts"]["removed"] == int((old & near).sum())
    src = CompactSourceConfig(
        compact_dir=str(DATASETS / name),
        training_modalities=MODALITIES,
        num_samples=2000,
        side_layers={"osm_landuse": str(out)},
    ).build()
    src.prepare()
    want = (old & ~near)[:2000][src.sample_indices]
    assert np.array_equal(src.side_valid["osm_landuse"], want)
    src.close()
    same = (
        os.stat(out / "osm_landuse.npy").st_ino
        == os.stat(side / "osm_landuse.npy").st_ino
    )
    assert same or os.path.getsize(out / "osm_landuse.npy") == os.path.getsize(
        side / "osm_landuse.npy"
    )
