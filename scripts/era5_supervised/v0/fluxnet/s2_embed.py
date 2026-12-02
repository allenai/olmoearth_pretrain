"""Frozen OlmoEarth embeddings of FLUXNET windows from the Sentinel-2 archive.

The archive (``dataset_creation/fluxnet/s2_windows.py``) holds Sentinel-2 L2A
scenes per site-year, with a nearest-neighbour SCL layer. Two steps:

* ``index``: one row per archive scene with its acquisition date and the clear
  fraction (SCL vegetation, bare soil, water or snow) in the centre crop;
* ``embed``: for each FLUXNET window ``(site, anchor)`` with ``anchor >= 2016``,
  the input is ``--slots`` anchor-aligned ``--slot-days``-day slots ending at the
  anchor; each slot takes its clearest scene (the most recent on ties), stamped
  with its acquisition date. Slots without a scene are dropped, so the encoder
  sees fewer timesteps. The target period ``[anchor - 8, anchor)`` lies in the
  last slot.

Output of ``embed``: ``<out>/<name>.npz`` (float16 ``mean``: all tokens; ``last``:
tokens of the latest slot; ``centre``: all timesteps of the centre 2x2 patches),
``<out>/<name>_slots.parquet`` (per window: slot dates and clear fractions) and
``<out>/windows.parquet`` (row order: site, anchor, split). Rows follow the ERA5
embeddings' ``windows.parquet`` restricted to 2016+ anchors, so the two concat.

Usage (repo root, in an env with rslearn>=0.1.18 and olmoearth_pretrain)::

    python scripts/era5_supervised/v0/fluxnet/s2_embed.py index --s2-root DIR
    python scripts/era5_supervised/v0/fluxnet/s2_embed.py embed --s2-root DIR --model DIR --name v1_3
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FLUX_ROOT = Path("/weka/dfive-default/rslearn-eai/datasets/fluxnet")
S2_LAYER = "sentinel2_l2a"
SCL_LAYER = "scl"
S2_BANDSET = "B02_B03_B04_B08_B05_B06_B07_B8A_B11_B12_B01_B09"
# SCL 4 vegetation, 5 not vegetated, 6 water, 11 snow; 7 (unclassified) is mostly haze.
CLEAR_SCL = (4, 5, 6, 11)
FIRST_ANCHOR = datetime(2016, 1, 1, tzinfo=UTC)
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def layer_dates(window_dir: Path, layer: str) -> dict[int, str]:
    """Acquisition day (days since 1970-01-01) of each materialized item group of a layer.

    Args:
        window_dir: An archive window directory.
        layer: Layer name.

    Returns:
        ``{day: layer dir name}`` (``layer`` for group 0, ``layer.N`` after).
    """
    items = json.loads((window_dir / "items.json").read_text())
    groups = next(
        x["serialized_item_groups"] for x in items if x["layer_name"] == layer
    )
    out = {}
    for k, group in enumerate(groups):
        name = layer if k == 0 else f"{layer}.{k}"
        if not (window_dir / "layers" / name / "completed").exists():
            continue
        start = datetime.fromisoformat(group[0]["geometry"]["time_range"][0])
        out[(start - EPOCH).days] = name
    return out


def index_window(args: tuple[Path, int]) -> list[dict]:
    """Archive scenes of one site-year with their centre clear fractions.

    Args:
        args: ``(window dir, centre crop size in px)``.

    Returns:
        One dict per scene that has both layers.
    """
    window_dir, crop = args
    meta = json.loads((window_dir / "metadata.json").read_text())
    s2, scl = layer_dates(window_dir, S2_LAYER), layer_dates(window_dir, SCL_LAYER)
    rows = []
    for day in sorted(s2.keys() & scl.keys()):
        c = np.load(window_dir / "layers" / scl[day] / "SCL" / "data.npy")[0, 0]
        h, w = c.shape
        c = c[(h - crop) // 2 : (h + crop) // 2, (w - crop) // 2 : (w + crop) // 2]
        rows.append(dict(
            site_id=meta["options"]["site_id"], day=day, window=window_dir.name, layer=s2[day],
            clear=float(np.isin(c, CLEAR_SCL).mean()), nodata=float((c == 0).mean()),
        ))  # fmt: skip
    return rows


def build_index(s2_root: Path, crop: int, workers: int) -> pd.DataFrame:
    """Index every archive scene.

    Args:
        s2_root: Archive dataset root.
        crop: Centre crop (px) for the clear fraction.
        workers: Processes.

    Returns:
        ``site_id, day, window, layer, clear, nodata, group``.
    """
    dirs = [
        (d, crop)
        for d in sorted((s2_root / "windows").glob("*/*"))
        if (d / "items.json").exists()
    ]
    with multiprocessing.Pool(workers) as pool:
        rows = [
            r
            for part in pool.imap_unordered(index_window, dirs, chunksize=4)
            for r in part
        ]
    group = {d.name: d.parent.name for d, _ in dirs}
    out = pd.DataFrame(rows).sort_values(["site_id", "day"]).reset_index(drop=True)
    out["group"] = out["window"].map(group)
    return out


def pick_slots(
    scenes: pd.DataFrame, anchor: int, slots: int, slot_days: int
) -> pd.DataFrame:
    """The clearest scene of each anchor-aligned slot (the most recent on ties).

    Args:
        scenes: Index rows of one site.
        anchor: Anchor day (days since 1970-01-01).
        slots: Number of slots.
        slot_days: Slot length in days.

    Returns:
        One row per slot that has a scene, oldest first, with column ``slot``.
    """
    start = anchor - slots * slot_days
    s = scenes[
        (scenes["day"] >= start) & (scenes["day"] < anchor) & (scenes["nodata"] < 0.5)
    ]
    s = s.assign(slot=(s["day"] - start) // slot_days)
    best = s.sort_values(["slot", "clear", "day"]).groupby("slot").tail(1)
    return best.sort_values("slot")


def window_inputs(
    windows: pd.DataFrame,
    index: pd.DataFrame,
    s2_root: Path,
    slots: int,
    slot_days: int,
    crop: int,
) -> tuple[list[np.ndarray | None], list[list[datetime]], pd.DataFrame]:
    """Assemble each window's slot stack from the archive.

    Args:
        windows: ``site_id, anchor`` rows.
        index: Output of :func:`build_index`.
        s2_root: Archive dataset root.
        slots: Number of slots.
        slot_days: Slot length in days.
        crop: Centre crop (px) fed to the encoder.

    Returns:
        Per window: ``[12 bands, T, crop, crop]`` uint16 (``None`` without scenes) and
        the T acquisition dates; plus one row per used scene (window position, slot, day, clear).
    """
    by_site = dict(tuple(index.groupby("site_id")))
    arrays, stamps, used = [], [], []
    for pos, (site, anchor) in enumerate(zip(windows["site_id"], windows["anchor"])):
        best = pick_slots(
            by_site.get(site, index.iloc[:0]), int(anchor), slots, slot_days
        )
        if best.empty:
            arrays.append(None)
            stamps.append([])
            continue
        frames = []
        for r in best.itertuples():
            a = np.load(s2_root / "windows" / r.group / r.window / "layers" / r.layer / S2_BANDSET / "data.npy",
                        mmap_mode="r")[:, 0]  # fmt: skip
            h, w = a.shape[-2:]
            frames.append(
                np.asarray(
                    a[
                        :,
                        (h - crop) // 2 : (h + crop) // 2,
                        (w - crop) // 2 : (w + crop) // 2,
                    ]
                )
            )
        arrays.append(np.stack(frames, axis=1))
        stamps.append([EPOCH + timedelta(days=int(d)) for d in best["day"]])
        used += [
            dict(pos=pos, slot=int(r.slot), day=int(r.day), clear=r.clear)
            for r in best.itertuples()
        ]
    return arrays, stamps, pd.DataFrame(used)


def embed(
    model, arrays: list, stamps: list, batch: int, device
) -> dict[str, np.ndarray]:
    """Pooled OlmoEarth tokens per window (NaN rows for windows without scenes).

    Windows are batched by timestep count, so no batch has padded (missing) timesteps
    and the unpooled tokens need no mask.

    Args:
        model: rslearn ``OlmoEarth`` wrapper built with ``token_pooling=False``.
        arrays: Per window ``[C, T, H, W]`` or ``None``.
        stamps: Per window acquisition dates.
        batch: Windows per forward pass.
        device: Torch device.

    Returns:
        ``mean`` / ``last`` / ``centre`` arrays ``[N, D]``.
    """
    import torch
    from rslearn.train.model_context import ModelContext, RasterImage

    n = len(arrays)
    out: dict[str, np.ndarray] = {}
    order = sorted(
        (i for i in range(n) if arrays[i] is not None), key=lambda i: arrays[i].shape[1]
    )
    groups = [
        [i for i in order if arrays[i].shape[1] == t]
        for t in sorted({arrays[i].shape[1] for i in order})
    ]
    chunks = [g[k : k + batch] for g in groups for k in range(0, len(g), batch)]
    with torch.no_grad():
        for done, idx in enumerate(chunks):
            inputs = [
                {S2_LAYER: RasterImage(torch.from_numpy(arrays[i].astype(np.float32)).to(device),
                                       [(t, t) for t in stamps[i]])}
                for i in idx
            ]  # fmt: skip
            tokens = model(
                ModelContext(inputs=inputs, metadatas=[None] * len(idx))
            ).feature_maps[0]
            b, d, h, w, ts = tokens.shape
            t = arrays[idx[0]].shape[1]
            tokens = tokens.float().reshape(b, d, h, w, t, ts // t)
            pooled = {
                "mean": tokens.mean(dim=(2, 3, 4, 5)),
                "last": tokens[:, :, :, :, -1].mean(dim=(2, 3, 4)),
                "centre": tokens[
                    :, :, h // 2 - 1 : h // 2 + 1, w // 2 - 1 : w // 2 + 1
                ].mean(dim=(2, 3, 4, 5)),
            }
            for key, value in pooled.items():
                if key not in out:
                    out[key] = np.full((n, d), np.nan, np.float32)
                out[key][idx] = value.cpu().numpy()
            if done % 20 == 0:
                logger.info("batch %d/%d (T=%d)", done + 1, len(chunks), t)
    return {k: v.astype(np.float16) for k, v in out.items()}


def main() -> None:
    """Run the ``index`` or ``embed`` step from the command line."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("step", choices=["index", "embed"])
    ap.add_argument("--s2-root", required=True)
    ap.add_argument("--root", default=str(FLUX_ROOT))
    ap.add_argument("--out", default=None, help="default <root>/s2_embeddings")
    ap.add_argument("--clear-crop", type=int, default=32)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--model", help="OlmoEarth bundle dir (config.json + weights.pth)")
    ap.add_argument("--name", help="output name, e.g. v1_3_ps8_c64")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--patch-size", type=int, default=8)
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--slots", type=int, default=12)
    ap.add_argument("--slot-days", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument(
        "--limit", type=int, default=0, help="first N windows only (smoke test)"
    )
    a = ap.parse_args()

    s2_root, root = Path(a.s2_root), Path(a.root)
    out = Path(a.out) if a.out else root / "s2_embeddings"
    out.mkdir(parents=True, exist_ok=True)
    if a.step == "index":
        index = build_index(s2_root, a.clear_crop, a.workers)
        index.to_parquet(s2_root / "scene_index.parquet")
        logger.info("%d scenes at %d sites; median clear %.2f", len(index), index["site_id"].nunique(),
                    index["clear"].median())  # fmt: skip
        return

    import torch
    from rslearn.models.olmoearth_pretrain.model import OlmoEarth

    windows = pd.read_parquet(root / "embeddings" / "windows.parquet")
    windows = windows[windows["anchor"] >= (FIRST_ANCHOR - EPOCH).days].reset_index(
        drop=True
    )
    index = pd.read_parquet(s2_root / "scene_index.parquet")
    if a.limit:
        windows = (
            windows[windows["site_id"].isin(index["site_id"])]
            .head(a.limit)
            .reset_index(drop=True)
        )
    windows.to_parquet(out / "windows.parquet")
    arrays, stamps, used = window_inputs(
        windows, index, s2_root, a.slots, a.slot_days, a.crop
    )
    used.to_parquet(out / f"{a.name}_slots.parquet")
    n_t = np.array([0 if x is None else x.shape[1] for x in arrays])
    logger.info(
        "%d windows; timesteps per window: %s",
        len(windows),
        np.bincount(n_t, minlength=a.slots + 1),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OlmoEarth(model_path=a.model, patch_size=a.patch_size, use_legacy_timestamps=False, normalize=True,
                      token_pooling=False, random_initialization=a.random_init).to(device).eval()  # fmt: skip
    np.savez(out / f"{a.name}.npz", **embed(model, arrays, stamps, a.batch, device))
    logger.info("wrote %s", out / f"{a.name}.npz")


if __name__ == "__main__":
    main()
