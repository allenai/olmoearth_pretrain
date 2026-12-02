"""Every-capture S2/S1 imagery for registry eval datasets, from Strata's packed HDF5 shards.

Strata (allenai/olmoearth_strata, ``olmoearth_strata.data.eval_pack``) packs each eval
window's every-capture fetch into ``<pack_dir>/shard_<k>.h5``, one group per window name:

    s2_10m [T, 4, H, W] uint16 (B02 B03 B04 B08), s2_20m [T, 6, H/2, W/2] uint16
    (B05 B06 B07 B8A B11 B12), s2_scl [T, H/2, W/2] uint8, s2_time [T] float64 (unix s);
    s1 [T, 2, H, W] float16 (vv, vh in dB, NaN = invalid), s1_time [T] float64

plus ``index_*.json`` files mapping window name -> shard. :class:`DensePack` reads one
crop of one window and puts S2 and S1 on a shared timeline (one slot per capture, the
other sensor MISSING there), as a MaskedOlmoEarthSample needs. Added 2026-12-02 for the
Strata dense-dates PASTIS fine-tuning (``pastis_year_aligned_dense_ft``).

Validity follows Strata's own reader (``eval_pack.series_from_packed``): an S2 pixel is valid
when its SCL class is not nodata/saturated/cloud-shadow/cloud/cirrus and every 10 m band is
above 0; an S1 pixel when both bands are finite. 20 m bands and SCL are upsampled to 10 m
as there (bilinear, align_corners=False / nearest), on the crop plus a one-pixel 20 m margin
so the result equals cropping the full upsampled window.
"""

import json
import os
from datetime import UTC, datetime

import numpy as np
import torch
import torch.nn.functional as F

# olmoearth_strata.data.normalize.S2_INVALID_SCL: no data, saturated, cloud shadow,
# cloud medium/high probability, thin cirrus.
S2_INVALID_SCL = (0, 1, 3, 8, 9, 10)


class DensePack:
    """Random access to packed every-capture windows (HDF5 files opened lazily per process)."""

    def __init__(self, pack_dir: str) -> None:
        """Load the window -> shard index of ``pack_dir``."""
        self.dir = pack_dir
        self.index: dict[str, str] = {}
        for fn in sorted(os.listdir(pack_dir)):
            if fn.startswith("index") and fn.endswith(".json"):
                with open(os.path.join(pack_dir, fn)) as f:
                    self.index.update(json.load(f))
        if not self.index:
            raise ValueError(f"no index_*.json in dense pack {pack_dir}")
        # Keyed by pid: handles opened before a DataLoader fork must not be reused.
        self._files: dict[tuple[int, str], object] = {}

    def _group(self, name: str):  # noqa: ANN202
        import h5py

        shard = self.index.get(name)
        if shard is None:
            raise KeyError(f"window {name} not in dense pack {self.dir}")
        key = (os.getpid(), shard)
        if key not in self._files:
            self._files[key] = h5py.File(os.path.join(self.dir, shard), "r")
        return self._files[key][name]  # type: ignore[index]

    @staticmethod
    def _up20(
        g, key: str, rows: slice, cols: slice, mode: str, full: tuple[int, int]
    ) -> np.ndarray:
        """Read a 20 m array's crop (+1 px margin) and upsample it 2x to the 10 m crop."""
        h20, w20 = full[0] // 2, full[1] // 2
        r0, c0 = max(rows.start // 2 - 1, 0), max(cols.start // 2 - 1, 0)
        r1, c1 = min(rows.stop // 2 + 1, h20), min(cols.stop // 2 + 1, w20)
        a = g[key][..., r0:r1, c0:c1]
        squeeze = a.ndim == 3
        t = torch.from_numpy(a.astype(np.float32))
        if squeeze:
            t = t[:, None]
        kw = {"align_corners": False} if mode == "bilinear" else {}
        up = F.interpolate(t, scale_factor=2, mode=mode, **kw)
        # Upsampling a sub-region with clamped edges equals cropping the full upsampled
        # array wherever the region keeps a one-pixel margin (or ends at the window edge).
        up = up[
            ...,
            rows.start - 2 * r0 : rows.stop - 2 * r0,
            cols.start - 2 * c0 : cols.stop - 2 * c0,
        ]
        return (up[:, 0] if squeeze else up).numpy()

    def read(
        self, name: str, rows: slice | None, cols: slice | None
    ) -> dict[str, np.ndarray]:
        """One window crop: s2 [T2,H,W,10] DN, s2_valid, s2_time; s1 [T1,H,W,2] dB, s1_valid, s1_time.

        S2 captures with no valid pixel in the crop are dropped.
        """
        g = self._group(name)
        full = (int(g.attrs["height"]), int(g.attrs["width"]))
        rows = rows if rows is not None else slice(0, full[0])
        cols = cols if cols is not None else slice(0, full[1])
        out: dict[str, np.ndarray] = {}
        h, w = rows.stop - rows.start, cols.stop - cols.start
        if "s2_10m" in g and g["s2_10m"].shape[0]:
            a10 = g["s2_10m"][:, :, rows, cols].astype(np.float32)
            a20 = self._up20(g, "s2_20m", rows, cols, "bilinear", full)
            scl = self._up20(g, "s2_scl", rows, cols, "nearest", full).astype(np.uint8)
            valid = ~np.isin(scl, S2_INVALID_SCL) & (a10 > 0).all(1)
            keep = valid.any(axis=(1, 2))
            vals = np.concatenate([a10, a20], axis=1)[keep]
            out["s2"] = np.moveaxis(vals, 1, -1)
            out["s2_valid"] = valid[keep]
            out["s2_time"] = np.asarray(g["s2_time"][:], np.float64)[keep]
        else:
            out["s2"] = np.zeros((0, h, w, 10), np.float32)
            out["s2_valid"] = np.zeros((0, h, w), bool)
            out["s2_time"] = np.zeros((0,), np.float64)
        if "s1" in g and g["s1"].shape[0]:
            a = g["s1"][:, :, rows, cols].astype(np.float32)
            valid = np.isfinite(a).all(1)
            keep = valid.any(axis=(1, 2))
            out["s1"] = np.moveaxis(np.nan_to_num(a[keep], nan=0.0), 1, -1)
            out["s1_valid"] = valid[keep]
            out["s1_time"] = np.asarray(g["s1_time"][:], np.float64)[keep]
        else:
            out["s1"] = np.zeros((0, h, w, 2), np.float32)
            out["s1_valid"] = np.zeros((0, h, w), bool)
            out["s1_time"] = np.zeros((0,), np.float64)
        return out


def timestamps_from_unix(times: np.ndarray) -> torch.Tensor:
    """Unix seconds [T] -> OlmoEarth timestamps [T, 3] (day, month 0-11, year)."""
    rows = []
    for t in times:
        d = datetime.fromtimestamp(float(t), UTC)
        rows.append((d.day, d.month - 1, d.year))
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 3)
