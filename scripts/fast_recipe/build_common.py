"""Helpers shared by the fast-recipe dataset builders (``build_*.py``; numpy and pyproj).

* **H5 sample geometry.** In the osm_sampling grid (``research/eurolu_data/
  h5_sample_grid.npz``, fast-recipe folder) and the EuroCrops candidates, H5 sample
  ``sub`` (0..3) is a 128 px subtile of the 256 px rslearn UTM grid tile ``(col, row)``
  with top-left pixel ``x0 = col*256 + (sub%2)*128``, ``y0 = row*256 + (sub//2)*128``
  (validated against the stored OSM building band: section 2.5 of
  ``research/eurolu_feasibility.md``). Pixels are 10 m of the tile's zone, pixel row =
  -northing / 10 (rslearn's convention, also the eval windows').
* **Lon/lat of pixel boxes**, per zone (:func:`box_lonlat`).
* **The unit sphere** for k-d trees of lon/lat points, and its chords.
* **meta.json**: atomic JSON and the builder's repo commit.

No torch: the builders' worker processes import their modules.
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404 (git rev-parse only)
from typing import Any

import numpy as np

TILE_PX = 256  # rslearn grid tile side
SAMPLE_PX = 128  # H5 sample (subtile) side
PIXEL_M = 10.0
# The sphere of the k-d trees: the mean Earth radius (IUGG); build_eucrop's legacy
# centre distances used 6371.0.
EARTH_KM = 6371.0088


# --------------------------------------------------------------------------- geometry


def subtile_xy(
    col: np.ndarray, row: np.ndarray, sub: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Top-left pixel ``(x0, y0)`` (int64) of H5 subtile ``sub`` of grid tile ``(col, row)``."""
    col, row, sub = (np.asarray(a).astype(np.int64) for a in (col, row, sub))
    return col * TILE_PX + (sub % 2) * SAMPLE_PX, row * TILE_PX + (sub // 2) * SAMPLE_PX


def grid_sample_xy(
    grid: Any, si: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EPSG and top-left pixel of osm_sampling H5 samples ``si`` (``grid``: the grid npz)."""
    x0, y0 = subtile_xy(grid["col"][si], grid["row"][si], grid["sub"][si])
    return grid["epsg"][si].astype(np.int64), x0, y0


def box_lonlat(
    epsg: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    corners: bool = True,
) -> dict[str, np.ndarray]:
    """Lon/lat of pixel boxes ``[x0, x1] x [y0, y1]``, each in its zone ``epsg``.

    Returns ``lon``, ``lat`` (the centres) and, with ``corners``, ``corners_lon`` and
    ``corners_lat`` (``[n, 4]``: ``(x0, y0), (x1, y0), (x0, y1), (x1, y1)``).
    """
    from pyproj import Transformer

    epsg = np.asarray(epsg)
    n = len(epsg)
    out = {"lon": np.zeros(n), "lat": np.zeros(n)}
    if corners:
        out["corners_lon"] = np.zeros((n, 4))
        out["corners_lat"] = np.zeros((n, 4))
    for e in np.unique(epsg):
        m = epsg == e
        tr = Transformer.from_crs(f"EPSG:{int(e)}", "EPSG:4326", always_xy=True)
        out["lon"][m], out["lat"][m] = tr.transform(
            (x0[m] + x1[m]) / 2.0 * PIXEL_M, -(y0[m] + y1[m]) / 2.0 * PIXEL_M
        )
        if corners:
            for k, (xs, ys) in enumerate(((x0, y0), (x1, y0), (x0, y1), (x1, y1))):
                out["corners_lon"][m, k], out["corners_lat"][m, k] = tr.transform(
                    xs[m] * PIXEL_M, -ys[m] * PIXEL_M
                )
    return out


def unit_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """``[n, 3]`` points on the unit sphere."""
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def chord_of_km(km: np.ndarray | float, earth_km: float = EARTH_KM) -> np.ndarray:
    """Unit-sphere chord length of a great-circle distance in km."""
    return 2.0 * np.sin(np.minimum(np.asarray(km, float) / earth_km, np.pi) / 2.0)


def km_of_chord(chord: np.ndarray, earth_km: float = EARTH_KM) -> np.ndarray:
    """Great-circle km of a unit-sphere chord length."""
    return 2.0 * earth_km * np.arcsin(np.clip(np.asarray(chord, float) / 2.0, 0.0, 1.0))


# --------------------------------------------------------------------------- meta.json


def save_json(path: str, obj: Any) -> None:
    """Write ``obj`` as indented JSON, atomically (a temporary file, then a rename)."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def _commit_from_git_dir(git: str) -> str | None:
    """The HEAD commit read from a ``.git`` directory's files (None if unreadable)."""
    try:
        with open(os.path.join(git, "HEAD")) as f:
            head = f.read().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        path = os.path.join(git, ref)
        if os.path.exists(path):
            with open(path) as f:
                return f.read().strip()
        with open(os.path.join(git, "packed-refs")) as f:
            for line in f:
                if line.strip().endswith(" " + ref):
                    return line.split()[0]
    except OSError:
        pass
    return None


def git_commit(override: str | None = None) -> str:
    """``override``, else the commit of the repo the builders run from (or ``unknown``).

    ``git rev-parse HEAD`` (worktrees too), else the ``.git`` directory's files (no git
    binary, or a repo of another owner).
    """
    if override:
        return override
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        return subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=here,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return _commit_from_git_dir(os.path.join(here, "..", "..", ".git")) or "unknown"
