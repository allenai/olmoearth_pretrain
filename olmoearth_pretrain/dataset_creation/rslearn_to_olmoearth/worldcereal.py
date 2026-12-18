"""Post-process ingested WorldCereal data into the OlmoEarth Pretrain dataset."""

import argparse
import csv
import multiprocessing
from datetime import UTC, datetime

import numpy as np
import tqdm
from rslearn.dataset import Dataset, Window
from rslearn.utils.mp import star_imap_unordered
from rslearn.utils.raster_array import RasterArray
from upath import UPath

from olmoearth_pretrain.data.constants import WORLDCEREAL_NODATA, Modality, TimeSpan
from olmoearth_pretrain.dataset.utils import get_modality_fname

from ..constants import GEOTIFF_RASTER_FORMAT, METADATA_COLUMNS
from ..util import get_modality_temp_meta_fname, get_window_metadata
from .cli import add_common_arguments

START_TIME = datetime(2021, 1, 1, tzinfo=UTC)
END_TIME = datetime(2022, 1, 1, tzinfo=UTC)


# WorldCereal product codes besides the 0/100 classification: 254 is "not cropland"
# (crop-type products only) and 255 is no data.
WORLDCEREAL_NOT_CROPLAND = 254
WORLDCEREAL_PRODUCT_NODATA = 255


def _stack_bands(ndarrays: list[np.ndarray | None]) -> np.ndarray | None:
    """Stack the per-band arrays; a band whose layer is missing is all no data."""
    template = next((x for x in ndarrays if x is not None), None)
    if template is None:
        return None
    return np.concatenate(
        [
            x if x is not None else np.full_like(template, WORLDCEREAL_PRODUCT_NODATA)
            for x in ndarrays
        ],
        axis=0,
    )


def to_olmoearth_values(array: np.ndarray) -> np.ndarray:
    """Map WorldCereal product codes to the values stored in OlmoEarth Pretrain.

    Values from 0 to 100 are kept. 254 ("not cropland") means "not this crop" and
    becomes 0. 255 (no data), and any other value outside 0-100, becomes
    WORLDCEREAL_NODATA, so that missing data is not stored as "not crop".
    """
    out = np.array(array, dtype=np.float32)
    not_cropland = array == WORLDCEREAL_NOT_CROPLAND
    nodata = ~np.isfinite(out) | (out < 0) | (out > 100)
    out[nodata & ~not_cropland] = WORLDCEREAL_NODATA
    out[not_cropland] = 0
    return out


def convert_worldcereal(window: Window, olmoearth_path: UPath) -> None:
    """Add WorldCereal data for this window to the OlmoEarth Pretrain dataset.

    Args:
        window: the rslearn window to read data from.
        olmoearth_path: OlmoEarth Pretrain dataset path to write to.
    """
    ndarrays: list[np.ndarray | None] = []
    assert len(Modality.WORLDCEREAL.band_sets) == 1
    band_set = Modality.WORLDCEREAL.band_sets[0]
    window_metadata = get_window_metadata(window)
    for band in band_set.bands:
        if not window.is_layer_completed(band):
            ndarrays.append(None)
            continue
        ndarrays.append(
            window.data.read_raster(band, [band], GEOTIFF_RASTER_FORMAT).get_chw_array()
        )

    assert len(ndarrays) == len(band_set.bands), (
        f"Expected {len(band_set.bands)} arrays, got {len(ndarrays)}"
    )
    stacked = _stack_bands(ndarrays)
    if stacked is None:
        return None
    concatenated_arrays = to_olmoearth_values(stacked)
    if np.all(concatenated_arrays == WORLDCEREAL_NODATA):
        # No band has data here: leave WorldCereal missing for this window instead of
        # writing a tile that is all nodata.
        return None

    dst_fname = get_modality_fname(
        olmoearth_path,
        Modality.WORLDCEREAL,
        TimeSpan.STATIC,
        window_metadata,
        band_set.get_resolution(),
        "tif",
    )
    GEOTIFF_RASTER_FORMAT.encode_raster(
        path=dst_fname.parent,
        projection=window.projection,
        bounds=window.bounds,
        raster=RasterArray(chw_array=concatenated_arrays),
        fname=dst_fname.name,
    )
    metadata_fname = get_modality_temp_meta_fname(
        olmoearth_path, Modality.WORLDCEREAL, TimeSpan.STATIC, window.name
    )
    metadata_fname.parent.mkdir(parents=True, exist_ok=True)
    with metadata_fname.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        writer.writerow(
            dict(
                crs=window_metadata.crs,
                col=window_metadata.col,
                row=window_metadata.row,
                tile_time=window_metadata.time.isoformat(),
                image_idx="0",
                start_time=START_TIME.isoformat(),
                end_time=END_TIME.isoformat(),
            )
        )


if __name__ == "__main__":
    multiprocessing.set_start_method("forkserver")

    parser = argparse.ArgumentParser(
        description="Post-process OlmoEarth Pretrain data",
    )
    add_common_arguments(parser)
    args = parser.parse_args()

    dataset = Dataset(UPath(args.ds_path))
    olmoearth_path = UPath(args.olmoearth_path)

    jobs = []
    for window in dataset.load_windows(workers=args.workers, show_progress=True):
        jobs.append(
            dict(
                window=window,
                olmoearth_path=olmoearth_path,
            )
        )

    p = multiprocessing.Pool(args.workers)
    outputs = star_imap_unordered(p, convert_worldcereal, jobs)
    for _ in tqdm.tqdm(outputs, total=len(jobs)):
        pass
    p.close()
