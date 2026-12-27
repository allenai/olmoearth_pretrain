r"""Run the conversion of a dataset to h5py files.

This script is used to convert a dataset to h5py files.

The modalities support can be changed in the script or by overriding the supported_modality_names argument with an escaped list

Usage:
    python run_h5_conversion.py --tile-path=TILE_PATH --supported-modality-names="\[sentinel2_l2a,sentinel1,worldcover\]" --compression=zstd --compression_opts=3 --tile_size=128

The h5 folder goes under TILE_PATH unless --output_root=PATH is given. A build never
rewrites an existing h5 folder unless --overwrite=true. A modality whose CSV and tiles
live elsewhere can be read from its own root with --modality_tile_paths.worldcereal=PATH.
"""

import logging
import sys
from collections.abc import Callable
from typing import Any

from olmo_core.utils import prepare_cli_environment

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5pyConfig

logger = logging.getLogger(__name__)


def build_default_config() -> ConvertToH5pyConfig:
    """Build the default configuration for H5 conversion."""
    return ConvertToH5pyConfig(
        tile_path="",
        supported_modality_names=[
            Modality.SENTINEL2_L2A.name,
            Modality.SENTINEL1.name,
            Modality.LANDSAT.name,
            Modality.WORLDCOVER.name,
            Modality.OPENSTREETMAP_RASTER.name,
            Modality.WORLDCEREAL.name,
            Modality.SRTM.name,
            # No time-only modality such as ERA5_10: the converter refuses to build
            # one together with sentinel1 (see ConvertToH5py). Build ERA5 without S1
            # by passing --supported_modality_names.
            Modality.NAIP_10.name,
        ],
        multiprocessed_h5_creation=True,
    )


def main(config_builder: Callable = build_default_config, *args: Any) -> None:
    """Parse arguments, build config, and run the H5 conversion."""
    prepare_cli_environment()

    script, *overrides = sys.argv

    # Create the configuration object from arguments
    default_config = config_builder()
    config = default_config.merge(overrides)
    logger.info(f"Configuration overrides: {overrides}")
    logger.info(f"Configuration loaded: {config}")

    # Build and run the converter
    converter = config.build()
    logger.info("Starting H5 conversion process...")
    converter.run()
    logger.info("H5 conversion process finished.")


if __name__ == "__main__":
    main()
