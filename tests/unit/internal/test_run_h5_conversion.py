"""Tests for the H5 conversion entry point's defaults."""

from pathlib import Path

from olmoearth_pretrain.internal.run_h5_conversion import build_default_config


def test_default_config_builds(tmp_path: Path) -> None:
    """The default modality list passes the converter's checks (no ERA5 with S1)."""
    config = build_default_config()
    config.tile_path = str(tmp_path)
    config.build()
