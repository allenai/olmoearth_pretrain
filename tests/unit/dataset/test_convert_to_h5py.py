"""Unit tests for convert_to_h5py module."""

import dataclasses
import random
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from upath import UPath

import olmoearth_pretrain.dataset.convert_to_h5py as convert_to_h5py_module
from olmoearth_pretrain.data.constants import Modality, ModalitySpec, TimeSpan
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5py
from olmoearth_pretrain.dataset.parse import parse_dataset


@pytest.fixture
def sample_timestamps_dict() -> dict[ModalitySpec, np.ndarray]:
    """Create a sample timestamps dictionary for testing."""
    return {
        Modality.SENTINEL1: np.array([[1, 1, 2020], [2, 1, 2020], [3, 1, 2020]]),
        Modality.SENTINEL2: np.array([[1, 1, 2020], [2, 1, 2020]]),
        Modality.LANDSAT: np.array([[1, 1, 2020]]),
    }


def test_find_longest_timestamps_array(
    sample_timestamps_dict: dict[ModalitySpec, np.ndarray],
) -> None:
    """Test finding the longest timestamps array."""
    converter = ConvertToH5py(
        tile_path=UPath("dummy_path"),
        supported_modalities=list(sample_timestamps_dict.keys()),
    )

    longest_array = converter._find_longest_timestamps_array(sample_timestamps_dict)
    assert len(longest_array) == 3
    assert np.array_equal(longest_array, sample_timestamps_dict[Modality.SENTINEL1])


def test_find_longest_timestamps_array_equal_length() -> None:
    """Test finding longest timestamps array with equal length arrays."""
    timestamps_dict: dict[ModalitySpec, np.ndarray] = {
        Modality.SENTINEL1: np.array([[1, 1, 2020], [2, 1, 2020]]),
        Modality.SENTINEL2: np.array([[1, 1, 2020], [2, 1, 2020]]),
    }

    converter = ConvertToH5py(
        tile_path=UPath("dummy_path"),
        supported_modalities=list(timestamps_dict.keys()),
    )

    longest_array = converter._find_longest_timestamps_array(timestamps_dict)
    assert len(longest_array) == 2
    # Should return the first one when lengths are equal
    assert np.array_equal(longest_array, timestamps_dict[Modality.SENTINEL1])


def test_create_missing_timesteps_masks(
    sample_timestamps_dict: dict[ModalitySpec, np.ndarray],
) -> None:
    """Test creating missing timesteps masks."""
    converter = ConvertToH5py(
        tile_path=UPath("dummy_path"),
        supported_modalities=list(sample_timestamps_dict.keys()),
    )

    longest_array = sample_timestamps_dict[Modality.SENTINEL1]
    masks = converter._create_missing_timesteps_masks(
        sample_timestamps_dict, longest_array
    )

    # Check masks for each modality
    assert masks[Modality.SENTINEL1.name].all()  # All timestamps present
    assert masks[Modality.SENTINEL2.name].sum() == 2  # First two present
    assert masks[Modality.LANDSAT.name].sum() == 1  # Only first present


def test_create_missing_timesteps_masks_all_match() -> None:
    """Test creating masks when all timestamps match."""
    timestamps_dict: dict[ModalitySpec, np.ndarray] = {
        Modality.SENTINEL1: np.array([[1, 1, 2020], [2, 1, 2020]]),
        Modality.SENTINEL2: np.array([[1, 1, 2020], [2, 1, 2020]]),
    }

    converter = ConvertToH5py(
        tile_path=UPath("dummy_path"),
        supported_modalities=list(timestamps_dict.keys()),
    )

    longest_array = timestamps_dict[Modality.SENTINEL1]
    masks = converter._create_missing_timesteps_masks(timestamps_dict, longest_array)

    assert masks[Modality.SENTINEL1.name].all()  # All timestamps present
    assert masks[Modality.SENTINEL2.name].all()  # All timestamps present


def _h5_contents(h5py_dir: UPath) -> dict[str, dict[str, np.ndarray]]:
    """Every dataset of every sample_*.h5 file under h5py_dir, keyed by file name."""
    contents: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted(h5py_dir.glob("sample_*.h5")):
        with h5py.File(path, "r") as h5file:
            items: dict[str, np.ndarray] = {}
            h5file.visititems(
                lambda name, obj: items.__setitem__(name, obj[()])
                if isinstance(obj, h5py.Dataset)
                else None
            )
            contents[path.name] = items
    return contents


def test_staged_build_matches_single_job_build(
    tmp_path: Path,
    prepare_samples_and_supported_modalities: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Process -> prepare -> write over 2 shards writes the same h5s as stage "all".

    Every call lists the samples in a different order (as image_tiles_to_samples does
    across processes), and the second staged build reuses the processed samples of an
    earlier, differently sharded "process" run instead of loading any sample.
    """
    prepare_samples, supported_modalities = prepare_samples_and_supported_modalities
    base_samples = prepare_samples(tmp_path)
    samples = [
        dataclasses.replace(
            sample,
            grid_tile=dataclasses.replace(
                sample.grid_tile, col=sample.grid_tile.col + i
            ),
        )
        for i in range(5)
        for sample in base_samples
    ]
    rng = random.Random(0)

    def shuffled_samples(*args: Any, **kwargs: Any) -> list:
        order = list(samples)
        rng.shuffle(order)
        return order

    monkeypatch.setattr(convert_to_h5py_module, "parse_dataset", lambda *a, **k: None)
    monkeypatch.setattr(
        convert_to_h5py_module, "image_tiles_to_samples", shuffled_samples
    )
    modalities = [m for m in supported_modalities if m != Modality.LATLON]

    def build(folder: str, **kwargs: Any) -> ConvertToH5py:
        converter = ConvertToH5py(
            tile_path=UPath(tmp_path),
            supported_modalities=modalities,
            multiprocessed_sample_processing=False,
            multiprocessed_h5_creation=False,
            **kwargs,
        )
        converter.h5py_folder = folder
        return converter

    single = build("single")
    single.run()
    assert single.h5py_dir is not None
    single_contents = _h5_contents(single.h5py_dir)
    assert len(single_contents) > 0

    def staged_build(folder: str, work_dir: UPath, **kwargs: Any) -> UPath:
        for stage, shards in (
            ("process", range(2)),
            ("prepare", [0]),
            ("write", range(2)),
        ):
            for shard_index in shards:
                build(
                    folder,
                    stage=stage,
                    num_shards=2,
                    shard_index=shard_index,
                    work_dir=work_dir,
                    **kwargs,
                ).run()
        assert single.h5py_dir is not None
        return UPath(str(single.h5py_dir).replace("/single", f"/{folder}"))

    def assert_matches_single(staged_dir: UPath) -> None:
        staged_contents = _h5_contents(staged_dir)
        assert single_contents.keys() == staged_contents.keys()
        for name, items in single_contents.items():
            assert items.keys() == staged_contents[name].keys()
            for key, value in items.items():
                np.testing.assert_array_equal(value, staged_contents[name][key])
        assert single.h5py_dir is not None
        assert (single.h5py_dir / single.sample_metadata_fname).read_text() == (
            staged_dir / single.sample_metadata_fname
        ).read_text()

    assert_matches_single(staged_build("staged", UPath(tmp_path / "work")))

    # An earlier "process" run with 3 shards; reusing it must not load any sample.
    previous = UPath(tmp_path / "previous")
    for shard_index in range(3):
        build(
            "unused",
            stage="process",
            num_shards=3,
            shard_index=shard_index,
            work_dir=previous,
        ).run()

    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a reused sample was processed again")

    monkeypatch.setattr(ConvertToH5py, "_remove_bad_modalities_from_sample", fail)
    assert_matches_single(
        staged_build("reused", UPath(tmp_path / "work2"), reuse_processed_dir=previous)
    )


def test_output_root_keeps_layout_and_refuses_overwrite(
    tmp_path: Path, prepare_samples_and_supported_modalities: tuple
) -> None:
    """output_root moves the h5 folder; a second build into it is refused."""
    prepare_samples, supported_modalities = prepare_samples_and_supported_modalities
    samples = prepare_samples(tmp_path)
    modalities = [m for m in supported_modalities if m != Modality.LATLON]
    tile_path = UPath(tmp_path / "tiles")
    output_root = UPath(tmp_path / "out")

    def build(**kwargs: Any) -> ConvertToH5py:
        return ConvertToH5py(
            tile_path=tile_path,
            output_root=output_root,
            supported_modalities=modalities,
            multiprocessed_h5_creation=False,
            **kwargs,
        )

    first = build()
    first.prepare_h5_dataset(samples)
    assert first.h5py_dir is not None
    relative = Path(str(first.h5py_dir)).relative_to(tmp_path / "out")
    assert relative.parts == (
        f"{first.h5py_folder}{first.compression_settings_suffix}"
        f"{first.image_tile_size_suffix}",
        "_".join(sorted(m.name for m in modalities)),
        str(len(samples) * first.num_subtiles),
    )
    assert (first.h5py_dir / "sample_0.h5").exists()
    assert not (tmp_path / "tiles").exists()

    with pytest.raises(FileExistsError):
        build().prepare_h5_dataset(samples)
    build(overwrite=True).prepare_h5_dataset(samples)


def test_write_stage_requires_prepared_output_root(
    tmp_path: Path,
    prepare_samples_and_supported_modalities: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write stage pointed at a different output_root than prepare fails."""
    prepare_samples, supported_modalities = prepare_samples_and_supported_modalities
    samples = prepare_samples(tmp_path)
    monkeypatch.setattr(convert_to_h5py_module, "parse_dataset", lambda *a, **k: None)
    monkeypatch.setattr(
        convert_to_h5py_module, "image_tiles_to_samples", lambda *a, **k: samples
    )
    modalities = [m for m in supported_modalities if m != Modality.LATLON]
    work_dir = UPath(tmp_path / "work")

    def stage(name: str, output_root: str) -> None:
        ConvertToH5py(
            tile_path=UPath(tmp_path),
            output_root=UPath(tmp_path / output_root),
            supported_modalities=modalities,
            multiprocessed_sample_processing=False,
            multiprocessed_h5_creation=False,
            stage=name,
            work_dir=work_dir,
        ).run()

    stage("process", "a")
    stage("prepare", "a")
    with pytest.raises(FileNotFoundError):
        stage("write", "b")
    stage("write", "a")

    # A second prepare into the finished build is refused, and the write stage then has
    # no filtered samples to write from: the earlier prepare's pickle is gone.
    with pytest.raises(FileExistsError):
        stage("prepare", "a")
    with pytest.raises(FileNotFoundError):
        stage("write", "a")


def test_pickles_from_other_settings_are_not_merged_or_reused(
    tmp_path: Path,
    prepare_samples_and_supported_modalities: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Process pickles hold tile paths, so other settings may not merge or reuse them."""
    prepare_samples, supported_modalities = prepare_samples_and_supported_modalities
    samples = prepare_samples(tmp_path)
    monkeypatch.setattr(convert_to_h5py_module, "parse_dataset", lambda *a, **k: None)
    monkeypatch.setattr(
        convert_to_h5py_module, "image_tiles_to_samples", lambda *a, **k: samples
    )
    modalities = [m for m in supported_modalities if m != Modality.LATLON]
    work_dir = UPath(tmp_path / "work")

    def converter(stage: str, **kwargs: Any) -> ConvertToH5py:
        return ConvertToH5py(
            tile_path=UPath(tmp_path),
            output_root=UPath(tmp_path / "out"),
            supported_modalities=modalities,
            multiprocessed_sample_processing=False,
            multiprocessed_h5_creation=False,
            stage=stage,
            work_dir=work_dir,
            **kwargs,
        )

    converter("process").run()
    other = {"modality_tile_paths": {Modality.WORLDCOVER: UPath(tmp_path / "other")}}
    with pytest.raises(ValueError, match="other settings"):
        converter("prepare", **other).run()
    reuse = {"reuse_processed_dir": work_dir}
    assert (
        converter("process", **reuse, **other)._load_reusable_processed_samples() == {}
    )
    assert len(converter("process", **reuse)._load_reusable_processed_samples()) == len(
        samples
    )


def test_parse_dataset_modality_paths(tmp_path: Path) -> None:
    """A modality with its own tile root is parsed from that root's CSV and tiles."""
    header = "crs,col,row,tile_time,image_idx,start_time,end_time\n"
    row = (
        "EPSG:32610,1,-2,2021-06-30T00:00:00+00:00,{idx},"
        "{start}T00:00:00+00:00,{end}T00:00:00+00:00\n"
    )
    default_root, other_root = tmp_path / "default", tmp_path / "other"
    for root, modality, time_span in (
        (default_root, Modality.SENTINEL2_L2A, TimeSpan.YEAR),
        (other_root, Modality.WORLDCEREAL, TimeSpan.STATIC),
    ):
        root.mkdir()
        csv_name = (
            f"{modality.get_tile_resolution()}_{modality.name}"
            f"{time_span.get_suffix()}.csv"
        )
        (root / csv_name).write_text(
            header + row.format(idx=0, start="2021-01-01", end="2021-02-01")
        )

    tiles = parse_dataset(
        UPath(default_root),
        [Modality.SENTINEL2_L2A, Modality.WORLDCEREAL],
        modality_paths={Modality.WORLDCEREAL: UPath(other_root)},
    )
    (worldcereal_tile,) = tiles[Modality.WORLDCEREAL][TimeSpan.STATIC]
    (sentinel2_tile,) = tiles[Modality.SENTINEL2_L2A][TimeSpan.YEAR]
    for fname in worldcereal_tile.band_sets.values():
        assert str(fname).startswith(str(other_root))
    for fname in sentinel2_tile.band_sets.values():
        assert str(fname).startswith(str(default_root))


def test_reuse_skips_samples_whose_tiles_changed(
    tmp_path: Path,
    prepare_samples_and_supported_modalities: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A processed sample is reused only for the same parsed tiles and images."""
    prepare_samples, supported_modalities = prepare_samples_and_supported_modalities
    current = {"samples": prepare_samples(tmp_path)}
    monkeypatch.setattr(convert_to_h5py_module, "parse_dataset", lambda *a, **k: None)
    monkeypatch.setattr(
        convert_to_h5py_module,
        "image_tiles_to_samples",
        lambda *a, **k: current["samples"],
    )
    modalities = [m for m in supported_modalities if m != Modality.LATLON]

    def process(work: str, **kwargs: Any) -> None:
        ConvertToH5py(
            tile_path=UPath(tmp_path),
            supported_modalities=modalities,
            multiprocessed_sample_processing=False,
            multiprocessed_h5_creation=False,
            stage="process",
            work_dir=UPath(tmp_path / work),
            **kwargs,
        ).run()

    process("first")
    processed: list[Any] = []
    original = ConvertToH5py._remove_bad_modalities_from_sample

    def counting(self: ConvertToH5py, sample: Any) -> Any:
        processed.append(sample)
        return original(self, sample)

    monkeypatch.setattr(ConvertToH5py, "_remove_bad_modalities_from_sample", counting)
    previous = UPath(tmp_path / "first")
    process("same", reuse_processed_dir=previous)
    assert processed == []

    # The tile now lists one image fewer, as if its S1 tile had been regenerated.
    changed = prepare_samples(tmp_path)
    tile = changed[0].modalities[Modality.SENTINEL1]
    changed[0].modalities[Modality.SENTINEL1] = dataclasses.replace(
        tile, images=tile.images[:-1]
    )
    current["samples"] = changed
    process("changed", reuse_processed_dir=previous)
    assert len(processed) == 1
