"""Unit tests for convert_to_h5py module."""

import dataclasses
import pickle
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from upath import UPath

import olmoearth_pretrain.dataset.convert_to_h5py as convert_to_h5py_module
from olmoearth_pretrain.data.constants import (
    SENTINEL1_NODATA,
    Modality,
    ModalitySpec,
    TimeSpan,
)
from olmoearth_pretrain.dataset.convert_to_h5py import (
    PROCESSING_VERSION,
    S1_TIMESTEP_EDGE_NOISE,
    S1_TIMESTEP_NODATA,
    ConvertToH5py,
)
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


def _converter(tmp_path: Path, modalities: list[ModalitySpec]) -> ConvertToH5py:
    """A converter that splits each 256x256 tile into 4 subtiles, as the real builds do."""
    return ConvertToH5py(
        tile_path=UPath(tmp_path),
        output_root=UPath(tmp_path / "out"),
        supported_modalities=modalities,
        multiprocessed_sample_processing=False,
        multiprocessed_h5_creation=False,
        tile_size=128,
    )


def _write_sentinel1_tile(path: Path, data: np.ndarray) -> None:
    """Write a [2 * T, 256, 256] float32 Sentinel-1 tile (VV, VH per month)."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=256,
        width=256,
        count=data.shape[0],
        dtype=np.float32,
        crs="EPSG:32610",
        transform=from_origin(0, 0, 10, 10),
    ) as dst:
        dst.write(data)


def test_sentinel1_timestep_flags(tmp_path: Path) -> None:
    """Nodata and edge noise are flagged per subtile and timestep; nodata wins."""
    converter = _converter(tmp_path, [Modality.SENTINEL1])
    image = np.full((256, 256, 3, 2), 0.05, dtype=np.float32)
    image[5, 130, 0, 1] = SENTINEL1_NODATA  # subtile 1 (top right), t0
    image[200, 10, 2, 0] = 1e-5  # subtile 2 (bottom left), t2: edge noise
    image[250, 250, 1, 1] = 0.0  # subtile 3, t1: values <= 0 are edge noise too
    image[5, 5, 1, 0] = SENTINEL1_NODATA  # subtile 0, t1: nodata ...
    image[6, 6, 1, 1] = 1e-6  # ... and edge noise; nodata is reported
    expected = np.zeros((4, 3), dtype=np.uint8)
    expected[1, 0] = S1_TIMESTEP_NODATA
    expected[2, 2] = S1_TIMESTEP_EDGE_NOISE
    expected[3, 1] = S1_TIMESTEP_EDGE_NOISE
    expected[0, 1] = S1_TIMESTEP_NODATA
    np.testing.assert_array_equal(converter._sentinel1_timestep_flags(image), expected)


def test_drop_timesteps_updates_mask() -> None:
    """Timestep k is the k-th True entry of the mask; dropped ones become False."""
    image = np.broadcast_to(np.arange(4.0)[None, None, :, None], (2, 2, 4, 1))
    mask = np.array([True, True, False, True, True])
    keep = np.array([True, False, True, True])
    new_image, new_mask = ConvertToH5py._drop_timesteps(image, mask, keep)
    np.testing.assert_array_equal(new_image[0, 0, :, 0], [0.0, 2.0, 3.0])
    assert new_mask is not None
    np.testing.assert_array_equal(new_mask, [True, False, False, True, True])
    assert new_mask.sum() == new_image.shape[2]
    np.testing.assert_array_equal(mask, [True, True, False, True, True])


def test_h5_leaves_out_bad_sentinel1_timesteps(
    tmp_path: Path,
    prepare_samples_and_supported_modalities: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bad S1 months are left out of the affected subtile only (#725)."""
    prepare_samples, supported_modalities = prepare_samples_and_supported_modalities
    samples = prepare_samples(tmp_path)
    # 12 months x (VV, VH) of plausible backscatter, then the problems:
    data = np.full((24, 256, 256), 0.05, dtype=np.float32)
    data[3 * 2 + 0, 10, 10] = SENTINEL1_NODATA  # subtile 0, month 3: one nodata pixel
    data[5 * 2 + 1, 200:, 250:] = 1e-5  # subtile 3, month 5: an edge-noise strip
    for month in range(12):  # subtile 2: nodata in every month
        data[month * 2, 130, 5] = SENTINEL1_NODATA
    _write_sentinel1_tile(tmp_path / "s1_10m.tif", data)
    monkeypatch.setattr(convert_to_h5py_module, "parse_dataset", lambda *a, **k: None)
    monkeypatch.setattr(
        convert_to_h5py_module, "image_tiles_to_samples", lambda *a, **k: samples
    )
    converter = _converter(
        tmp_path, [m for m in supported_modalities if m != Modality.LATLON]
    )
    converter.run()
    h5py_dir = converter.h5py_dir
    assert h5py_dir is not None

    metadata = (h5py_dir / converter.sample_metadata_fname).read_text().splitlines()
    column = metadata[0].split(",").index(Modality.SENTINEL1.name)
    assert [int(line.split(",")[column]) for line in metadata[1:]] == [1, 1, 0, 1]

    dropped_month: dict[int, int | None] = {0: 3, 1: None, 3: 5}
    for index in range(4):
        with h5py.File(h5py_dir / f"sample_{index}.h5", "r") as h5file:
            masks = h5file[converter.missing_timesteps_mask_group_name]
            assert h5file["timestamps"].shape[0] == 12
            if index == 2:
                assert Modality.SENTINEL1.name not in h5file
                assert Modality.SENTINEL1.name not in masks
                continue
            s1 = h5file[Modality.SENTINEL1.name][()]
            mask = masks[Modality.SENTINEL1.name][()]
            assert s1.shape[2] == mask.sum()
            assert s1.min() > -37.0
            dropped = dropped_month[index]
            if dropped is None:
                assert mask.all()
            else:
                assert mask.sum() == 11 and not mask[dropped]


def test_old_process_pickles_are_not_reused(
    tmp_path: Path, prepare_samples_and_supported_modalities: tuple
) -> None:
    """Pickles from older processing code are skipped when reusing."""
    prepare_samples, supported_modalities = prepare_samples_and_supported_modalities
    samples = prepare_samples(tmp_path)
    reuse_dir = UPath(tmp_path / "previous")
    reuse_dir.mkdir()
    converter = ConvertToH5py(
        tile_path=UPath(tmp_path),
        supported_modalities=[m for m in supported_modalities if m != Modality.LATLON],
        reuse_processed_dir=reuse_dir,
    )

    def reusable(signature: dict[str, Any] | None) -> int:
        shard: dict[str, Any] = {
            "num_samples": 1,
            "fingerprint": "",
            "samples": samples,
        }
        if signature is not None:
            shard["signature"] = signature
        with (reuse_dir / "processed_0_of_1.pkl").open("wb") as f:
            pickle.dump(shard, f)
        return len(converter._load_reusable_processed_samples())

    signature = converter._build_signature()
    assert reusable(None) == 0
    assert reusable({**signature, "processing_version": PROCESSING_VERSION - 1}) == 0
    assert reusable(signature) == len(samples)


def test_required_sentinel1_drops_samples_with_an_emptied_subtile(
    tmp_path: Path, prepare_samples_and_supported_modalities: tuple
) -> None:
    """With S1 required, a subtile left without S1 removes the sample, as before #725."""
    prepare_samples, supported_modalities = prepare_samples_and_supported_modalities
    modalities = [m for m in supported_modalities if m != Modality.LATLON]
    data = np.full((24, 256, 256), 0.05, dtype=np.float32)
    data[0, 10, 10] = SENTINEL1_NODATA  # subtile 0 drops month 0 only
    for month in range(12):  # subtile 2 keeps no month
        data[month * 2, 130, 5] = SENTINEL1_NODATA

    def kept(**kwargs: Any) -> int:
        samples = prepare_samples(tmp_path)
        _write_sentinel1_tile(tmp_path / "s1_10m.tif", data)
        converter = ConvertToH5py(
            tile_path=UPath(tmp_path),
            supported_modalities=modalities,
            multiprocessed_sample_processing=False,
            multiprocessed_h5_creation=False,
            tile_size=128,
            **kwargs,
        )
        return len(converter._filter_samples(samples))

    assert kept() == 1
    assert kept(required_modalities=[Modality.SENTINEL1]) == 0
    data[1 * 2, 130, 5] = 0.05  # subtile 2 now keeps month 1
    assert kept(required_modalities=[Modality.SENTINEL1]) == 1


def test_timestep_flags_must_match_subtile_count() -> None:
    """Flags computed for another tile_size are refused instead of misapplied."""
    converter = ConvertToH5py(
        tile_path=UPath("unused"),
        supported_modalities=[Modality.SENTINEL1],
        tile_size=128,
    )
    sample = SimpleNamespace(
        dropped_timesteps={Modality.SENTINEL1.name: np.zeros((1, 12), dtype=np.uint8)}
    )
    with pytest.raises(ValueError, match="subtiles"):
        converter._kept_timesteps(sample, Modality.SENTINEL1, 0)  # type: ignore[arg-type]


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


def test_signature_includes_required_modalities() -> None:
    """Processed samples depend on required_modalities, so the signature does too."""

    def signature(required: list[ModalitySpec]) -> dict[str, Any]:
        return ConvertToH5py(
            tile_path=UPath("unused"),
            supported_modalities=[Modality.SENTINEL1, Modality.SENTINEL2_L2A],
            required_modalities=required,
        )._build_signature()

    assert signature([]) != signature([Modality.SENTINEL1])


def test_time_only_modalities_refused_with_sentinel1() -> None:
    """Dropped S1 months could crop timestamps that ERA5 does not follow."""
    with pytest.raises(ValueError, match="time-only"):
        ConvertToH5py(
            tile_path=UPath("unused"),
            supported_modalities=[Modality.SENTINEL1, Modality.ERA5_10],
        )
    ConvertToH5py(
        tile_path=UPath("unused"),
        supported_modalities=[Modality.SENTINEL2_L2A, Modality.ERA5_10],
    )


def test_spatial_chunks(
    tmp_path: Path, prepare_samples_and_supported_modalities: tuple
) -> None:
    """Spatial modalities get 16x16 chunks holding every timestep and channel.

    The rest keep one chunk, the masks stay contiguous, and the data equals an
    unchunked build.
    """
    prepare_samples, supported_modalities = prepare_samples_and_supported_modalities
    samples = prepare_samples(tmp_path)
    modalities = [m for m in supported_modalities if m != Modality.LATLON]

    def build(root: str, **kwargs: Any) -> UPath:
        converter = ConvertToH5py(
            tile_path=UPath(tmp_path),
            output_root=UPath(tmp_path / root),
            supported_modalities=modalities,
            multiprocessed_h5_creation=False,
            compression="zstd",
            compression_opts=3,
            tile_size=128,
            **kwargs,
        )
        converter.prepare_h5_dataset(samples)
        assert converter.h5py_dir is not None
        return converter.h5py_dir

    chunked = build("chunked", spatial_chunk_px=16)
    plain = build("plain")
    settings = (chunked / ConvertToH5py.compression_settings_fname).read_text()
    assert '"spatial_chunk_px": 16' in settings
    with h5py.File(chunked / "sample_0.h5", "r") as h5file:
        for modality in modalities:
            data = h5file[modality.name]
            assert data.chunks == (16, 16, *data.shape[2:]), modality.name
        assert h5file["latlon"].chunks == h5file["latlon"].shape
        assert h5file["timestamps"].chunks == h5file["timestamps"].shape
        masks = h5file[ConvertToH5py.missing_timesteps_mask_group_name]
        assert all(masks[name].chunks is None for name in masks)
    assert _h5_contents(chunked).keys() == _h5_contents(plain).keys()
    for name, items in _h5_contents(chunked).items():
        for key, value in items.items():
            np.testing.assert_array_equal(value, _h5_contents(plain)[name][key])


def test_spatial_chunks_scale_and_cap() -> None:
    """Chunks scale with image_tile_size_factor and never exceed the array."""
    converter = ConvertToH5py(
        tile_path=UPath("unused"),
        supported_modalities=[Modality.SENTINEL2_L2A, Modality.NAIP_10],
        spatial_chunk_px=16,
    )
    s2 = np.zeros((128, 128, 12, 12))
    naip = np.zeros((512, 512, 1, 4))
    small = np.zeros((8, 8, 12, 12))
    factor = Modality.NAIP_10.image_tile_size_factor
    assert converter._spatial_chunks("sentinel2_l2a", s2) == (16, 16, 12, 12)
    assert converter._spatial_chunks("naip_10", naip) == (
        16 * factor,
        16 * factor,
        1,
        4,
    )
    assert converter._spatial_chunks("sentinel2_l2a", small) == (8, 8, 12, 12)
    assert converter._spatial_chunks("latlon", np.zeros(2)) is None
    assert converter._spatial_chunks("timestamps", np.zeros((12, 3))) is None
    with pytest.raises(ValueError):
        ConvertToH5py(
            tile_path=UPath("unused"),
            supported_modalities=[Modality.SENTINEL2_L2A],
            spatial_chunk_px=16,
            chunk_options=(16, 16),
        )


def test_write_stage_requires_prepared_chunk_settings(
    tmp_path: Path,
    prepare_samples_and_supported_modalities: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write job whose compression or chunk settings differ from prepare's fails."""
    prepare_samples, supported_modalities = prepare_samples_and_supported_modalities
    samples = prepare_samples(tmp_path)
    monkeypatch.setattr(convert_to_h5py_module, "parse_dataset", lambda *a, **k: None)
    monkeypatch.setattr(
        convert_to_h5py_module, "image_tiles_to_samples", lambda *a, **k: samples
    )

    def stage(name: str, **kwargs: Any) -> None:
        ConvertToH5py(
            tile_path=UPath(tmp_path),
            output_root=UPath(tmp_path / "out"),
            supported_modalities=[
                m for m in supported_modalities if m != Modality.LATLON
            ],
            multiprocessed_sample_processing=False,
            multiprocessed_h5_creation=False,
            compression="zstd",
            compression_opts=3,
            tile_size=128,
            stage=name,
            work_dir=UPath(tmp_path / "work"),
            **kwargs,
        ).run()

    stage("process")
    stage("prepare", spatial_chunk_px=16)
    with pytest.raises(ValueError, match="compression and chunk settings"):
        stage("write")
    with pytest.raises(ValueError, match="compression and chunk settings"):
        stage("write", spatial_chunk_px=32)
    stage("write", spatial_chunk_px=16)


def test_write_stage_requires_prepared_chunk_options(
    tmp_path: Path,
    prepare_samples_and_supported_modalities: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write shards whose chunk_options differ from prepare's fail too (PR #731 review)."""
    prepare_samples, supported_modalities = prepare_samples_and_supported_modalities
    samples = prepare_samples(tmp_path)
    monkeypatch.setattr(convert_to_h5py_module, "parse_dataset", lambda *a, **k: None)
    monkeypatch.setattr(
        convert_to_h5py_module, "image_tiles_to_samples", lambda *a, **k: samples
    )

    def stage(name: str, **kwargs: Any) -> None:
        ConvertToH5py(
            tile_path=UPath(tmp_path),
            output_root=UPath(tmp_path / "out"),
            supported_modalities=[
                m for m in supported_modalities if m != Modality.LATLON
            ],
            multiprocessed_sample_processing=False,
            multiprocessed_h5_creation=False,
            compression="gzip",
            tile_size=128,
            stage=name,
            work_dir=UPath(tmp_path / "work"),
            **kwargs,
        ).run()

    stage("process")
    stage("prepare")
    with pytest.raises(ValueError, match="compression and chunk settings"):
        stage("write", chunk_options=(1,))
    stage("write")
