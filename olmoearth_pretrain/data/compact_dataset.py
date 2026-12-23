"""A compact pretraining set of fixed small crops, stored as flat arrays.

The H5 pretraining set stores one zstd-compressed 128x128 tile per sample. Decompressing
it is the data-loading bottleneck once models get small, even when only the sampled crop
is read (``OlmoEarthDataset(read_crop_only=True)``). A compact crop set keeps ONE fixed
``crop_px`` x ``crop_px`` window per sample (chosen at random when the set is built, see
:mod:`olmoearth_pretrain.dataset.build_compact_crops`) and stores it uncompressed:

``<dir>/meta.json``
    Format version, crop size, row count, the stored modalities with their stored and
    source dtypes, and how the set was built.
``<dir>/<modality>.npy``
    One C-order array per modality, shape ``(rows, crop_px, crop_px, T, C)``: ``T`` is
    12 for the multitemporal modalities (the timesteps a sample stores are scattered to
    their slots of the 12-slot timeline, see ``filled``) and 1 for the static maps. Raw
    values in their source dtype, except where ``meta.json`` lists a narrower stored
    dtype that the build checked is exact (or, for sentinel1, float16).
``<dir>/index/*.npy``
    Small per-row arrays: ``present`` (rows, modalities) which modalities the sample
    has; ``timestamps`` (rows, 12, 3) and ``num_timestamps``; for the multitemporal
    modalities ``has_mask``, ``masks`` (the H5 file's missing-timestep masks) and
    ``filled`` (which slots hold data); ``latlon``; ``source_index`` and ``crop_hw``
    (the H5 sample and the crop's top-left pixel); ``valid``.

Rows are stored in a seeded random order of the source samples, so the first ``k`` rows
are a uniform random subset: ``num_samples=k`` reads a smaller set from the front of each
file.

:class:`CompactCropDataset` returns the same ``(patch_size, OlmoEarthSample)`` items as
:class:`~olmoearth_pretrain.data.dataset.OlmoEarthDataset` with the default (non-CutMix)
crop: for the same 32x32 window, crop draw and normalization, the two give the same
arrays (sentinel1 to float16 precision when stored as float16). The loader must only ask
for crops that fit: set ``OlmoEarthDataLoaderConfig.tile_size`` to ``crop_px``, which
bounds ``sampled_hw_p * patch_size``.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from olmo_core.data.utils import get_rng
from upath import UPath

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import (
    MAX_SEQUENCE_LENGTH,
    MISSING_VALUE,
    Modality,
    ModalitySpec,
)
from olmoearth_pretrain.data.dataset import (
    GetItemArgs,
    _choose_default_crop,
    one_hot_worldcover,
)
from olmoearth_pretrain.data.normalize import Normalizer, Strategy
from olmoearth_pretrain.datatypes import OlmoEarthSample

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
META_FNAME = "meta.json"
INDEX_DIRNAME = "index"
# Per-row index arrays, all of length ``rows`` along axis 0.
INDEX_ARRAYS = (
    "present",
    "timestamps",
    "num_timestamps",
    "has_mask",
    "masks",
    "filled",
    "latlon",
    "source_index",
    "crop_hw",
    "valid",
)


def modality_fname(modality: str) -> str:
    """File name of a modality's array."""
    return f"{modality}.npy"


def read_meta(directory: str | os.PathLike) -> dict[str, Any]:
    """Read a compact crop set's meta.json."""
    with open(os.path.join(str(directory), META_FNAME)) as f:
        meta = json.load(f)
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{directory}: compact crop format {meta.get('format_version')}, "
            f"expected {FORMAT_VERSION}"
        )
    return meta


def _npy_data_offset(path: str) -> tuple[int, tuple[int, ...], np.dtype]:
    """Byte offset of the data in a .npy file, plus its shape and dtype."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError(f"{path}: unsupported .npy version {version}")
        if fortran_order:
            raise ValueError(f"{path}: expected a C-order array")
        return f.tell(), tuple(shape), np.dtype(dtype)


def _can_hold_missing(dtype: np.dtype) -> bool:
    """Whether values of this dtype can equal MISSING_VALUE."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return info.min <= MISSING_VALUE <= info.max
    return float(np.finfo(dtype).max) >= abs(MISSING_VALUE)


class _RowReader:
    """Reads rows of one modality's (rows, S, S, T, C) array with pread.

    Only the rows of the crop window that a sample needs are read (one contiguous
    range per sample). The file is opened lazily so the reader can be pickled into
    dataloader workers.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self.offset, self.shape, self.dtype = _npy_data_offset(path)
        _, self.crop_px, crop_w, self.t, self.c = self.shape
        if crop_w != self.crop_px:
            raise ValueError(f"{path}: expected square crops, got {self.shape}")
        self.line_bytes = self.crop_px * self.t * self.c * self.dtype.itemsize
        self.row_bytes = self.crop_px * self.line_bytes
        self._fd: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Pickle without the open file descriptor."""
        state = self.__dict__.copy()
        state["_fd"] = None
        return state

    def read(self, row: int, start_h: int, num_lines: int) -> np.ndarray:
        """Lines ``start_h : start_h + num_lines`` of a row, shape (n, S, T, C)."""
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)
        length = num_lines * self.line_bytes
        offset = self.offset + row * self.row_bytes + start_h * self.line_bytes
        buf = os.pread(self._fd, length, offset)
        if len(buf) != length:
            raise OSError(f"short read from {self.path} at row {row}")
        return np.frombuffer(buf, dtype=self.dtype).reshape(
            num_lines, self.crop_px, self.t, self.c
        )


class CompactCropDataset:
    """Pretraining dataset over a compact crop set (see the module docstring).

    Drop-in for :class:`~olmoearth_pretrain.data.dataset.OlmoEarthDataset` in the
    pretraining stack: same ``prepare``/``__len__``/``__getitem__(GetItemArgs)``
    interface, same samples for the same window. Every sample is the ``crop_px``
    crop, so the data loader's ``tile_size`` must be at most ``crop_px``.
    """

    def __init__(
        self,
        compact_dir: UPath | str,
        training_modalities: list[str],
        dtype: np.dtype | type = np.float32,
        normalize: bool = True,
        num_samples: int | None = None,
        dataset_percentage: float = 1.0,
        seed: int = 0,
        max_sequence_length: int = MAX_SEQUENCE_LENGTH,
        read_threads: int = 0,
        prewarm: bool = False,
    ) -> None:
        """Open a compact crop set.

        Args:
            compact_dir: Directory written by build_compact_crops.
            training_modalities: Modalities to return, as for OlmoEarthDataset. Each
                must be stored in the set, or be worldcover_onehot (derived from
                worldcover) or latlon.
            dtype: dtype of the returned arrays.
            normalize: Normalize as OlmoEarthDataset does.
            num_samples: Use only the first num_samples rows (a uniform random subset,
                since rows are stored in random order). None uses every row.
            dataset_percentage: Then keep this random fraction, as OlmoEarthDataset.
            seed: Seed for dataset_percentage.
            max_sequence_length: Must be 12, the length of the stored timeline.
            read_threads: If > 0, read a sample's modalities concurrently with this
                many threads per process. Reading from Weka is latency-bound (one
                read per modality), so this raises the throughput of a process when
                the set is not in the page cache; it costs a little CPU otherwise.
            prewarm: In prepare(), read the rows in use (the first num_samples, or
                all) sequentially into the page cache, so random reads come from RAM
                from the first epoch. Only useful when they fit in RAM.
        """
        self.compact_dir = str(compact_dir)
        self.meta = read_meta(self.compact_dir)
        self.crop_px: int = int(self.meta["crop_px"])
        self.num_rows: int = int(self.meta["num_rows"])
        self.training_modalities = list(training_modalities)
        self.dtype = np.dtype(dtype)
        self.normalize = normalize
        self.num_samples = num_samples
        self.dataset_percentage = dataset_percentage
        self.seed = seed
        if max_sequence_length != MAX_SEQUENCE_LENGTH:
            raise ValueError("compact crop sets store a 12-step timeline")
        self.max_sequence_length = max_sequence_length
        self.read_threads = read_threads
        self.prewarm = prewarm
        self._read_pool: concurrent.futures.ThreadPoolExecutor | None = None

        stored = self.meta["modalities"]
        self.stored_modalities: list[str] = [m["name"] for m in stored]
        self.source_dtypes = {m["name"]: np.dtype(m["source_dtype"]) for m in stored}
        self.multitemporal: list[str] = list(self.meta["multitemporal_modalities"])
        for name in self.training_modalities:
            if name in ("ndvi",) or (
                name not in self.stored_modalities
                and name not in (Modality.WORLDCOVER_ONEHOT.name, Modality.LATLON.name)
            ):
                raise ValueError(
                    f"{name} is not stored in the compact crop set {self.compact_dir} "
                    f"(stored: {self.stored_modalities})"
                )
        # Modalities to read from the stored arrays.
        self._read_modalities = [
            m
            for m in self.stored_modalities
            if m in self.training_modalities
            or (
                m == Modality.WORLDCOVER.name
                and Modality.WORLDCOVER_ONEHOT.name in self.training_modalities
            )
        ]
        self._readers = {
            m: _RowReader(os.path.join(self.compact_dir, modality_fname(m)))
            for m in self._read_modalities
        }
        for name, reader in self._readers.items():
            if reader.shape[0] != self.num_rows or reader.crop_px != self.crop_px:
                raise ValueError(f"{name}: shape {reader.shape} does not match meta")
        self._modality_col = {m: i for i, m in enumerate(self.stored_modalities)}
        self._mt_col = {m: i for i, m in enumerate(self.multitemporal)}
        self._crop_modalities = frozenset({*self.training_modalities, "timestamps"})
        self._index: dict[str, np.ndarray] | None = None

        if self.normalize:
            self.normalizer_predefined = Normalizer(Strategy.PREDEFINED)
            self.normalizer_computed = Normalizer(Strategy.COMPUTED)
        # Read modalities whose stored dtype cannot hold MISSING_VALUE: the only
        # missing values are the timesteps without data, which are known, so they
        # are normalized without scanning for MISSING_VALUE (same result).
        self._normalize_fast = {
            name: self._normalization_constants(Modality.get(name))
            for name in self.training_modalities
            if self.normalize
            and name in self._readers
            and not _can_hold_missing(self._readers[name].dtype)
        }
        self.sample_indices: np.ndarray | None = None
        self.latlon_distribution: np.ndarray | None = None

    # ------------------------------------------------------------------ index

    def __getstate__(self) -> dict[str, Any]:
        """Pickle without the memory-mapped index."""
        state = self.__dict__.copy()
        # Memory-mapped index arrays are reopened in each worker rather than pickled.
        state["_index"] = None
        state["_read_pool"] = None
        return state

    @property
    def index(self) -> dict[str, np.ndarray]:
        """The per-row index arrays, memory-mapped (shared page cache across workers)."""
        if self._index is None:
            # Plain ndarray views of the memory maps: indexing a np.memmap is slow.
            self._index = {
                name: np.load(
                    os.path.join(self.compact_dir, INDEX_DIRNAME, f"{name}.npy"),
                    mmap_mode="r",
                ).view(np.ndarray)
                for name in INDEX_ARRAYS
            }
        return self._index

    # ------------------------------------------------------ dataset interface

    @property
    def fingerprint_version(self) -> str:
        """The version of the fingerprint."""
        return "compact-v1"

    @property
    def fingerprint(self) -> str:
        """Identifies the set and the subset of it in use."""
        if not self.is_dataset_prepared:
            raise RuntimeError("Dataset must be prepared before creating a fingerprint")
        sha256_hash = hashlib.sha256()
        sha256_hash.update(
            f"compact_dir={os.path.normpath(self.compact_dir)},"
            f"build_id={self.meta.get('build_id')},"
            f"training_modalities={sorted(self.training_modalities)},"
            f"num_samples={self.num_samples},"
            f"dataset_percentage={self.dataset_percentage},seed={self.seed},"
            f"dtype={self.dtype}".encode()
        )
        return sha256_hash.hexdigest()

    @property
    def is_dataset_prepared(self) -> bool:
        """Check if the dataset is prepared."""
        return self.sample_indices is not None

    def prepare(self) -> None:
        """Choose the rows to use: valid, with a multitemporal training modality."""
        if self.is_dataset_prepared:
            return
        num_rows = self.num_rows
        if self.num_samples is not None:
            if self.num_samples > num_rows:
                raise ValueError(
                    f"num_samples={self.num_samples} > {num_rows} rows in "
                    f"{self.compact_dir}"
                )
            num_rows = self.num_samples
        keep = np.asarray(self.index["valid"][:num_rows]).copy()
        # As OlmoEarthDataset: drop samples without any spacetime-varying training
        # modality.
        spacetime = [
            self._modality_col[m]
            for m in self.training_modalities
            if m in self._modality_col and Modality.get(m).is_spacetime_varying
        ]
        if spacetime:
            keep &= np.asarray(self.index["present"][:num_rows, spacetime]).any(axis=1)
        self.sample_indices = np.flatnonzero(keep)
        logger.info(
            f"CompactCropDataset: {len(self.sample_indices)} of {num_rows} rows "
            f"({self.num_rows} in the set)"
        )
        if self.dataset_percentage < 1.0:
            rng = get_rng(self.seed)
            self.sample_indices = rng.choice(
                self.sample_indices,
                size=int(len(self.sample_indices) * self.dataset_percentage),
                replace=False,
            )
        self.latlon_distribution = np.asarray(self.index["latlon"])[self.sample_indices]
        if self.prewarm:
            self._prewarm(num_rows)

    def _prewarm(self, num_rows: int) -> None:
        """Read rows [0, num_rows) of every array in use into the page cache."""
        block = 64 << 20
        jobs = []
        for reader in self._readers.values():
            end = reader.offset + num_rows * reader.row_bytes
            jobs += [
                (reader.path, start, min(block, end - start))
                for start in range(0, end, block)
            ]

        def read(job: tuple[str, int, int]) -> int:
            path, start, length = job
            fd = os.open(path, os.O_RDONLY)
            try:
                return len(os.pread(fd, length, start))
            finally:
                os.close(fd)

        started = time.time()
        with concurrent.futures.ThreadPoolExecutor(32) as pool:
            total = sum(pool.map(read, jobs))
        elapsed = time.time() - started
        logger.info(
            f"CompactCropDataset: prewarmed {total / 1e9:.1f} GB in {elapsed:.0f} s "
            f"({total / 1e9 / max(elapsed, 1e-9):.1f} GB/s)"
        )

    def __len__(self) -> int:
        """Get the length of the dataset."""
        if self.sample_indices is None:
            raise ValueError("Dataset is not prepared")
        return self.sample_indices.shape[0]

    def _normalization_constants(
        self, modality: ModalitySpec
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """``(min, max - min)`` per band, as normalize_image computes them.

        ``(data - min) / (max - min)`` with these float64 constants is the arithmetic
        of :class:`~olmoearth_pretrain.data.normalize.Normalizer`, so it gives the same
        values. None for modalities that skip normalization.
        """
        if modality.skip_normalization:
            return None
        try:
            stats = self.normalizer_computed.norm_config[modality.name]
            mean_vals = [stats[band]["mean"] for band in modality.band_order]
            std_vals = [stats[band]["std"] for band in modality.band_order]
            multiplier = self.normalizer_computed.std_multiplier
            min_vals = np.array(mean_vals) - multiplier * np.array(std_vals)
            max_vals = np.array(mean_vals) + multiplier * np.array(std_vals)
        except Exception:
            stats = self.normalizer_predefined.norm_config[modality.name]
            min_vals = np.array([stats[band]["min"] for band in modality.band_order])
            max_vals = np.array([stats[band]["max"] for band in modality.band_order])
        return min_vals, max_vals - min_vals

    def normalize_image(self, modality: ModalitySpec, image: np.ndarray) -> np.ndarray:
        """Normalize as OlmoEarthDataset.normalize_image (computed, else predefined)."""
        try:
            return self.normalizer_computed.normalize(modality, image)
        except Exception:
            return self.normalizer_predefined.normalize(modality, image)

    # ----------------------------------------------------------------- items

    def _timeline(
        self, row: int
    ) -> tuple[np.ndarray, dict[str, np.ndarray], int, dict[str, int]]:
        """Timestamps and masks as OlmoEarthDataset has them before the crop draw.

        Returns the padded timestamps, the cropped missing-timestep masks of the
        training modalities, the number of timesteps before padding, and per
        multitemporal modality the stored slot of the sample's first timestep (the
        H5 reader drops the leading slots that no mask uses; modalities without a
        mask are not shifted).
        """
        index = self.index
        num_timestamps = int(index["num_timestamps"][row])
        # A copy: the memory map is read-only, and torch warns on read-only arrays.
        timestamps = np.array(index["timestamps"][row, :num_timestamps])
        masks: dict[str, np.ndarray] = {}
        for name in self.training_modalities:
            col = self._mt_col.get(name)
            if col is not None and index["has_mask"][row, col]:
                masks[name] = np.asarray(index["masks"][row, col, :num_timestamps])
        # OlmoEarthDataset._crop_timestamps_and_masks
        if not masks:
            first, last = 0, MAX_SEQUENCE_LENGTH
        else:
            first, last = MAX_SEQUENCE_LENGTH, 0
            for mask in masks.values():
                valid_timesteps = np.flatnonzero(mask)
                if len(valid_timesteps) > 0:
                    first = min(first, int(valid_timesteps[0]))
                    last = max(last, int(valid_timesteps[-1]))
        timestamps = timestamps[first : last + 1]
        masks = {name: mask[first : last + 1] for name, mask in masks.items()}
        current_length = timestamps.shape[0]
        if current_length < self.max_sequence_length:
            timestamps = np.pad(
                timestamps,
                ((0, self.max_sequence_length - current_length), (0, 0)),
                mode="edge",
            )
        shifts = {
            name: (first if index["has_mask"][row, col] else 0)
            for name, col in self._mt_col.items()
        }
        return timestamps, masks, current_length, shifts

    def __getitem__(self, args: GetItemArgs) -> tuple[int, OlmoEarthSample]:
        """Get the sample at the given index (a crop of the stored crop)."""
        if args.token_budget is None:
            raise ValueError("CompactCropDataset needs a token budget")
        if self.sample_indices is not None:
            row = int(self.sample_indices[args.idx])
        else:
            row = int(args.idx)
        index = self.index
        present = index["present"][row]

        timestamps, masks, current_length, shifts = self._timeline(row)
        sampled_hw = args.sampled_hw_p * args.patch_size
        if sampled_hw > self.crop_px:
            raise ValueError(
                f"sampled crop {sampled_hw} px > the {self.crop_px} px stored crop; "
                f"set data_loader.tile_size={self.crop_px}"
            )
        if not any(
            Modality.get(m).is_spatial and present[self._modality_col[m]]
            for m in self._read_modalities
        ):
            raise ValueError(
                "Expected sample dict to have at least one spatial modality"
            )
        start_t, max_t, start_h, start_w = _choose_default_crop(
            self._crop_modalities,
            self.crop_px,
            self.crop_px,
            self.max_sequence_length,
            patch_size=args.patch_size,
            max_tokens_per_instance=args.token_budget,
            sampled_hw_p=args.sampled_hw_p,
            current_length=current_length,
            missing_timesteps_masks=masks,
            tokenization_config=args.tokenization_config,
            target_t=args.target_t,
            budget_exclude_modalities=args.budget_exclude_modalities,
        )

        sample_dict: dict[str, Any] = {
            "timestamps": timestamps[start_t : start_t + max_t]
        }
        missing_modalities: list[str] = []
        to_read = [
            name for name in self._read_modalities if present[self._modality_col[name]]
        ]
        if self.read_threads > 0 and len(to_read) > 1:
            if self._read_pool is None:
                self._read_pool = concurrent.futures.ThreadPoolExecutor(
                    self.read_threads
                )
            all_lines = list(
                self._read_pool.map(
                    lambda name: self._readers[name].read(row, start_h, sampled_hw),
                    to_read,
                )
            )
        else:
            all_lines = [
                self._readers[name].read(row, start_h, sampled_hw) for name in to_read
            ]
        read = {
            name: lines[:, start_w : start_w + sampled_hw]
            for name, lines in zip(to_read, all_lines)
        }
        # name -> (stored values, the timesteps without data or None, output dtype
        # when not normalized: what the H5 reader would hold before normalizing)
        crops: dict[str, tuple[np.ndarray, np.ndarray | None, np.dtype]] = {}
        for name in self.training_modalities:
            if name == Modality.LATLON.name:
                sample_dict[name] = np.array(index["latlon"][row])
                continue
            source = (
                Modality.WORLDCOVER.name
                if name == Modality.WORLDCOVER_ONEHOT.name
                else name
            )
            if source not in read:
                sample_dict[name] = np.full(
                    OlmoEarthSample.compute_expected_shape(
                        name, sampled_hw, sampled_hw, max_t
                    ),
                    fill_value=MISSING_VALUE,
                    dtype=self.dtype,
                )
                missing_modalities.append(name)
                continue
            array = read[source]
            if name == Modality.WORLDCOVER_ONEHOT.name:
                sample_dict[name] = one_hot_worldcover(
                    array.astype(self.source_dtypes[source]), self.dtype
                )
            elif Modality.get(name).is_spacetime_varying:
                col = self._mt_col[name]
                slots = shifts[name] + start_t + np.arange(max_t)
                in_range = slots < array.shape[2]
                slots = np.minimum(slots, array.shape[2] - 1)
                if index["has_mask"][row, col]:
                    # The H5 reader casts masked modalities to the output dtype and
                    # fills the slots without data with MISSING_VALUE.
                    unfilled = ~(in_range & index["filled"][row, col][slots])
                    crops[name] = (array[:, :, slots], unfilled, self.dtype)
                else:
                    crops[name] = (array[:, :, slots], None, self.source_dtypes[name])
            else:
                crops[name] = (array, None, self.source_dtypes[name])

        normalized: set[str] = set()
        for name, (values, unfilled, dtype) in crops.items():
            if name in self._normalize_fast:
                constants = self._normalize_fast[name]
                if constants is None:
                    out = values.astype(self.dtype)
                else:
                    # In place, but the same float64 arithmetic as the Normalizer.
                    scratch = values.astype(np.float64)
                    scratch -= constants[0]
                    scratch /= constants[1]
                    out = scratch.astype(self.dtype)
                normalized.add(name)
            else:
                out = values.astype(dtype)
            if unfilled is not None and unfilled.any():
                out[:, :, unfilled] = MISSING_VALUE
            sample_dict[name] = out

        if self.normalize:
            for name, data in sample_dict.items():
                if (
                    name == "timestamps"
                    or name in missing_modalities
                    or name in normalized
                ):
                    continue
                missing_mask = data == MISSING_VALUE
                normalized_data = self.normalize_image(Modality.get(name), data)
                sample_dict[name] = np.where(
                    missing_mask, data, normalized_data
                ).astype(self.dtype)
        return args.patch_size, OlmoEarthSample(**sample_dict)


@dataclass
class CompactCropDatasetConfig(Config):
    """Configuration for the CompactCropDataset."""

    compact_dir: str
    training_modalities: list[str]
    dtype: str = "float32"
    normalize: bool = True
    num_samples: int | None = None
    dataset_percentage: float = 1.0
    seed: int = 0
    read_threads: int = 0
    prewarm: bool = False

    def validate(self) -> None:
        """Validate the configuration."""
        if not isinstance(self.training_modalities, list):
            raise ValueError("training_modalities must be a list")
        if self.dtype not in ("float16", "float32"):
            raise ValueError(f"Unsupported dtype: {self.dtype}")

    def build(self) -> CompactCropDataset:
        """Build the dataset."""
        self.validate()
        return CompactCropDataset(
            compact_dir=self.compact_dir,
            training_modalities=self.training_modalities,
            dtype=np.dtype(self.dtype),
            normalize=self.normalize,
            num_samples=self.num_samples,
            dataset_percentage=self.dataset_percentage,
            seed=self.seed,
            read_threads=self.read_threads,
            prewarm=self.prewarm,
        )
