"""Module for converting a dataset of GeoTiffs into a training dataset set up of h5py files."""

import hashlib
import json
import logging
import multiprocessing as mp
import os
import pickle  # nosec B403 - only reads pickles this module wrote to work_dir
import uuid
from dataclasses import dataclass, field
from typing import Any

import h5py
import hdf5plugin
import numpy as np
import pandas as pd
from einops import rearrange
from tqdm import tqdm
from upath import UPath

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import (
    IMAGE_TILE_SIZE,
    SENTINEL1_EDGE_NOISE_MAX_LINEAR,
    SENTINEL1_NODATA,
    YEAR_NUM_TIMESTEPS,
    Modality,
    ModalitySpec,
    TimeSpan,
    get_modality_specs_from_names,
)
from olmoearth_pretrain.data.utils import convert_to_db
from olmoearth_pretrain.dataset.parse import parse_dataset
from olmoearth_pretrain.dataset.sample import (
    ModalityTile,
    SampleInformation,
    image_tiles_to_samples,
    load_image_for_sample,
)

logger = logging.getLogger(__name__)

mp.set_start_method("spawn", force=True)

# Why a Sentinel-1 timestep is left out of a subtile (uint8 codes in
# SampleInformation.dropped_timesteps).
S1_TIMESTEP_KEPT = 0
S1_TIMESTEP_NODATA = 1
S1_TIMESTEP_EDGE_NOISE = 2

# Version of what the processing pass records on a sample. It is part of the build
# signature, so staged builds only merge, write or reuse pickles of the same version.
# 2: Sentinel-1 nodata and edge noise drop timesteps per subtile instead of the modality.
PROCESSING_VERSION = 2


@dataclass
class ConvertToH5pyConfig(Config):
    """Configuration for converting GeoTiffs to H5py files.

    See https://docs.h5py.org/en/stable/high/dataset.html for more information on compression settings.
    """

    tile_path: str
    supported_modality_names: list[str]  # List of modality names
    multiprocessed_h5_creation: bool = True
    compression: str | None = None  # Compression algorithm
    compression_opts: int | None = None  # Compression level (0-9 for gzip)
    shuffle: bool | None = None  # Enable shuffle filter (only used with compression)
    chunk_options: tuple | None = (
        None  # Chunking configuration. None: disabled. True: auto (data_item.shape). tuple: specific shape.
    )
    tile_size: int = IMAGE_TILE_SIZE
    # Processes may go to sleep state if we use too many processes
    reserved_cores: int = (
        10  # Number of cores to reserve and not used for multiprocessing
    )
    required_modality_names: list[str] = field(
        default_factory=lambda: list()
    )  # Samples without all of these are skipped
    # Split the build across jobs. "all" runs everything in one job. Otherwise run
    # "process" for every shard_index in [0, num_shards) (loads each sample to drop bad
    # modalities), then "prepare" once (merges the shards, filters samples and writes the
    # metadata), then "write" for every shard_index (writes that shard's h5 files). The
    # stages exchange pickles in work_dir. The output is the same as with "all".
    stage: str = "all"
    num_shards: int = 1
    shard_index: int = 0
    work_dir: str | None = None
    # Optional work_dir of an earlier staged build of the same tile_path: its "process"
    # pickles are reused for the samples they cover instead of reloading those samples.
    reuse_processed_dir: str | None = None
    # Root under which the h5 folder is written, as
    # <output_root>/h5py_data.../<modalities>/<num samples>. Defaults to tile_path. Set it
    # to build a new copy of a dataset without touching the folder runs are reading.
    output_root: str | None = None
    # Per-modality tile roots, by modality name, for modalities whose CSV and tiles live
    # outside tile_path (e.g. regenerated tiles kept next to the originals).
    modality_tile_paths: dict[str, str] = field(default_factory=dict)
    # Allow writing into an h5 folder that already holds a build. Off by default, since
    # rewriting the files of a dataset that runs are reading corrupts it for them.
    overwrite: bool = False
    # Chunk spatial modalities into spatial_chunk_px x spatial_chunk_px tiles in H and W
    # (times the modality's image_tile_size_factor, capped at the array size), each
    # holding every timestep and channel. Other items keep one chunk. A loader that
    # reads only its crop then reads a fraction of each file. None keeps one chunk per
    # item. Can't be combined with chunk_options.
    spatial_chunk_px: int | None = None

    def build(self) -> "ConvertToH5py":
        """Build the ConvertToH5py object."""
        return ConvertToH5py(
            tile_path=UPath(self.tile_path),
            output_root=UPath(self.output_root) if self.output_root else None,
            modality_tile_paths={
                Modality.get(name): UPath(path)
                for name, path in self.modality_tile_paths.items()
            },
            overwrite=self.overwrite,
            spatial_chunk_px=self.spatial_chunk_px,
            supported_modalities=get_modality_specs_from_names(
                self.supported_modality_names
            ),
            multiprocessed_h5_creation=self.multiprocessed_h5_creation,
            compression=self.compression,
            compression_opts=self.compression_opts,
            shuffle=self.shuffle,
            chunk_options=self.chunk_options,
            tile_size=self.tile_size,
            reserved_cores=self.reserved_cores,
            required_modalities=get_modality_specs_from_names(
                self.required_modality_names
            ),
            stage=self.stage,
            num_shards=self.num_shards,
            shard_index=self.shard_index,
            work_dir=UPath(self.work_dir) if self.work_dir is not None else None,
            reuse_processed_dir=(
                UPath(self.reuse_processed_dir)
                if self.reuse_processed_dir is not None
                else None
            ),
        )


class ConvertToH5py:
    """Class for converting a dataset of GeoTiffs into a training dataset set up of h5py files."""

    h5py_folder: str = "h5py_data_w_missing_timesteps"
    latlon_distribution_fname: str = "latlon_distribution.npy"
    sample_metadata_fname: str = "sample_metadata.csv"
    sample_file_pattern: str = "sample_{index}.h5"
    compression_settings_fname: str = "compression_settings.json"
    # Written by a staged build's prepare stage; its write stage checks it (see run).
    build_token_fname: str = ".build_token"
    missing_timesteps_mask_group_name: str = "missing_timesteps_masks"

    def __init__(
        self,
        tile_path: UPath,
        supported_modalities: list[ModalitySpec],
        multiprocessed_sample_processing: bool = True,
        multiprocessed_h5_creation: bool = True,
        compression: str | None = None,
        compression_opts: int | None = None,
        shuffle: bool | None = None,
        chunk_options: tuple | bool | None = None,
        tile_size: int = IMAGE_TILE_SIZE,
        reserved_cores: int = 10,
        required_modalities: list[ModalitySpec] = [],
        stage: str = "all",
        num_shards: int = 1,
        shard_index: int = 0,
        work_dir: UPath | None = None,
        reuse_processed_dir: UPath | None = None,
        output_root: UPath | None = None,
        modality_tile_paths: dict[ModalitySpec, UPath] | None = None,
        overwrite: bool = False,
        spatial_chunk_px: int | None = None,
    ) -> None:
        """Initialize the ConvertToH5py object.

        Args:
            tile_path: The path to the tile directory, containing csvs for each modality and tiles
            supported_modalities: The list of modalities to convert to h5py that will be available in this dataset
            multiprocessed_sample_processing: Whether to process samples in parallel
            multiprocessed_h5_creation: Whether to create the h5py files in parallel
            compression: Compression algorithm to use (None, "gzip", "lzf", "szip")
            compression_opts: Compression level (0-9 for gzip), only used with gzip compression
            shuffle: Enable shuffle filter, only used with compression
            chunk_options: Chunking configuration.
                         None: chunking disabled.
                         True: auto-chunk (chunks will match dataset shape).
                         tuple: specify a chunk shape. If tuple rank differs from data rank,
                                it's adjusted (padded with full dimension sizes or truncated).
            tile_size: The size of the tile to split the image into. It is based on the IMAGE_TILE_SIZE, so
                higher-resolution modalities like NAIP would be split up correspondingly.
            reserved_cores: The number of cores to reserve and not use for multiprocessing.
            required_modalities: Samples without all of these modalities will be skipped.
            stage: "all", or one of "process", "prepare", "write" to split the build
                across jobs (see ConvertToH5pyConfig.stage).
            num_shards: Number of jobs the "process" and "write" stages are split into.
            shard_index: The shard this job handles in the "process" or "write" stage.
            work_dir: Directory for the pickles the split stages exchange.
            reuse_processed_dir: work_dir of an earlier staged build whose "process"
                pickles are reused for the samples they cover.
            output_root: Root of the h5 folder (see set_h5py_dir). Defaults to tile_path.
            modality_tile_paths: Tile roots for modalities whose CSV and tiles are not
                under tile_path.
            overwrite: Allow writing into an h5 folder that already holds a build.
            spatial_chunk_px: Chunk size in H and W for spatial modalities (see
                ConvertToH5pyConfig.spatial_chunk_px). None keeps one chunk per item.
        """
        self.tile_path = tile_path
        self.output_root = output_root if output_root is not None else tile_path
        self.modality_tile_paths = dict(modality_tile_paths or {})
        unsupported = set(self.modality_tile_paths) - set(supported_modalities)
        if unsupported:
            raise ValueError(
                "modality_tile_paths has modalities that are not supported: "
                f"{sorted(m.name for m in unsupported)}"
            )
        self.overwrite = overwrite
        if spatial_chunk_px is not None:
            if spatial_chunk_px <= 0:
                raise ValueError(
                    f"spatial_chunk_px must be positive, got {spatial_chunk_px}"
                )
            if chunk_options is not None:
                raise ValueError("Set only one of spatial_chunk_px and chunk_options")
        self.spatial_chunk_px = spatial_chunk_px
        self.supported_modalities = supported_modalities
        logger.info(f"Supported modalities: {self.supported_modalities}")
        time_only = [
            m.name
            for m in supported_modalities
            if m.is_multitemporal and not m.is_spatial
        ]
        if Modality.SENTINEL1 in supported_modalities and time_only:
            # Leaving out a subtile's first or last S1 month can make the reader crop
            # the sample's timestamps (OlmoEarthDataset._crop_timestamps_and_masks).
            # Time-only modalities have no mask and are not cropped, so they would
            # shift against the timestamps.
            raise ValueError(
                f"Can't build {time_only} together with sentinel1: dropping S1 months "
                "per subtile can crop the reader's timestamps, which time-only "
                "modalities don't follow yet"
            )
        self.multiprocessed_sample_processing = multiprocessed_sample_processing
        self.multiprocessed_h5_creation = multiprocessed_h5_creation
        self.compression = compression
        self.compression_opts = compression_opts
        self.shuffle = shuffle
        self.chunk_options = chunk_options
        self.h5py_dir: UPath | None = None
        self.required_modalities = required_modalities
        if IMAGE_TILE_SIZE % tile_size != 0:
            raise ValueError(
                f"Tile size {tile_size} must be a factor of {IMAGE_TILE_SIZE}"
            )
        self.tile_size = tile_size
        # Tile_size_split_factor is the factor by which the tile size is split into subtiles
        self.num_subtiles_per_dim = IMAGE_TILE_SIZE // tile_size
        self.num_subtiles = self.num_subtiles_per_dim**2
        self.reserved_cores = reserved_cores
        if stage not in ("all", "process", "prepare", "write"):
            raise ValueError(f"Unknown stage {stage!r}")
        if stage != "all" and work_dir is None:
            raise ValueError(f"stage {stage!r} needs a work_dir")
        if not 0 <= shard_index < num_shards:
            raise ValueError(f"shard_index {shard_index} not in [0, {num_shards})")
        self.stage = stage
        self.num_shards = num_shards
        self.shard_index = shard_index
        self.work_dir = work_dir
        self.reuse_processed_dir = reuse_processed_dir

    @property
    def compression_settings_suffix(self) -> str:
        """String representation of the compression settings.

        Use for folder naming.
        """
        compression_str = ""
        if self.compression is not None:
            compression_str = f"_{self.compression}"
        if self.compression_opts is not None:
            compression_str += f"_{self.compression_opts}"
        if self.shuffle is not None:
            compression_str += "_shuffle"
        return compression_str

    @property
    def image_tile_size_suffix(self) -> str:
        """String representation of the image tile size."""
        return f"_{self.tile_size}_x_{self.num_subtiles}"

    def _get_samples(self) -> list[SampleInformation]:
        """Get the samples from the raw dataset (image tile directory)."""
        tiles = parse_dataset(
            self.tile_path,
            self.supported_modalities,
            modality_paths=self.modality_tile_paths,
        )
        # image_tiles_to_samples iterates a set, so its order differs between processes
        # (string hashing is randomized); sort so that every build, and every shard of a
        # staged build, sees the same order.
        samples = sorted(
            image_tiles_to_samples(tiles, self.supported_modalities),
            key=self._sample_key,
        )
        logger.info(f"Total samples: {len(samples)}")
        logger.info("Distribution of samples before filtering:\n")
        self._log_modality_distribution(samples)
        return samples

    def process_sample_into_h5(
        self, index_sample_tuple: tuple[int, tuple[int, SampleInformation]]
    ) -> None:
        """Process a sample into an h5 file."""
        i, (sublock_index, sample) = index_sample_tuple
        h5_file_path = self._get_h5_file_path(i)
        # Comment out the exist check because if somehow the h5 generation is interrupted
        # When rerun the process, there're maybe some broken h5 files (partially written, invalid)
        # if h5_file_path.exists():
        #     return
        self._create_h5_file(sample, h5_file_path, sublock_index)

    def process_sample_subtiles_into_h5(
        self, index_sample_tuple: tuple[int, SampleInformation]
    ) -> None:
        """Write the h5 files of every subtile of a sample, loading its images once.

        The subtiles get consecutive indices starting at the given one.
        """
        first_index, sample = index_sample_tuple
        images = self._load_images(sample)
        for sublock_index in range(self.num_subtiles):
            h5_file_path = self._get_h5_file_path(first_index + sublock_index)
            self._create_h5_file(sample, h5_file_path, sublock_index, images)

    def create_h5_dataset(self, samples: list[tuple[int, SampleInformation]]) -> None:
        """Create a dataset of the samples in h5 format in a shared weka directory under the given fingerprint.

        ``samples`` holds every (subtile index, sample) pair in sample-major order, as
        built by prepare_h5_dataset; each sample's images are loaded once for all of its
        subtiles.
        """
        groups = []
        for first_index in range(0, len(samples), self.num_subtiles):
            sample = samples[first_index][1]
            for j in range(self.num_subtiles):
                if samples[first_index + j] != (j, sample):
                    raise ValueError("samples must be in sample-major subtile order")
            groups.append((first_index, sample))
        self._create_h5_files(groups)

    def _create_h5_files(self, groups: list[tuple[int, SampleInformation]]) -> None:
        """Write the h5 files of the given (first subtile index, sample) groups."""
        if self.multiprocessed_h5_creation:
            num_processes = max(1, mp.cpu_count() - self.reserved_cores)
            logger.info(f"Creating H5 dataset using {num_processes} processes")
            with mp.Pool(processes=num_processes) as pool:
                # Process samples in parallel and track progress with tqdm
                _ = list(
                    tqdm(
                        pool.imap(self.process_sample_subtiles_into_h5, groups),
                        total=len(groups),
                        desc="Creating H5 files",
                    )
                )
        else:
            for group in groups:
                logger.info(f"Processing sample at index {group[0]}")
                self.process_sample_subtiles_into_h5(group)

    def save_sample_metadata(
        self, samples: list[tuple[int, SampleInformation]]
    ) -> None:
        """Save metadata about which samples contain which modalities."""
        if self.h5py_dir is None:
            raise ValueError("h5py_dir is not set")
        csv_path = self.h5py_dir / self.sample_metadata_fname
        logger.info(f"Writing metadata CSV to {csv_path}")

        # Create a DataFrame to store the metadata
        metadata_dict: dict = {
            "sample_index": [],
        }

        # Add columns for each supported modality
        for modality in self.supported_modalities:
            metadata_dict[modality.name] = []

        # Populate the DataFrame with metadata from each sample
        for i, (sublock_index, sample) in enumerate(samples):
            metadata_dict["sample_index"].append(i)

            # Set modality presence (1 if present, 0 if not). A modality whose subtile
            # leaves out every timestep is not written to that subtile's h5 file.
            for modality in self.supported_modalities:
                present = modality in sample.modalities
                keep = self._kept_timesteps(sample, modality, sublock_index)
                if keep is not None and not keep.any():
                    present = False
                metadata_dict[modality.name].append(1 if present else 0)

        # Write the DataFrame to a CSV file
        df = pd.DataFrame(metadata_dict)
        df.to_csv(csv_path, index=False)

    def _get_h5_file_path(self, index: int) -> UPath:
        """Get the h5 file path."""
        if self.h5py_dir is None:
            raise ValueError("h5py_dir is not set")
        return self.h5py_dir / self.sample_file_pattern.format(index=index)

    @property
    def latlon_distribution_path(self) -> UPath:
        """Get the path to the latlon distribution file."""
        if self.h5py_dir is None:
            raise ValueError("h5py_dir is not set")
        return self.h5py_dir / self.latlon_distribution_fname

    def save_latlon_distribution(
        self, samples: list[tuple[int, SampleInformation]]
    ) -> None:
        """Save the latlon distribution to a file."""
        logger.info(f"Saving latlon distribution to {self.latlon_distribution_path}")
        latlons = np.array([sample.get_latlon() for _, sample in samples])
        with self.latlon_distribution_path.open("wb") as f:
            np.save(f, latlons)

    def _find_longest_timestamps_array(
        self, spacetime_varying_modalities: dict[ModalitySpec, np.ndarray]
    ) -> np.ndarray:
        """Find the timestamps for the sample with the most timestamps."""
        return spacetime_varying_modalities[
            max(
                spacetime_varying_modalities,
                key=lambda k: len(spacetime_varying_modalities[k]),
            )
        ]

    def _create_missing_timesteps_masks(
        self,
        spacetime_varying_modalities: dict[ModalitySpec, np.ndarray],
        longest_timestamps_array: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Create missing timesteps masks for each modality."""
        missing_timesteps_masks_data: dict[str, np.ndarray] = {}
        for mod_spec, mod_timestamps in spacetime_varying_modalities.items():
            # Create a boolean mask indicating presence of each timestamp from longest_timestamps_array
            # in the current modality's timestamps.
            # np.all(..., axis=1) checks for full row match (day, month, year)
            # np.any(...) checks if any of mod_timestamps' rows match the current longest_ts
            mask = np.array(
                [
                    np.any(np.all(longest_ts == mod_timestamps, axis=1))
                    for longest_ts in longest_timestamps_array
                ],
                dtype=bool,
            )
            missing_timesteps_masks_data[mod_spec.name] = mask
        return missing_timesteps_masks_data

    def _remove_bad_modalities_from_sample(
        self, sample: SampleInformation
    ) -> SampleInformation:
        """Remove bad modalities from the sample."""
        modalities_to_remove = set()
        for modality in sample.modalities:
            sample_modality = sample.modalities[modality]
            image = self.load_sample(sample_modality, sample)
            # Remove modalities that contains any nan
            if np.any(np.isnan(image)):
                logger.warning(
                    f"Image for modality {modality.name} contains NaN values, removing this modality"
                )
                modalities_to_remove.add(modality)
            # Remove ERA5 and OSM Raster if they are all zeros
            if (
                modality == Modality.ERA5_10
                or modality == Modality.OPENSTREETMAP_RASTER
            ) and np.all(image == 0):
                logger.warning(
                    f"Image for modality {modality.name} is all zeros, removing this modality"
                )
                modalities_to_remove.add(modality)
            # Remove ERA5L daily if it contains any nodata sentinel values (-9999.0)
            if modality == Modality.ERA5L_DAY_10 and np.any(image == -9999.0):
                logger.warning(
                    f"Image for modality {modality.name} contains nodata values, removing this modality"
                )
                modalities_to_remove.add(modality)
            # S1 timesteps with nodata or GRD border noise are left out per subtile (in
            # _create_h5_file); S1 is removed only if no subtile keeps any timestep.
            if modality == Modality.SENTINEL1 and modality not in modalities_to_remove:
                flags = self._sentinel1_timestep_flags(image)
                dropped = flags != S1_TIMESTEP_KEPT
                if dropped.all():
                    logger.warning(
                        f"Every {modality.name} timestep has nodata or edge noise in "
                        "every subtile, removing this modality"
                    )
                    modalities_to_remove.add(modality)
                elif modality in self.required_modalities and dropped.all(axis=1).any():
                    # A required modality must be in every subtile's h5 file. Removing it
                    # here lets the required-modality filter drop the sample.
                    logger.warning(
                        f"A subtile has no {modality.name} timestep without nodata or "
                        "edge noise, and the modality is required: removing it"
                    )
                    modalities_to_remove.add(modality)
                elif dropped.any():
                    # A new dict: samples copied with dataclasses.replace share theirs.
                    sample.dropped_timesteps = {
                        **sample.dropped_timesteps,
                        modality.name: flags,
                    }
        for modality in modalities_to_remove:
            del sample.modalities[modality]
        return sample

    def _sentinel1_timestep_flags(self, image: np.ndarray) -> np.ndarray:
        """Which Sentinel-1 timesteps each subtile leaves out, and why.

        Args:
            image: the tile's linear backscatter [H, W, T, C], before dB conversion.

        Returns:
            uint8 [num_subtiles, T] (subtile index as in _create_h5_file):
            S1_TIMESTEP_NODATA where the subtile has a nodata value at that timestep,
            else S1_TIMESTEP_EDGE_NOISE where it has a value at or below
            SENTINEL1_EDGE_NOISE_MAX_LINEAR, else S1_TIMESTEP_KEPT.
        """
        h, w, t, c = image.shape
        n = self.num_subtiles_per_dim
        if h != w or h % n != 0:
            raise ValueError(f"Unexpected Sentinel-1 image shape {image.shape}")
        blocks = image.reshape(n, h // n, n, w // n, t, c)
        nodata = (blocks == SENTINEL1_NODATA).any(axis=(1, 3, 5))  # [n, n, T]
        noise = (blocks <= SENTINEL1_EDGE_NOISE_MAX_LINEAR).any(axis=(1, 3, 5))
        flags = np.where(
            nodata,
            S1_TIMESTEP_NODATA,
            np.where(noise, S1_TIMESTEP_EDGE_NOISE, S1_TIMESTEP_KEPT),
        )
        return flags.reshape(n * n, t).astype(np.uint8)

    def _kept_timesteps(
        self, sample: SampleInformation, modality: ModalitySpec, sublock_index: int
    ) -> np.ndarray | None:
        """Bool [T] of the modality's timesteps this subtile keeps; None keeps all."""
        flags = getattr(sample, "dropped_timesteps", {}).get(modality.name)
        if flags is None:
            return None
        if flags.shape[0] != self.num_subtiles:
            raise ValueError(
                f"{modality.name} timestep flags are for {flags.shape[0]} subtiles, but "
                f"this build splits each tile into {self.num_subtiles}"
            )
        return flags[sublock_index] == S1_TIMESTEP_KEPT

    @staticmethod
    def _drop_timesteps(
        image: np.ndarray, mask: np.ndarray | None, keep: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Remove timesteps from an [H, W, T, C] image and mark them missing in its mask.

        The reader places a modality's timesteps, in order, at the True entries of its
        missing-timesteps mask, so timestep k corresponds to the k-th True entry.
        """
        if len(keep) != image.shape[2]:
            raise ValueError(
                f"keep has {len(keep)} timesteps but the image has {image.shape[2]}"
            )
        if mask is not None:
            mask = mask.copy()
            present = np.flatnonzero(mask)
            n = min(len(present), len(keep))
            mask[present[:n][~keep[:n]]] = False
        return image[:, :, keep, :], mask

    def _log_dropped_timesteps(self, samples: list[SampleInformation]) -> None:
        """Log how many timesteps the build leaves out per modality, by reason."""
        reasons = {
            S1_TIMESTEP_NODATA: "nodata",
            S1_TIMESTEP_EDGE_NOISE: "edge noise",
        }
        for modality in self.supported_modalities:
            all_flags = [
                sample.dropped_timesteps[modality.name]
                for sample in samples
                if modality.name in getattr(sample, "dropped_timesteps", {})
            ]
            if not all_flags:
                continue
            subtiles_affected = sum(
                int((flags != S1_TIMESTEP_KEPT).any(axis=1).sum())
                for flags in all_flags
            )
            subtiles_emptied = sum(
                int((flags != S1_TIMESTEP_KEPT).all(axis=1).sum())
                for flags in all_flags
            )
            counts = {
                name: sum(int((flags == code).sum()) for flags in all_flags)
                for code, name in reasons.items()
            }
            logger.info(
                f"{modality.name}: {subtiles_affected} subtiles leave out timesteps "
                f"({', '.join(f'{v} for {k}' for k, v in counts.items())}); "
                f"{subtiles_emptied} of them keep none"
            )

    def _process_samples(
        self, samples: list[SampleInformation]
    ) -> list[SampleInformation]:
        """Process samples before the filtering process."""
        total_sample_indices = len(samples)
        if self.multiprocessed_sample_processing:
            num_processes = max(1, mp.cpu_count() - self.reserved_cores)
            logger.info(f"Processing samples using {num_processes} processes")
            with mp.Pool(processes=num_processes) as pool:
                # Process samples in parallel and track progress with tqdm
                processed_samples = list(
                    tqdm(
                        pool.imap(self._remove_bad_modalities_from_sample, samples),
                        total=total_sample_indices,
                        desc="Processing samples",
                    )
                )
        else:
            processed_samples = []
            for i, sample in enumerate(samples):
                logger.info(f"Processing sample {i}")
                processed_sample = self._remove_bad_modalities_from_sample(sample)
                processed_samples.append(processed_sample)
        return processed_samples

    def _load_images(self, sample: SampleInformation) -> dict[ModalitySpec, np.ndarray]:
        """Load the full (not yet subtiled) image of every modality of a sample."""
        images = {}
        for modality, sample_modality in sample.modalities.items():
            image = self.load_sample(sample_modality, sample)
            if modality == Modality.SENTINEL1:
                # Convert Sentinel1 data to dB
                image = convert_to_db(image)
            images[modality] = image
        return images

    def _create_h5_file(
        self,
        sample: SampleInformation,
        h5_file_path: UPath,
        sublock_index: int,
        images: dict[ModalitySpec, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Create the h5 file.

        ``images`` are the sample's full images from _load_images; they are loaded here
        when not given.
        """
        sample_dict = {}
        sample_dict["latlon"] = sample.get_latlon().astype(np.float32)
        multi_temporal_timestamps_dict = sample.get_timestamps()

        # Compute longest timestamps from only spacetime varying modalities
        # This is used to deal with the case that when ERA5 is available, it always has full 12 months
        # But other spacetime varying modalities may have way less months
        spacetime_varying_modalities = {
            modality: timestamps
            for modality, timestamps in multi_temporal_timestamps_dict.items()
            if modality.is_spacetime_varying
        }
        # Note that with the longest timestamps array, we cut all modalities to this range
        # Anything outside of this range is considered missing
        longest_timestamps_array = self._find_longest_timestamps_array(
            spacetime_varying_modalities
        )
        missing_timesteps_masks_data = self._create_missing_timesteps_masks(
            spacetime_varying_modalities, longest_timestamps_array
        )

        sample_dict["timestamps"] = longest_timestamps_array

        if images is None:
            images = self._load_images(sample)
        for modality in sample.modalities:
            image = images[modality]

            if modality.is_spatial:
                # Calculate row and column indices for grid
                if image.shape[0] != image.shape[1]:
                    raise ValueError("Expected image width to match image height")
                if image.shape[0] % self.num_subtiles_per_dim != 0:
                    raise ValueError(
                        f"Got image size {image.shape[0]} which is not multiple of subtile count {self.num_subtiles_per_dim}"
                    )
                tile_size = image.shape[0] // self.num_subtiles_per_dim
                row = (sublock_index // self.num_subtiles_per_dim) * tile_size
                col = (sublock_index % self.num_subtiles_per_dim) * tile_size
                logger.info(f"Sublock index: {sublock_index}, row: {row}, col: {col}")
                logger.info(f"Image shape: {image.shape}")
                image = image[row : row + tile_size, col : col + tile_size, ...]
                logger.info(f"Image shape after slicing: {image.shape}")

            keep = self._kept_timesteps(sample, modality, sublock_index)
            if keep is not None:
                if not keep.any():
                    # Nothing usable in this subtile: leave the modality out.
                    missing_timesteps_masks_data.pop(modality.name, None)
                    continue
                image, mask = self._drop_timesteps(
                    image, missing_timesteps_masks_data.get(modality.name), keep
                )
                if mask is not None:
                    missing_timesteps_masks_data[modality.name] = mask

            sample_dict[modality.name] = image

        # w+b as sometimes metadata needs to be read as well for different chunking/compression settings
        with h5_file_path.open("w+b") as f:
            with h5py.File(f, "w") as h5file:
                # Write datasets for latlon, timestamps, and modality images
                for item_name, data_item in sample_dict.items():
                    logger.info(
                        f"Writing item {item_name} to h5 file path {h5_file_path}"
                    )
                    # Create dataset with optional compression
                    create_kwargs: dict[str, Any] = {}
                    # Maybe want to move this into a seperate class for ease of use
                    if self.compression is not None:
                        # Gzip is natively supported by h5py
                        if self.compression == "gzip":
                            create_kwargs["compression"] = self.compression
                            if self.compression_opts is not None:
                                create_kwargs["compression_opts"] = (
                                    self.compression_opts
                                )
                            if self.shuffle is not None:
                                create_kwargs["shuffle"] = self.shuffle
                        # For other compression algorithms, we switch to hdf5plugin
                        elif self.compression == "zstd":
                            create_kwargs["compression"] = hdf5plugin.Zstd(
                                clevel=self.compression_opts
                            )
                        elif self.compression == "lz4":
                            create_kwargs["compression"] = hdf5plugin.LZ4(nbytes=0)
                        else:
                            raise ValueError(
                                f"Unsupported compression: {self.compression}"
                            )

                        # Apply chunking based on self.chunk_options
                        spatial_chunks = self._spatial_chunks(item_name, data_item)
                        if spatial_chunks is not None:
                            create_kwargs["chunks"] = spatial_chunks
                        elif self.chunk_options is True:  # auto-chunk
                            create_kwargs["chunks"] = True  # need to configure
                        elif (
                            isinstance(self.chunk_options, tuple)
                            and self.chunk_options is not None
                        ):  # Specific chunk shape
                            num_data_dims = len(data_item.shape)
                            final_chunks_list = []
                            for i in range(num_data_dims):
                                if i < len(self.chunk_options):
                                    final_chunks_list.append(self.chunk_options[i])
                                else:
                                    # If chunk_options is shorter, pad with full data dimension size
                                    final_chunks_list.append(data_item.shape[i])
                            logger.info(f"Final chunks list: {final_chunks_list}")
                            create_kwargs["chunks"] = tuple(final_chunks_list)
                        else:
                            logger.info(
                                f"Chunk options: using chunk size {data_item.shape}"
                            )
                            create_kwargs["chunks"] = (
                                data_item.shape
                            )  # use the dataset item shape as the chunk so it effectively does no chunking

                    elif self.spatial_chunk_px is not None:
                        spatial_chunks = self._spatial_chunks(item_name, data_item)
                        if spatial_chunks is not None:
                            create_kwargs["chunks"] = spatial_chunks

                    # Create the dataset per item
                    logger.info(
                        f"Creating dataset for {item_name} with kwargs: {create_kwargs}"
                    )
                    h5file.create_dataset(item_name, data=data_item, **create_kwargs)

                # Store missing timesteps masks in a dedicated group
                if missing_timesteps_masks_data:
                    masks_group = h5file.create_group(
                        self.missing_timesteps_mask_group_name
                    )
                    for mod_name, mask_array in missing_timesteps_masks_data.items():
                        logger.info(
                            f"Writing missing timesteps mask for {mod_name} to h5 file path {h5_file_path}"
                        )
                        # Boolean masks typically don't benefit from compression/shuffle
                        masks_group.create_dataset(mod_name, data=mask_array)
        return sample_dict

    def _spatial_chunks(
        self, item_name: str, data_item: np.ndarray
    ) -> tuple[int, ...] | None:
        """Chunk shape for a spatial modality's [H, W, ...] array, or None.

        None for anything that is not a spatial modality of this build (latlon,
        timestamps, non-spatial modalities) or when spatial_chunk_px is unset.
        """
        if self.spatial_chunk_px is None:
            return None
        spec = next((m for m in self.supported_modalities if m.name == item_name), None)
        if spec is None or not spec.is_spatial or data_item.ndim < 2:
            return None
        size = int(self.spatial_chunk_px * spec.image_tile_size_factor)
        height, width = data_item.shape[:2]
        return (min(size, height), min(size, width), *data_item.shape[2:])

    def _log_modality_distribution(self, samples: list[SampleInformation]) -> None:
        """Log the modality distribution."""
        # Log modality distribution
        modality_counts: dict[str, int] = {}
        modality_combinations: dict[frozenset[str], int] = {}

        for sample in samples:
            # Count individual modalities
            for modality in sample.modalities:
                modality_counts[modality.name] = (
                    modality_counts.get(modality.name, 0) + 1
                )

            # Count modality combinations
            combination = frozenset(m.name for m in sample.modalities)
            modality_combinations[combination] = (
                modality_combinations.get(combination, 0) + 1
            )

        # Log individual modality counts
        for modality_name, count in modality_counts.items():
            percentage = (count / len(samples)) * 100
            logger.info(
                f"Modality {modality_name}: {count} samples ({percentage:.1f}%)"
            )

        # Log modality combinations
        logger.info("\nModality combinations:")
        for combination, count in modality_combinations.items():
            percentage = (count / len(samples)) * 100
            logger.info(
                f"{'+'.join(sorted(combination))}: {count} samples ({percentage:.1f}%)"
            )

    def set_h5py_dir(self, num_samples: int) -> None:
        """Set the h5py directory.

        This can only be set once to ensure consistency.

        Args:
            num_samples: Number of samples in the dataset
        """
        if self.h5py_dir is not None:
            logger.warning("h5py_dir is already set, ignoring new value")
            return

        required_modalities_suffix = ""
        if self.required_modalities:
            required_modalities_suffix = "_required_" + "_".join(
                sorted([modality.name for modality in self.required_modalities])
            )
        h5py_dir = (
            self.output_root
            / f"{self.h5py_folder}{self.compression_settings_suffix}{self.image_tile_size_suffix}"
            / (
                "_".join(
                    sorted([modality.name for modality in self.supported_modalities])
                )
                + required_modalities_suffix
            )
            / str(num_samples)
        )
        self.h5py_dir = h5py_dir
        logger.info(f"Setting h5py_dir to {self.h5py_dir}")
        os.makedirs(self.h5py_dir, exist_ok=True)

    @classmethod
    def load_sample(
        cls, sample_modality: ModalityTile, sample: SampleInformation
    ) -> np.ndarray:
        """Load the sample."""
        image = load_image_for_sample(sample_modality, sample)

        if image.ndim == 4:
            modality_data = rearrange(image, "t c h w -> h w t c")
        elif image.ndim == 3:
            modality_data = rearrange(image, "c h w -> h w c")
        elif image.ndim == 2:
            # It is already in the correct shape (t, c)
            modality_data = image
        else:
            raise ValueError(
                f"Unexpected image shape {image.shape} for modality {sample_modality.modality.name}"
            )
        return modality_data

    def _filter_samples(
        self, samples: list[SampleInformation]
    ) -> list[SampleInformation]:
        """Filter samples to adjust to the OlmoEarthSample format."""
        logger.info(f"Number of samples before filtering: {len(samples)}")

        # Remove bad modalities from samples
        # This ensures that the metadata is consistent with the actual data saved in h5
        processed_samples = self._process_samples(samples)
        return self._filter_processed_samples(processed_samples)

    def _filter_processed_samples(
        self, processed_samples: list[SampleInformation]
    ) -> list[SampleInformation]:
        """Filter samples whose bad modalities were already removed by _process_samples."""
        filtered_samples = []
        for sample in processed_samples:
            if not all(
                modality in self.supported_modalities
                for modality in sample.modalities
                # TODO: clarify usage of ignore when parsing
                if not modality.ignore_when_parsing
            ):
                logger.info("Skipping sample because it has unsupported modalities")
                continue
            if any(
                modality not in sample.modalities
                for modality in self.required_modalities
            ):
                logger.info(
                    "Skipping sample because it does not have a required modality"
                )
                continue

            if sample.time_span != TimeSpan.YEAR:
                logger.debug(
                    "Skipping sample because it is not the yearly frequency data"
                )
                continue

            multi_temporal_timestamps_dict = sample.get_timestamps()
            spacetime_varying_modalities = {
                modality: timestamps
                for modality, timestamps in multi_temporal_timestamps_dict.items()
                if modality.is_spacetime_varying
            }

            if len(spacetime_varying_modalities) == 0:
                logger.info(
                    "Skipping sample because it has no spacetime varying modalities"
                )
                continue

            # To align with ERA5, which either missing (for ocean) or has 12 timesteps
            # We require at least one spacetime varying modality to have 12 timesteps
            # e.g., for Presto dataset, only 43 samples not meeting this requirement
            longest_timestamps_array = self._find_longest_timestamps_array(
                spacetime_varying_modalities
            )
            if len(longest_timestamps_array) < YEAR_NUM_TIMESTEPS:
                logger.info(
                    "Skipping sample because it does not have at least 12 timesteps"
                )
                continue

            filtered_samples.append(sample)

        logger.info("Distribution of samples after filtering:")
        self._log_modality_distribution(filtered_samples)
        self._log_dropped_timesteps(filtered_samples)
        return filtered_samples

    def get_and_filter_samples(self) -> list[SampleInformation]:
        """Get and filter samples.

        This parses csvs, loads images, and filters samples to adjust to the OlmoEarthSample format.
        """
        samples = self._get_samples()
        return self._filter_samples(samples)

    def _compression_settings(self) -> dict[str, Any]:
        """The compression and chunk settings recorded in compression_settings.json."""
        return {
            "compression": (
                str(self.compression) if self.compression is not None else None
            ),
            "compression_opts": (
                int(self.compression_opts)
                if self.compression_opts is not None
                else None
            ),
            "shuffle": bool(self.shuffle) if self.shuffle is not None else None,
            "spatial_chunk_px": self.spatial_chunk_px,
            # As a list, so the value read back from JSON compares equal.
            "chunk_options": (
                [int(size) for size in self.chunk_options]
                if isinstance(self.chunk_options, tuple | list)
                else self.chunk_options
            ),
        }

    def save_compression_settings(self) -> None:
        """Save compression settings to a JSON file."""
        if self.h5py_dir is None:
            raise ValueError("h5py_dir is not set")

        settings = self._compression_settings()

        settings_path = self.h5py_dir / self.compression_settings_fname
        logger.info(f"Saving compression settings to {settings_path}")
        with settings_path.open("w") as f:
            json.dump(settings, f, indent=2)

    def prepare_h5_dataset(
        self, samples: list[SampleInformation], create_files: bool = True
    ) -> None:
        """Prepare the h5 dataset (and write its files unless create_files is False)."""
        tuples = []
        for sample in samples:
            for j in range(self.num_subtiles):
                tuples.append((j, sample))
        self.set_h5py_dir(len(tuples))
        self._check_h5py_dir_is_new()
        self.save_compression_settings()  # Save settings before creating data
        self.save_sample_metadata(tuples)
        self.save_latlon_distribution(tuples)
        if not create_files:
            return
        logger.info("Attempting to create H5 files may take some time...")
        self.create_h5_dataset(tuples)

    def _check_h5py_dir_is_new(self) -> None:
        """Refuse to write into an h5 folder that already holds a build.

        The files this checks are the ones a build writes first, so they also catch a
        build that stopped partway. Listing the folder would be slow for a large one.
        """
        assert self.h5py_dir is not None
        if self.overwrite:
            return
        existing = [
            name
            for name in (
                self.compression_settings_fname,
                self.sample_metadata_fname,
                self.latlon_distribution_fname,
                self.sample_file_pattern.format(index=0),
            )
            if (self.h5py_dir / name).exists()
        ]
        if existing:
            raise FileExistsError(
                f"{self.h5py_dir} already holds a build ({', '.join(existing)}). Runs may "
                "be reading it, so it is not rewritten. Choose another output_root, or "
                "set overwrite=True if nothing uses it."
            )

    def _processed_shard_path(self, shard_index: int) -> UPath:
        assert self.work_dir is not None
        return self.work_dir / f"processed_{shard_index}_of_{self.num_shards}.pkl"

    @property
    def _filtered_samples_path(self) -> UPath:
        assert self.work_dir is not None
        return self.work_dir / "filtered_samples.pkl"

    @staticmethod
    def _dump_pickle(obj: Any, path: UPath) -> None:
        """Pickle obj to path atomically, so jobs polling for path never see a partial file."""
        tmp_path = path.parent / f"{path.name}.tmp"
        with tmp_path.open("wb") as f:
            pickle.dump(obj, f)
        tmp_path.rename(path)

    @staticmethod
    def _sample_key(sample: SampleInformation) -> str:
        """Identifies a sample across jobs (its grid tile and time span)."""
        return repr((sample.grid_tile, sample.time_span))

    @classmethod
    def _sample_list_fingerprint(cls, samples: list[SampleInformation]) -> str:
        """Hash of the sample order, to check every shard split the same list."""
        digest = hashlib.sha256()
        for sample in samples:
            digest.update(cls._sample_key(sample).encode())
        return digest.hexdigest()

    def _build_signature(self) -> dict[str, Any]:
        """The settings a staged build's pickles depend on, besides the tiles themselves.

        Processed samples hold the paths of the tiles they were loaded from, so pickles
        are only merged (prepare), written (write) or reused (reuse_processed_dir) by a
        build with the same signature.
        """
        return {
            "tile_path": str(self.tile_path),
            "modality_tile_paths": {
                modality.name: str(path)
                for modality, path in sorted(
                    self.modality_tile_paths.items(), key=lambda item: item[0].name
                )
            },
            "supported_modalities": sorted(m.name for m in self.supported_modalities),
            # Processing removes S1 from a sample when it is required and a subtile
            # keeps no timestep, so processed samples depend on the required modalities.
            "required_modalities": sorted(m.name for m in self.required_modalities),
            "num_subtiles": self.num_subtiles,
            # What processing records on a sample (e.g. dropped_timesteps) depends on
            # the code version, not only on the settings above.
            "processing_version": PROCESSING_VERSION,
        }

    def _check_signature(self, pickled: dict[str, Any], path: UPath) -> None:
        """Raise if a pickle this build reads was made by a build with other settings."""
        if pickled.get("signature") != self._build_signature():
            raise ValueError(
                f"{path} was made by a build with other settings "
                f"({pickled.get('signature')}) than this one "
                f"({self._build_signature()}); rerun the earlier stages"
            )

    @staticmethod
    def _sample_sources(sample: SampleInformation) -> tuple:
        """What a sample was parsed from: each modality's tile files and images.

        A processed sample is only reused for a parsed sample with the same sources, so
        tiles added or changed under the same tile_path since are not missed.
        """
        return tuple(
            sorted(
                (
                    modality.name,
                    tuple(sorted(str(path) for path in tile.band_sets.values())),
                    tuple(
                        (image.start_time.isoformat(), image.end_time.isoformat())
                        for image in tile.images
                    ),
                    tile.center_time.isoformat(),
                )
                for modality, tile in sample.modalities.items()
            )
        )

    def _load_reusable_processed_samples(
        self,
    ) -> dict[str, tuple[tuple | None, SampleInformation]]:
        """(sources, processed sample) from reuse_processed_dir's pickles, by sample key."""
        reusable: dict[str, tuple[tuple | None, SampleInformation]] = {}
        if self.reuse_processed_dir is None:
            return reusable
        for path in sorted(self.reuse_processed_dir.glob("processed_*_of_*.pkl")):
            with path.open("rb") as f:
                shard = pickle.load(f)  # nosec B301
            if shard.get("signature") != self._build_signature():
                logger.warning(
                    f"Not reusing {path}: made by a build with other settings "
                    f"({shard.get('signature')})"
                )
                continue
            sources = shard.get("sources") or [None] * len(shard["samples"])
            for source, sample in zip(sources, shard["samples"]):
                reusable[self._sample_key(sample)] = (source, sample)
        logger.info(f"Found {len(reusable)} processed samples to reuse")
        return reusable

    def run(self) -> None:
        """Run the conversion (or this job's stage of it, see ConvertToH5pyConfig.stage)."""
        if self.stage == "all":
            samples = self.get_and_filter_samples()
            self.prepare_h5_dataset(samples)
        elif self.stage == "process":
            samples = self._get_samples()
            shard_samples = samples[self.shard_index :: self.num_shards]
            reusable = self._load_reusable_processed_samples()
            keys = [self._sample_key(sample) for sample in shard_samples]
            # Before processing, which removes bad modalities from the samples.
            sources = [self._sample_sources(sample) for sample in shard_samples]
            reuse = {
                key
                for key, source in zip(keys, sources)
                if key in reusable and reusable[key][0] == source
            }
            todo = [
                sample for sample, key in zip(shard_samples, keys) if key not in reuse
            ]
            logger.info(
                f"Processing {len(todo)} of {len(shard_samples)} shard samples "
                f"(reusing {len(reuse)})"
            )
            newly_processed = {
                self._sample_key(sample): sample
                for sample in self._process_samples(todo)
            }
            processed = [
                reusable[key][1] if key in reuse else newly_processed[key]
                for key in keys
            ]
            assert self.work_dir is not None
            self.work_dir.mkdir(parents=True, exist_ok=True)
            self._dump_pickle(
                {
                    "num_samples": len(samples),
                    "fingerprint": self._sample_list_fingerprint(samples),
                    "signature": self._build_signature(),
                    "sources": sources,
                    "samples": processed,
                },
                self._processed_shard_path(self.shard_index),
            )
        elif self.stage == "prepare":
            # A filtered_samples.pkl left by an earlier prepare must not drive write jobs
            # if this one fails, e.g. because the overwrite guard refuses.
            if self._filtered_samples_path.exists():
                self._filtered_samples_path.unlink()
            shards = []
            for shard_index in range(self.num_shards):
                path = self._processed_shard_path(shard_index)
                with path.open("rb") as f:
                    shard = pickle.load(f)  # nosec B301
                self._check_signature(shard, path)
                shards.append(shard)
            if len({(s["num_samples"], s["fingerprint"]) for s in shards}) != 1:
                raise ValueError("process shards saw different sample lists")
            merged: list[SampleInformation | None] = [None] * shards[0]["num_samples"]
            for shard_index, shard in enumerate(shards):
                merged[shard_index :: self.num_shards] = shard["samples"]
            assert all(sample is not None for sample in merged)
            filtered = self._filter_processed_samples(merged)  # type: ignore[arg-type]
            self.prepare_h5_dataset(filtered, create_files=False)
            # The write stage only writes into the folder this prepare made: it checks
            # that the folder holds the token stored with these samples.
            assert self.h5py_dir is not None
            build_token = uuid.uuid4().hex
            (self.h5py_dir / self.build_token_fname).write_text(build_token)
            self._dump_pickle(
                {
                    "signature": self._build_signature(),
                    "build_token": build_token,
                    "samples": filtered,
                },
                self._filtered_samples_path,
            )
        else:  # write
            with self._filtered_samples_path.open("rb") as f:
                prepared = pickle.load(f)  # nosec B301
            self._check_signature(prepared, self._filtered_samples_path)
            filtered = prepared["samples"]
            self.set_h5py_dir(len(filtered) * self.num_subtiles)
            assert self.h5py_dir is not None
            token_path = self.h5py_dir / self.build_token_fname
            if not token_path.exists():
                raise FileNotFoundError(
                    f"{self.h5py_dir} was not made by a prepare stage: run prepare with "
                    "the same work_dir and output_root before the write stage"
                )
            if token_path.read_text() != prepared["build_token"]:
                raise ValueError(
                    f"{self.h5py_dir} was prepared by another build than "
                    f"{self._filtered_samples_path}; not writing into it"
                )
            # Each write job takes its compression and chunking from its own settings,
            # so check them against what prepare recorded for the folder.
            with (self.h5py_dir / self.compression_settings_fname).open() as f:
                prepared_settings = json.load(f)
            if prepared_settings != self._compression_settings():
                raise ValueError(
                    f"{self.h5py_dir} was prepared with {prepared_settings}, but this "
                    f"write job would write {self._compression_settings()}: give every "
                    "stage the same compression and chunk settings"
                )
            self._create_h5_files(
                [
                    (position * self.num_subtiles, sample)
                    for position, sample in enumerate(filtered)
                    if position % self.num_shards == self.shard_index
                ]
            )
