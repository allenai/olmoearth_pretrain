"""Dataset module for OlmoEarth Pretrain."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import shutil
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import h5py

# hdf5 plugin is needed to decompress the data for certain compression types
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd
from olmo_core.data.utils import get_rng
from torch.utils.data import Dataset
from upath import UPath

from olmoearth_pretrain._compat import (
    deprecated_class_alias as _deprecated_class_alias,
)
from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import (
    MAX_SEQUENCE_LENGTH,
    MISSING_VALUE,
    WORLDCOVER_CLASSES,
    Modality,
    ModalitySpec,
)
from olmoearth_pretrain.data.normalize import Normalizer, Strategy
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5py
from olmoearth_pretrain.datatypes import (
    OlmoEarthSample,
)
from olmoearth_pretrain.nn.tokenization import TokenizationConfig
from olmoearth_pretrain.types import ArrayTensor

logger = logging.getLogger(__name__)


# =============================================================================
# Subsetting Functions
# =============================================================================


def compute_bandset_rates(
    modalities: list[str],
    tokenization_config: TokenizationConfig | None = None,
    exclude_modalities: frozenset[str] = frozenset(),
) -> tuple[int, int, int, int]:
    """Per-instance token rates for a fixed modality list (no concrete sample).

    Returns ``(spacetime_bandsets, space_only_bandsets, static_bandsets,
    time_only_bandsets)``. The token count for a shape ``(h_w_p, t)`` is::

        space_only_bandsets * h_w_p**2 + static_bandsets                  # fixed
        + t * (spacetime_bandsets * h_w_p**2 + time_only_bandsets)        # per-t

    Mirrors the accounting in :func:`_get_max_t_within_token_budget` but over a
    modality list, so the dataloader can invert the budget (max_t given hw_p and
    max_hw_p given t) before a sample is in hand. ``exclude_modalities`` are
    dropped from the accounting (e.g. decode-only map targets never encoded).
    """
    st_bs = so_bs = static_bs = time_bs = 0
    for attribute in modalities:
        if attribute in ("timestamps", "latlon") or attribute in exclude_modalities:
            continue
        modality_spec = Modality.get(attribute)
        num_band_sets = (
            tokenization_config.get_num_bandsets(attribute)
            if tokenization_config is not None
            else modality_spec.num_band_sets
        )
        if modality_spec.max_present_timesteps is not None:
            # Sparse in time: charged as a fixed number of timesteps.
            so_bs += num_band_sets * modality_spec.max_present_timesteps
        elif modality_spec.is_spacetime_varying:
            st_bs += num_band_sets
        elif modality_spec.is_space_only_varying:
            so_bs += num_band_sets
        elif modality_spec.is_time_only_varying:
            time_bs += num_band_sets
        elif modality_spec.is_static_in_space_and_time:
            static_bs += num_band_sets
    return st_bs, so_bs, static_bs, time_bs


def _get_max_t_within_token_budget(
    sample: OlmoEarthSample,
    h_w_p: int,
    max_tokens_per_instance: int,
    tokenization_config: TokenizationConfig | None = None,
    exclude_modalities: frozenset[str] = frozenset(),
    extra_modalities: tuple[str, ...] = (),
) -> int:
    """Find max t possible when subsetting.

    Given a sampled h_w_p (the number of tokens along the h and w dimensions)
    return the maximum t allowed within the max_tokens budget so that the
    patchified OlmoEarthSample will have fewer than max_tokens tokens.

    ``exclude_modalities`` are not counted against the budget. This is used to
    keep decode-only map modalities (which are never encoded) from consuming the
    encoder token budget. ``extra_modalities`` are counted although they are not in
    the sample (fixed-input modalities, which are added after subsetting).

    This function assumes we apply (H, W, T=1 patchifying)
    """
    from math import floor

    used_tokens = 0
    time_multiply_tokens = 0
    for attribute in [*sample.as_dict().keys(), *extra_modalities]:
        if attribute in ("timestamps", "latlon"):
            continue
        if attribute in exclude_modalities:
            continue
        modality_spec = Modality.get(attribute)
        num_band_sets = (
            tokenization_config.get_num_bandsets(attribute)
            if tokenization_config is not None
            else modality_spec.num_band_sets
        )
        if modality_spec.max_present_timesteps is not None:
            # Same accounting as compute_bandset_rates.
            used_tokens += (
                (h_w_p**2) * num_band_sets * modality_spec.max_present_timesteps
            )
        elif modality_spec.is_spacetime_varying:
            time_multiply_tokens += (h_w_p**2) * num_band_sets
        elif modality_spec.is_space_only_varying:
            used_tokens += (h_w_p**2) * num_band_sets
        elif modality_spec.is_time_only_varying:
            time_multiply_tokens += num_band_sets
        elif modality_spec.is_static_in_space_and_time:
            used_tokens += num_band_sets
    if time_multiply_tokens == 0:
        return 1
    remaining_tokens = max_tokens_per_instance - used_tokens
    max_t_within_budget = remaining_tokens / time_multiply_tokens
    if max_t_within_budget < 1:
        raise ValueError(
            f"patch_size too small for this sample and budget, h_w_p: {h_w_p}, max_tokens: {max_tokens_per_instance}"
        )

    return min(floor(max_t_within_budget), sample.time)


def get_valid_start_ts(
    missing_timesteps: dict[str, Any], max_t: int, current_length: int
) -> list[int]:
    """Get valid starting timesteps."""
    if current_length > max_t:
        if not missing_timesteps:
            valid_start_ts = list(range(current_length - max_t + 1))
        else:
            start_ts = set()
            for modality in missing_timesteps:
                valid_timesteps = np.flatnonzero(missing_timesteps[modality])
                valid_timesteps = valid_timesteps[
                    valid_timesteps + max_t <= current_length
                ]
                start_ts.update(valid_timesteps)
            valid_start_ts = list(start_ts)
    else:
        valid_start_ts = [0]
    if len(valid_start_ts) == 0:
        logger.warning(
            f"No valid start timesteps found for {missing_timesteps} with max_t {max_t} and current_length {current_length}"
        )
        raise ValueError(
            f"No valid start timesteps found for {missing_timesteps} with max_t {max_t} and current_length {current_length}"
        )
    return sorted(valid_start_ts)


def subset_sample_default(
    sample: OlmoEarthSample,
    patch_size: int,
    max_tokens_per_instance: int | None,
    sampled_hw_p: int,
    current_length: int,
    missing_timesteps_masks: dict[str, Any] | None = None,
    tokenization_config: TokenizationConfig | None = None,
    target_t: int | None = None,
    budget_exclude_modalities: frozenset[str] = frozenset(),
    extra_budget_modalities: tuple[str, ...] = (),
    prefer_timesteps: np.ndarray | None = None,
    crop_out: dict[str, int] | None = None,
) -> OlmoEarthSample:
    """Subset a OlmoEarthSample using default rectangular cropping.

    Args:
        sample: The sample to subset.
        patch_size: The patch size being applied to this sample.
        max_tokens_per_instance: The token budget when subsetting. This is used
            to determine the maximum number of timesteps possible for a given
            height and width. If None, this operation is a no-op.
        sampled_hw_p: The number of tokens in the height and width dimensions.
        current_length: The current maximum sequence length of the sample.
        missing_timesteps_masks: A dictionary of missing timesteps masks.
        tokenization_config: Optional tokenization config for custom band groupings.
        target_t: Optional requested number of timesteps. The number of timesteps
            used is ``min(target_t, budget_max_t)`` so the budget is always a hard
            cap even when the caller requests more. If None, the budget max is used
            (the historical behaviour).
        budget_exclude_modalities: Modalities not counted against the token budget
            (e.g. decode-only maps that are never encoded).
        extra_budget_modalities: Modalities not in the sample that still count
            against the token budget (fixed-input modalities added after cropping).
        prefer_timesteps: Optional boolean mask over the sample's timesteps. If any
            valid time window contains one of these timesteps, the window is drawn
            among those (used so sparse modalities such as highres stay in the crop).
        crop_out: If given, filled with the crop (start_h, start_w, sampled_hw,
            start_t, num_t) so callers can crop data kept outside the sample.

    Returns:
        A subsetted OlmoEarthSample with rectangular cropping applied.
    """
    if max_tokens_per_instance is None:
        if extra_budget_modalities:
            raise ValueError("fixed-input modalities need a token budget")
        return sample
    if missing_timesteps_masks is None:
        missing_timesteps_masks = {}

    max_t = _get_max_t_within_token_budget(
        sample,
        sampled_hw_p,
        max_tokens_per_instance,
        tokenization_config,
        exclude_modalities=budget_exclude_modalities,
        extra_modalities=extra_budget_modalities,
    )
    if target_t is not None:
        max_t = min(max_t, target_t)
    valid_start_ts = get_valid_start_ts(missing_timesteps_masks, max_t, current_length)
    if prefer_timesteps is not None and prefer_timesteps.any():
        preferred = [t for t in valid_start_ts if prefer_timesteps[t : t + max_t].any()]
        if preferred:
            valid_start_ts = preferred
    start_t = np.random.choice(valid_start_ts)
    new_data_dict: dict[str, ArrayTensor] = {}

    sampled_hw = sampled_hw_p * patch_size
    start_h = np.random.choice(sample.height - sampled_hw + 1)
    start_w = np.random.choice(sample.width - sampled_hw + 1)
    if crop_out is not None:
        crop_out.update(
            start_h=int(start_h),
            start_w=int(start_w),
            sampled_hw=int(sampled_hw),
            start_t=int(start_t),
            num_t=int(min(max_t, sample.time - start_t)),
        )

    for attribute, modality in sample.as_dict().items():
        assert modality is not None
        if attribute == "timestamps":
            new_data_dict[attribute] = modality[start_t : start_t + max_t]
            continue
        if attribute == "latlon":
            new_data_dict[attribute] = modality
            continue
        modality_spec = Modality.get(attribute)
        if modality_spec.is_spacetime_varying:
            new_data_dict[attribute] = modality[
                start_h * modality_spec.image_tile_size_factor : (start_h + sampled_hw)
                * modality_spec.image_tile_size_factor,
                start_w * modality_spec.image_tile_size_factor : (start_w + sampled_hw)
                * modality_spec.image_tile_size_factor,
                start_t : start_t + max_t,
            ]
        elif modality_spec.is_space_only_varying:
            new_data_dict[attribute] = modality[
                start_h * modality_spec.image_tile_size_factor : (start_h + sampled_hw)
                * modality_spec.image_tile_size_factor,
                start_w * modality_spec.image_tile_size_factor : (start_w + sampled_hw)
                * modality_spec.image_tile_size_factor,
            ]
        elif modality_spec.is_time_only_varying:
            new_data_dict[attribute] = modality[start_t : start_t + max_t]
        elif modality_spec.is_static_in_space_and_time:
            new_data_dict[attribute] = modality

    return OlmoEarthSample(**new_data_dict)


def subset_sample_cutmix(
    sample: OlmoEarthSample,
    patch_size: int,
    max_tokens_per_instance: int | None,
    sampled_hw_p: int,
    current_length: int,
    missing_timesteps_masks: dict[str, Any] | None = None,
    tokenization_config: TokenizationConfig | None = None,
    target_t: int | None = None,
    budget_exclude_modalities: frozenset[str] = frozenset(),
) -> OlmoEarthSample:
    """Subset a OlmoEarthSample using CutMix patch sampling.

    Args:
        sample: The sample to subset.
        patch_size: The patch size being applied to this sample.
        max_tokens_per_instance: The token budget when subsetting. This is used
            to determine the maximum number of timesteps possible for a given
            height and width. If None, this operation is a no-op.
        sampled_hw_p: The number of tokens in the height and width dimensions.
        current_length: The current maximum sequence length of the sample.
        missing_timesteps_masks: A dictionary of missing timesteps masks.
        tokenization_config: Optional tokenization config for custom band groupings.
        target_t: Optional requested number of timesteps. The number used is
            ``min(target_t, budget_max_t)`` so the budget is always a hard cap. If
            None, the budget max is used (the historical behaviour).
        budget_exclude_modalities: Modalities not counted against the token budget
            (e.g. decode-only maps that are never encoded).

    Returns:
        A subsetted OlmoEarthSample with CutMix patch sampling applied.
    """
    if max_tokens_per_instance is None:
        return sample
    if missing_timesteps_masks is None:
        missing_timesteps_masks = {}

    max_t = _get_max_t_within_token_budget(
        sample,
        sampled_hw_p,
        max_tokens_per_instance,
        tokenization_config,
        exclude_modalities=budget_exclude_modalities,
    )
    if target_t is not None:
        max_t = min(max_t, target_t)
    valid_start_ts = get_valid_start_ts(missing_timesteps_masks, max_t, current_length)
    start_t = np.random.choice(valid_start_ts)
    new_data_dict: dict[str, ArrayTensor] = {}

    height_p, width_p = sample.height // patch_size, sample.width // patch_size
    h_p_indices = np.random.choice(height_p, size=sampled_hw_p, replace=False)
    w_p_indices = np.random.choice(width_p, size=sampled_hw_p, replace=False)
    h_indices = [
        i
        for h_p in h_p_indices
        for i in range(h_p * patch_size, (h_p + 1) * patch_size)
    ]
    w_indices = [
        i
        for w_p in w_p_indices
        for i in range(w_p * patch_size, (w_p + 1) * patch_size)
    ]
    hh, ww = np.meshgrid(h_indices, w_indices, indexing="ij")

    for attribute, modality in sample.as_dict().items():
        assert modality is not None
        if attribute == "timestamps":
            new_data_dict[attribute] = modality[start_t : start_t + max_t]
            continue
        if attribute == "latlon":
            new_data_dict[attribute] = modality
            continue
        modality_spec = Modality.get(attribute)
        if modality_spec.is_spacetime_varying:
            new_data_dict[attribute] = modality[
                hh * modality_spec.image_tile_size_factor,
                ww * modality_spec.image_tile_size_factor,
                start_t : start_t + max_t,
            ]
        elif modality_spec.is_space_only_varying:
            new_data_dict[attribute] = modality[
                hh * modality_spec.image_tile_size_factor,
                ww * modality_spec.image_tile_size_factor,
            ]
        elif modality_spec.is_time_only_varying:
            new_data_dict[attribute] = modality[start_t : start_t + max_t]
        elif modality_spec.is_static_in_space_and_time:
            new_data_dict[attribute] = modality

    return OlmoEarthSample(**new_data_dict)


def resample_to_token_pixels(image: np.ndarray, out_size: int) -> np.ndarray:
    """Resample an [H, W, C] image to [out_size, out_size, C] float32.

    Area averaging when shrinking (patch sizes above 2 for highres), bilinear
    interpolation when enlarging (patch size 1), a plain copy at equal size.
    """
    import torch
    import torch.nn.functional as F

    if image.shape[0] == out_size and image.shape[1] == out_size:
        return image.astype(np.float32)
    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
    x = x.permute(2, 0, 1).unsqueeze(0)
    if out_size < image.shape[0]:
        x = F.interpolate(x, size=(out_size, out_size), mode="area")
    else:
        x = F.interpolate(
            x, size=(out_size, out_size), mode="bilinear", align_corners=False
        )
    return x[0].permute(1, 2, 0).numpy()


def one_hot_worldcover(raw: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """One-hot encode raw ESA WorldCover class codes.

    The worldcover modality is stored on disk as a single band holding one class code per
    pixel. The derived worldcover_onehot modality expands that band into one channel per
    class in WORLDCOVER_CLASSES order.

    Args:
        raw: array of class codes with the band axis as the last dim of size 1,
            e.g. [H, W, 1, 1]. MISSING_VALUE marks missing pixels.
        dtype: the dtype of the output array.

    Returns:
        Array with the trailing band axis expanded to len(WORLDCOVER_CLASSES). Missing
        pixels are MISSING_VALUE across all channels (so the existing missing-value
        handling continues to work); codes not in WORLDCOVER_CLASSES map to all-zero.
    """
    # Drop the single-band axis: [H, W, 1, 1] -> [H, W, 1].
    codes = raw[..., 0]
    missing = codes == MISSING_VALUE
    onehot = np.zeros((*codes.shape, len(WORLDCOVER_CLASSES)), dtype=dtype)
    for idx, code in enumerate(WORLDCOVER_CLASSES):
        onehot[..., idx] = codes == code
    # Preserve missingness so it is recognised by the missing mask downstream.
    onehot[missing] = MISSING_VALUE
    return onehot


class _LocalFileCache:
    """Lazily mirror source files (e.g. H5 samples on WEKA) onto a local directory.

    The first time a file is requested it is copied into ``cache_dir`` and the local
    copy is returned; later requests return the local copy directly. The cache is
    shared by all processes on a node only through the filesystem: every copy goes to
    a uniquely named temp file in the destination directory and is then moved into
    place with ``os.replace``, so concurrent dataloader workers or ranks racing on the
    same file are safe (the last writer wins, and every candidate is complete).

    Caching is best effort. When free space on the cache disk would drop below
    ``min_free_gb``, or a copy fails for any reason, the source path is returned so
    the caller reads it directly. Failures are logged at most once per
    ``warning_interval_s`` per process.

    Per-process state (counters, the cached free-space reading) is reset whenever the
    object is used in a new process, so it works with forked or spawned dataloader
    workers.
    """

    # Read the source in large chunks; H5 samples are a few MB each.
    COPY_BUFSIZE = 8 * 1024 * 1024

    def __init__(
        self,
        cache_dir: str | os.PathLike,
        min_free_gb: float = 200.0,
        disk_check_interval_s: float = 5.0,
        warning_interval_s: float = 60.0,
        stats_log_every: int = 10_000,
    ) -> None:
        """Create the cache.

        Args:
            cache_dir: local directory to store cached copies in. Created lazily.
            min_free_gb: skip caching when free space on the cache disk would drop
                below this many GiB.
            disk_check_interval_s: re-read free space (statvfs) at most this often
                per process; in between, bytes copied by this process are subtracted
                from the last reading.
            warning_interval_s: minimum seconds between copy-failure / disk-full
                warnings per process.
            stats_log_every: log hit/miss counters every this many requests per
                process (0 disables).
        """
        cache_dir = os.fspath(cache_dir)
        if "://" in cache_dir:
            raise ValueError(
                f"local cache dir must be a local filesystem path, got {cache_dir}"
            )
        self.cache_dir = cache_dir
        self.min_free_bytes = int(min_free_gb * 1024**3)
        self.disk_check_interval_s = disk_check_interval_s
        self.warning_interval_s = warning_interval_s
        self.stats_log_every = stats_log_every
        # None means "per-process state not initialized in this process yet".
        self._pid: int | None = None

    def _init_process_state(self) -> None:
        """Reset per-process state and log that caching is enabled."""
        self._pid = os.getpid()
        self.hits = 0
        self.misses = 0
        self.skipped_full = 0
        self.failures = 0
        self._free_bytes: int | None = None
        self._last_disk_check = -math.inf
        self._bytes_since_check = 0
        self._max_file_size = 0
        self._last_warning_time = -math.inf
        self._suppressed_warnings = 0
        self._made_dirs: set[str] = set()
        free_gb: float | str
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            free_gb = shutil.disk_usage(self.cache_dir).free / 1024**3
        except Exception as e:
            free_gb = f"unknown ({e!r})"
        if isinstance(free_gb, float):
            free_gb = f"{free_gb:.1f}"
        logger.info(
            f"Local H5 cache enabled (pid {self._pid}): dir={self.cache_dir}, "
            f"free={free_gb} GiB, reserve={self.min_free_bytes / 1024**3:.1f} GiB"
        )

    def _ensure_process_state(self) -> None:
        if self._pid != os.getpid():
            self._init_process_state()

    def local_path_for(self, source: UPath) -> str:
        """Return the local cache path for a source file.

        The path is ``cache_dir/<16-hex sha1 of the source directory>/<file name>``,
        so files with the same name from different source directories never collide.
        """
        parent = str(source.parent)
        digest = hashlib.sha1(parent.encode("utf-8")).hexdigest()[:16]
        return os.path.join(self.cache_dir, digest, source.name)

    def _warn(self, msg: str) -> None:
        """Log a warning at most once per ``warning_interval_s`` in this process."""
        now = time.monotonic()
        if now - self._last_warning_time < self.warning_interval_s:
            self._suppressed_warnings += 1
            return
        suffix = ""
        if self._suppressed_warnings:
            suffix = f" ({self._suppressed_warnings} similar warnings suppressed)"
        logger.warning(f"Local H5 cache (pid {os.getpid()}): {msg}{suffix}")
        self._last_warning_time = now
        self._suppressed_warnings = 0

    def _has_room(self) -> bool:
        """Whether one more file fits on the cache disk without breaking the reserve."""
        now = time.monotonic()
        if (
            self._free_bytes is None
            or now - self._last_disk_check >= self.disk_check_interval_s
        ):
            self._free_bytes = shutil.disk_usage(self.cache_dir).free
            self._last_disk_check = now
            self._bytes_since_check = 0
        estimated_free = self._free_bytes - self._bytes_since_check
        return estimated_free - self._max_file_size >= self.min_free_bytes

    def _maybe_log_stats(self) -> None:
        total = self.hits + self.misses + self.skipped_full + self.failures
        if self.stats_log_every > 0 and total % self.stats_log_every == 0:
            logger.info(
                f"Local H5 cache (pid {os.getpid()}): {total} reads, "
                f"hits={self.hits} misses={self.misses} "
                f"skipped_disk_full={self.skipped_full} failures={self.failures}"
            )

    def _copy(self, source: UPath, local_path: str) -> bool:
        """Copy ``source`` to ``local_path`` atomically. Returns True on success."""
        local_dir = os.path.dirname(local_path)
        tmp_path = f"{local_path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
        try:
            if local_dir not in self._made_dirs:
                os.makedirs(local_dir, exist_ok=True)
                self._made_dirs.add(local_dir)
            if not self._has_room():
                self.skipped_full += 1
                self._warn(
                    f"free space on {self.cache_dir} is below the "
                    f"{self.min_free_bytes / 1024**3:.1f} GiB reserve; "
                    "reading from the source without caching"
                )
                return False
            with source.open("rb") as src, open(tmp_path, "wb") as dst:
                shutil.copyfileobj(src, dst, self.COPY_BUFSIZE)
                size = dst.tell()
            os.replace(tmp_path, local_path)
        except Exception as e:
            self.failures += 1
            self._warn(
                f"failed to cache {source} to {local_path} ({e!r}); "
                "reading from the source"
            )
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            return False
        self.misses += 1
        self._bytes_since_check += size
        self._max_file_size = max(self._max_file_size, size)
        return True

    def get(
        self,
        source: UPath,
        on_source_read: Callable[[], None] | None = None,
    ) -> tuple[UPath, bool]:
        """Return the path to read ``source`` from, caching it locally on a miss.

        Args:
            source: the source file.
            on_source_read: called once right before the source is read (on a miss
                or a fallback), e.g. to apply read throttling. Not called on a hit.

        Returns:
            ``(path, is_local_copy)``: the local cached copy and True on a hit or a
            successful copy, otherwise the original ``source`` and False.
        """
        self._ensure_process_state()
        local_path = self.local_path_for(source)
        if os.path.exists(local_path):
            self.hits += 1
            self._maybe_log_stats()
            return UPath(local_path), True
        if on_source_read is not None:
            on_source_read()
        copied = self._copy(source, local_path)
        self._maybe_log_stats()
        if copied:
            return UPath(local_path), True
        return source, False

    def invalidate(self, source: UPath) -> None:
        """Remove the cached copy of ``source`` (e.g. if it turned out unreadable)."""
        try:
            os.remove(self.local_path_for(source))
        except OSError:
            pass


class GetItemArgs(NamedTuple):
    """Arguments for the __getitem__ method of the OlmoEarthDataset."""

    idx: int
    patch_size: int
    sampled_hw_p: int
    token_budget: int | None = None
    tokenization_config: TokenizationConfig | None = None
    target_t: int | None = None
    budget_exclude_modalities: frozenset[str] = frozenset()
    # Keep at most this many of the sample's budgeted (not budget-excluded) modalities,
    # a uniform random subset; the rest are dropped as if absent. None keeps all.
    num_kept_modalities: int | None = None
    # Fixed-input (token_pixels) modalities get fine_factor x fine_factor tokens per
    # base token.
    fine_factor: int = 1


# TODO should training modalities be str or modality_spec
class OlmoEarthDataset(Dataset):
    """OlmoEarth Pretrain dataset."""

    def __init__(
        self,
        h5py_dir: UPath,
        training_modalities: list[str],
        dtype: np.dtype,
        max_sequence_length: int = MAX_SEQUENCE_LENGTH,
        normalize: bool = True,
        cache_dir: UPath | None = None,
        samples_per_sec: float | None = None,
        dataset_percentage: float = 1.0,
        seed: int = 0,
        apply_cutmix: bool = False,
        filter_idx_file: str | None = None,
        tile_size: int | None = None,
        absent_modalities: list[str] | None = None,
        patch_sizes: list[int] | None = None,
        sampling_group: str | None = None,
        local_cache_dir: str | os.PathLike | None = None,
        local_cache_min_free_gb: float = 200.0,
    ):
        """Initialize the dataset.

        To use an already created h5py directory, set h5py_dir to the path of the h5py directory.
        To use a raw tile directory, set tile_path to the path of the tile directory, this will create the h5py files in a prepare step before training.
        Warning from OLMo-core:
            In distributed settings, be sure that the :data:`work_dir` is shared among all local ranks
            and :data:`fs_local_rank` is set accordingly. Once those fields are set you should then call
            :meth:`prepare()` in the main process before doing anything else.

        Args:
            h5py_dir: The path to the h5py directory containing preprocessed data.
            training_modalities: The modalities to use for training.
            dtype: The dtype of the data.
            max_sequence_length: The maximum sequence length that we pad all time dimensions to.
            normalize: If True, apply normalization to the data, if False, do not apply
                normalization.
            cache_dir: optional local directory to cache the H5 files.
            samples_per_sec: throttle to reading this many samples per second. This
                throttling only applies when reading from the h5py_dir, not the
                cache_dir (if set).
            dataset_percentage: The percentage of the dataset to use.
            seed: For selecting the dataset percentage.
            apply_cutmix: Whether or not to apply CutMix augmentation during subsetting.
            filter_idx_file: If not None, filters indices by the values in this numpy array
            tile_size: Spatial extent of this dataset's samples in base-resolution
                pixels. When set it overrides the data loader's tile_size for batches
                drawn from this dataset (see OlmoEarthDataLoader batch_per_sub_dataset).
            absent_modalities: Training modalities this dataset never has. They are
                left out of its samples (instead of being filled with missing values)
                and out of its token budget, so batches mixing datasets with different
                absent_modalities are not allowed.
            patch_sizes: If set, batches drawn from this dataset sample their patch size
                from this list instead of the data loader's (needs the loader's
                batch_per_sub_dataset).
            sampling_group: Name of this dataset's group for the data loader's
                sampling_group_fractions (batch shares per group).
            local_cache_dir: optional directory on node-local disk (e.g. NVMe). When
                set, each sample H5 file is copied there the first time it is read and
                later reads use the local copy (see _LocalFileCache). Best effort: on
                low disk space or copy errors, the source is read directly. Cannot be
                combined with cache_dir.
            local_cache_min_free_gb: stop adding files to local_cache_dir when its
                disk's free space would drop below this many GiB.

        Returns:
            None
        """
        self.h5py_dir = h5py_dir
        if not self.h5py_dir.exists():
            raise FileNotFoundError(f"H5PY directory does not exist: {self.h5py_dir}")
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        if local_cache_dir is not None and cache_dir is not None:
            raise ValueError("cache_dir and local_cache_dir cannot both be set")
        self._local_cache: _LocalFileCache | None = None
        if local_cache_dir is not None:
            self._local_cache = _LocalFileCache(
                local_cache_dir, min_free_gb=local_cache_min_free_gb
            )

        self.training_modalities = training_modalities

        self.dtype = dtype
        self.normalize = normalize
        self.dataset_percentage = dataset_percentage
        self.seed = seed
        if self.normalize:
            self.normalizer_predefined = Normalizer(Strategy.PREDEFINED)
            self.normalizer_computed = Normalizer(Strategy.COMPUTED)
        self.max_sequence_length = max_sequence_length

        if samples_per_sec is None:
            self.sec_per_sample = None
        else:
            self.sec_per_sample = 1 / samples_per_sec
        self.last_read_time = time.time()

        self.sample_indices: np.ndarray | None = None
        self.latlon_distribution: np.ndarray | None = None
        self.apply_cutmix = apply_cutmix
        self.filter_idx_file = filter_idx_file
        if filter_idx_file is not None:
            self.indices_to_filter: np.ndarray | None = np.load(filter_idx_file)
            assert isinstance(self.indices_to_filter, np.ndarray), (
                f"Expected filter_idx_file to point to a np.ndarray, got {type(self.indices_to_filter)} instead."
            )
        else:
            self.indices_to_filter = None
        self.tile_size = tile_size
        self.absent_modalities = list(absent_modalities or [])
        self.patch_sizes = list(patch_sizes) if patch_sizes is not None else None
        self.sampling_group = sampling_group
        unknown = set(self.absent_modalities) - set(training_modalities)
        if unknown:
            raise ValueError(f"absent_modalities {unknown} are not training modalities")
        # Fixed-input modalities (token_pixels) are cropped and resampled after the
        # rest of the sample is subset, so they are never expanded at full resolution.
        self.token_pixel_modalities = [
            m
            for m in training_modalities
            if Modality.get(m).token_pixels is not None
            and m not in self.absent_modalities
        ]

    @property
    def fingerprint_version(self) -> str:
        """The version of the fingerprint."""
        return "v0.1"

    @property
    def fingerprint(self) -> str:
        """Can be used to identify/compare a dataset."""
        if not self.is_dataset_prepared:
            raise RuntimeError("Dataset must be prepared before creating a fingerprint")
        sha256_hash = hashlib.sha256()
        # Parse from the h5py_dir
        supported_modalities_folder = self.h5py_dir.parent.name
        supported_modalities = supported_modalities_folder.split("_")
        # join back sentinel_l2a and openstreetmap_raster if applicable
        if "l2a" in supported_modalities:
            supported_modalities.remove("l2a")
            supported_modalities.remove("sentinel2")
            supported_modalities.append("sentinel2_l2a")
        if "raster" in supported_modalities:
            supported_modalities.remove("raster")
            supported_modalities.remove("openstreetmap")
            supported_modalities.append("openstreetmap_raster")

        if "naip" in supported_modalities and "10" in supported_modalities:
            supported_modalities.remove("naip")
            supported_modalities.remove("10")
            supported_modalities.append("naip_10")
        # latlons are saved with every h5py file, see
        # olmoearth_pretrain.dataset.convert_to_h5py.ConvertToH5py._create_h5_file
        supported_modalities.append("latlon")
        num_samples = int(self.h5py_dir.name)

        tile_path = self.h5py_dir.parent.parent.parent

        if self.filter_idx_file is not None:
            filter_file_string = f",filter_idx_file={self.filter_idx_file}"
        else:
            filter_file_string = ""
        # Only when set, so fingerprints of existing datasets do not change.
        if self.tile_size is not None:
            filter_file_string += f",tile_size={self.tile_size}"

        sha256_hash.update(
            f"tile_path={tile_path},"
            f"supported_modalities={sorted(supported_modalities)},"
            f"sample_size={num_samples},"
            f"dtype={self.dtype}"
            f"{filter_file_string}".encode()
        )
        return sha256_hash.hexdigest()

    @property
    def sample_metadata_path(self) -> UPath:
        """Get the path to the sample metadata file."""
        return self.h5py_dir / ConvertToH5py.sample_metadata_fname

    @property
    def latlon_distribution_path(self) -> UPath:
        """Get the path to the latlon distribution file."""
        return self.h5py_dir / ConvertToH5py.latlon_distribution_fname

    @property
    def is_dataset_prepared(self) -> bool:
        """Check if the dataset is prepared."""
        return self.sample_indices is not None

    def _filter_sample_indices_for_training(self) -> None:
        """Filter the sample indices for training.

        Updates the sample indices numpy array to only include the indices we want to train on.
        """
        # Read the metadata CSV
        # TODO: Pandas can't read gcs upaths
        metadata_df = pd.read_csv(str(self.sample_metadata_path))
        logger.info(f"Metadata CSV has {len(metadata_df)} samples")
        logger.info(f"columns: {metadata_df.columns}")

        # Get the indices of samples that don't have any training modalities that are
        # spacetime varying. We want to remove these samples.
        # Skip derived modalities (ignore_when_parsing=True) since they don't have
        # columns in the metadata CSV.
        spacetime_varying_training_modalities = [
            modality
            for modality in self.training_modalities
            if Modality.get(modality).is_spacetime_varying
            and not Modality.get(modality).ignore_when_parsing
        ]
        # A sub-dataset of a concat dataset may lack some training modalities entirely
        # (e.g. NISAR in osm_sampling); those samples are filled with missing values at
        # read time, so just leave the absent modalities out of the filter.
        absent = [
            m for m in spacetime_varying_training_modalities if m not in metadata_df
        ]
        if absent:
            logger.info(
                f"Modalities not in metadata CSV, not used for filter: {absent}"
            )
            spacetime_varying_training_modalities = [
                m for m in spacetime_varying_training_modalities if m not in absent
            ]
        if len(spacetime_varying_training_modalities) == 0:
            # Allowed for label-only reads (e.g. PretrainSubsetDataset reading
            # a static raster like worldcover/srtm/openstreetmap_raster). Without
            # any spacetime-varying modality there is nothing to filter against,
            # so keep all sample indices.
            logger.warning(
                "no spacetime varying modalities are specified for training; "
                "skipping spacetime-varying sample filter"
            )
            return
        no_spacetime_varying_indices = metadata_df[
            metadata_df[spacetime_varying_training_modalities].sum(axis=1) == 0
        ].index

        # Filter these indices out
        logger.info(
            f"Filtering out {len(no_spacetime_varying_indices)} samples without any training modalities"
        )
        self.sample_indices = np.setdiff1d(
            self.sample_indices, no_spacetime_varying_indices
        )
        logger.info(
            f"Filtered {len(no_spacetime_varying_indices)} samples to {self.sample_indices.shape} samples"
        )
        if self.indices_to_filter is not None:
            self.sample_indices = np.intersect1d(
                self.sample_indices, self.indices_to_filter
            )

            logger.info(
                f"Intersected {len(self.indices_to_filter)} samples to yield {self.sample_indices.shape} samples"
            )

    def _filter_sample_indices_by_dataset_percentage(self) -> None:
        """Filter the sample indices for dataset percentage."""
        assert self.sample_indices is not None, (
            "Sample indices must be set before filtering by dataset percentage"
        )
        if self.dataset_percentage < 1.0:
            rng = get_rng(self.seed)
            num_samples = len(self.sample_indices)
            self.sample_indices = rng.choice(
                self.sample_indices,
                size=int(len(self.sample_indices) * self.dataset_percentage),
                replace=False,
            )
            logger.info(
                f"Picked {len(self.sample_indices)} samples from {num_samples} samples"
            )

    def prepare(self) -> None:
        """Prepare the dataset.

        THIS SHOULD BE CALLED BY THE MAIN PROCESS ONLY and should happen
        before any other process tries to use the dataset
        """
        logger.info("Preparing dataset...")
        if self.is_dataset_prepared:
            logger.info("Dataset is already prepared")
            return

        num_samples = int(self.h5py_dir.name)
        self.latlon_distribution = self.get_geographic_distribution()
        self.sample_indices = np.arange(num_samples)
        self._filter_sample_indices_for_training()
        self._filter_sample_indices_by_dataset_percentage()
        self.latlon_distribution = self.latlon_distribution[self.sample_indices]

    def get_geographic_distribution(self) -> np.ndarray:
        """Get the geographic distribution of the dataset.

        Returns:
            numpy.ndarray: Array of shape (N, 2) containing [latitude, longitude]
            coordinates for each of the N samples in the dataset.
        """
        if self.latlon_distribution_path.exists():
            with self.latlon_distribution_path.open("rb") as f:
                return np.load(f)

    def __len__(self) -> int:
        """Get the length of the dataset."""
        if self.sample_indices is None:
            raise ValueError("Dataset is not prepared")
        return self.sample_indices.shape[0]

    def normalize_image(self, modality: ModalitySpec, image: np.ndarray) -> np.ndarray:
        """Normalize the image."""
        # Try computed strategy first, if it fails, try predefined strategy
        # TODO: we can also make modality norm strategy configurable later
        try:
            return self.normalizer_computed.normalize(modality, image)
        except Exception:
            return self.normalizer_predefined.normalize(modality, image)

    def _normalization_params(
        self, modality: ModalitySpec
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Cached float32 per-band (min, max - min), None if the modality is not normalized.

        Same strategy order as normalize_image: computed first, then predefined.
        """
        cache = self.__dict__.setdefault("_normalization_params_cache", {})
        if modality.name not in cache:
            if modality.skip_normalization:
                cache[modality.name] = None
            else:
                try:
                    min_vals, max_vals = self.normalizer_computed.min_max(modality)
                except Exception:
                    min_vals, max_vals = self.normalizer_predefined.min_max(modality)
                cache[modality.name] = (
                    min_vals.astype(np.float32),
                    (max_vals - min_vals).astype(np.float32),
                )
        return cache[modality.name]

    def _normalize_keep_missing(
        self, modality: ModalitySpec, data: np.ndarray
    ) -> np.ndarray:
        """Normalize a float32 array, leaving MISSING_VALUE entries as they are.

        Equal (up to float32 rounding) to normalize_image followed by restoring the
        missing values, but with one float32 output and no float64 temporaries: on
        memory-pressured nodes every large fresh allocation in a loader worker can
        stall for seconds in the kernel (hr_c_l1, 2026-12-19).
        """
        params = self._normalization_params(modality)
        if params is None or data.dtype != np.float32:
            missing_mask = data == MISSING_VALUE
            normalized = self.normalize_image(modality, data)
            return np.where(missing_mask, data, normalized).astype(self.dtype)
        min_vals, range_vals = params
        missing_mask = data == MISSING_VALUE
        out = np.subtract(data, min_vals, dtype=np.float32)
        np.divide(out, range_vals, out=out)
        if missing_mask.any():
            out[missing_mask] = MISSING_VALUE
        return out.astype(self.dtype, copy=False)

    def _compute_ndvi(
        self,
        s2_data: np.ndarray,
        missing_modalities: list[str],
    ) -> tuple[np.ndarray, list[str]]:
        """Compute NDVI from raw Sentinel-2 L2A bands.

        NDVI = (NIR - Red) / (NIR + Red) where NIR=B08 (index 3) and Red=B04 (index 2).
        If either band has MISSING_VALUE at a pixel, NDVI is set to MISSING_VALUE there.

        Args:
            s2_data: Raw (un-normalized) S2 L2A data, shape [H, W, T, C].
            missing_modalities: List of modalities that are entirely missing.

        Returns:
            Tuple of (ndvi array [H, W, T, 1], updated missing_modalities).
        """
        s2_band_order = Modality.SENTINEL2_L2A.band_order
        red = s2_data[..., s2_band_order.index("B04")]
        nir = s2_data[..., s2_band_order.index("B08")]

        missing = (red == MISSING_VALUE) | (nir == MISSING_VALUE)

        denom = nir + red
        safe_denom = np.where(np.abs(denom) < 1e-10, 1.0, denom)
        ndvi = (nir - red) / safe_denom
        ndvi = np.where(np.abs(denom) < 1e-10, 0.0, ndvi)
        ndvi = np.where(missing, MISSING_VALUE, ndvi)

        # Remove "ndvi" from missing_modalities since we computed it
        updated_missing = [m for m in missing_modalities if m != "ndvi"]
        return ndvi[..., np.newaxis].astype(self.dtype), updated_missing

    def _fill_missing_timesteps(
        self,
        modality_data: np.ndarray,
        missing_timestep_mask: np.ndarray,
    ) -> np.ndarray:
        """Fill the missing timesteps with the missing value."""
        # cast to appropriate dtype to prevent overflow from missing values
        modality_data = modality_data.astype(self.dtype)
        # Get the shape of the data to create properly sized temporal layers
        h, w, t, c = modality_data.shape

        full_timesteps_data = np.full(
            (h, w, self.max_sequence_length, c),
            MISSING_VALUE,
            dtype=self.dtype,
        )

        # Copy the existing data to the appropriate timestep positions
        present_indices = np.where(missing_timestep_mask)[0]
        num_to_copy = min(len(present_indices), t)
        if num_to_copy > 0:
            full_timesteps_data[:, :, present_indices[:num_to_copy], :] = modality_data[
                :, :, :num_to_copy, :
            ]

        return full_timesteps_data

    def _fill_missing_modality(
        self, modality: str, height: int | None, width: int | None, time: int
    ) -> np.ndarray:
        """Fill an array of shape of modality with the missing value."""
        expected_shape = OlmoEarthSample.compute_expected_shape(
            modality, height, width, time
        )
        logger.debug(f"Filling {modality} with shape {expected_shape}")
        return np.full(
            expected_shape,
            fill_value=MISSING_VALUE,
            dtype=self.dtype,
        )

    @staticmethod
    def extract_hwt_from_sample_dict(
        sample_dict: dict[str, Any],
    ) -> tuple[int, int, int]:
        """Extract h, w, t from sample_dict."""
        time = sample_dict["timestamps"].shape[0]
        for mod_name, mod_data in sample_dict.items():
            if mod_name == "timestamps":
                continue
            mod_spec = Modality.get(mod_name)
            if mod_spec.is_spatial and mod_data is not None:
                # shape is (H, W, T, C) without batch dim
                height = mod_data.shape[0] // mod_spec.image_tile_size_factor
                width = mod_data.shape[1] // mod_spec.image_tile_size_factor
                return height, width, time
        raise ValueError("Expected sample dict to have at least one spatial modality")

    def fill_sample_with_missing_values(
        self, sample_dict: dict[str, Any], missing_timesteps_masks: dict[str, Any]
    ) -> tuple[OlmoEarthSample, list[str]]:
        """Fill the sample with missing values."""
        assert sample_dict["timestamps"].shape[0] == self.max_sequence_length, (
            f"Timestamps shape {sample_dict['timestamps'].shape[0]} does not match max_sequence_length {self.max_sequence_length}"
        )
        missing_modalities = []

        height, width, time = self.extract_hwt_from_sample_dict(sample_dict)

        for modality in self.training_modalities:
            if (
                modality in self.absent_modalities
                or modality in self.token_pixel_modalities
            ):
                continue
            # If one modality is completely missing, we need to fill it all with missing values
            if modality not in sample_dict:
                logger.debug(f"Filling {modality} with missing values")
                sample_dict[modality] = self._fill_missing_modality(
                    modality, height, width, time
                )
                missing_modalities.append(modality)
                continue

            # For multi-temporal modalities, we need to handle missing timesteps
            # The missing_timesteps_masks indicates which timesteps are present (True) or missing (False)
            if modality in missing_timesteps_masks:
                mask = missing_timesteps_masks[modality]
                modality_data = sample_dict[modality]
                # cast to appropriate dtype to prevent overflow from missing values
                modality_data = modality_data.astype(self.dtype)

                # As long as the #timesteps is less than the max_sequence_length, we will impute by missing value
                has_missing_timesteps = (
                    not np.all(mask) or len(mask) < self.max_sequence_length
                )
                if has_missing_timesteps:
                    # By default, we will fill missing timesteps with the missing value
                    modality_data = self._fill_missing_timesteps(modality_data, mask)
                # Update the sample dictionary with the potentially imputed data
                sample_dict[modality] = modality_data
        return OlmoEarthSample(**sample_dict), missing_modalities

    def _pad_timestamps(
        self, sample_dict: dict[str, Any]
    ) -> tuple[dict[str, Any], int]:
        """Pad the timestamps to the max_sequence_length."""
        timestamps_data = sample_dict["timestamps"]
        current_length = timestamps_data.shape[0]
        if current_length < self.max_sequence_length:
            pad_width = ((0, self.max_sequence_length - current_length), (0, 0))
            # We pad at the end with copies of the last timestep
            padded_timestamps = np.pad(
                timestamps_data, pad_width=pad_width, mode="edge"
            )
            sample_dict["timestamps"] = padded_timestamps
        return sample_dict, current_length

    def _apply_throttling(self) -> None:
        """Apply read throttling.

        This function is called when reading a sample from the h5py_dir, and it applies
        the configured throttling.
        """
        if self.sec_per_sample is None:
            return
        elapsed = time.time() - self.last_read_time
        time_to_sleep = self.sec_per_sample - elapsed
        self.last_read_time = time.time()
        logger.info(f"{elapsed} elapsed since last read, sleeping for {time_to_sleep}")
        if time_to_sleep <= 0:
            return
        time.sleep(time_to_sleep)

    def read_h5_file(
        self, h5_file_path: UPath
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read the h5 file."""
        if self._local_cache is not None:
            return self._read_h5_file_with_local_cache(h5_file_path)

        if self.cache_dir is not None:
            cache_file_path = self.cache_dir / h5_file_path.name
            logger.debug(f"Caching H5 file {h5_file_path} to {cache_file_path}")
            if not cache_file_path.exists():
                self._apply_throttling()
                # Copy to a temp file first and then atomically rename it to avoid
                # concurrency issues.
                tmp_file_path = self.cache_dir / (h5_file_path.name + ".tmp")
                with h5_file_path.open("rb") as src, tmp_file_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                tmp_file_path.rename(cache_file_path)
            h5_file_path = cache_file_path

        else:
            self._apply_throttling()

        return self._read_h5_contents(h5_file_path)

    def _read_h5_file_with_local_cache(
        self, h5_file_path: UPath
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read the h5 file through the node-local cache (local_cache_dir)."""
        assert self._local_cache is not None
        path, is_local_copy = self._local_cache.get(
            h5_file_path, on_source_read=self._apply_throttling
        )
        if not is_local_copy:
            return self._read_h5_contents(path)
        try:
            return self._read_h5_contents(path)
        except OSError as e:
            # A cached copy should never be corrupt (it is moved into place only once
            # complete), but if it is, drop it and fall back to the source.
            logger.warning(
                f"Failed to read cached copy {path} of {h5_file_path} ({e!r}); "
                "removing it and reading the source"
            )
            self._local_cache.invalidate(h5_file_path)
            self._apply_throttling()
            return self._read_h5_contents(h5_file_path)

    def _read_h5_contents(
        self, h5_file_path: UPath
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read the training modalities and missing-timestep masks from an h5 file."""
        sample_dict = {}
        with h5_file_path.open("rb") as f:
            with h5py.File(f, "r") as h5file:
                logger.debug(
                    f"Reading h5 file {h5_file_path} with keys {h5file.keys()}"
                )
                # timestamps should not be a floating string
                sample_dict = {
                    k: v[()]
                    for k, v in h5file.items()
                    if k in self.training_modalities
                    # TODO: Fix the floating string issue
                    or k in ["timestamps"]
                }

                # worldcover_onehot is derived from the raw worldcover band: it is not
                # stored on disk, so read the worldcover dataset and one-hot encode it.
                # If worldcover is absent the modality is treated as missing downstream.
                if (
                    Modality.WORLDCOVER_ONEHOT.name in self.training_modalities
                    and Modality.WORLDCOVER.name in h5file
                ):
                    sample_dict[Modality.WORLDCOVER_ONEHOT.name] = one_hot_worldcover(
                        h5file[Modality.WORLDCOVER.name][()], self.dtype
                    )

                if (
                    missing_mask_group_name
                    := ConvertToH5py.missing_timesteps_mask_group_name
                ) in h5file:
                    missing_timesteps_masks = {
                        k: v[()]
                        for k, v in h5file[missing_mask_group_name].items()
                        if k in self.training_modalities
                    }
                else:
                    # To preserve backwards compatibility, we set missing_timesteps_masks to an empty dict if it doesn't exist in file
                    missing_timesteps_masks = {}
        return sample_dict, missing_timesteps_masks

    def _crop_token_pixel_modalities(
        self,
        sample_dict: dict[str, Any],
        token_pixel_data: dict[str, np.ndarray | None],
        missing_timesteps_masks: dict[str, Any],
        crop: dict[str, int],
        sampled_hw_p: int,
        fine_factor: int = 1,
    ) -> list[str]:
        """Add the fixed-input modalities, cropped like the rest of the sample.

        The stored image (image_tile_size_factor pixels per base pixel, only its present
        timesteps) is cropped to the sample's spatial window, resampled to
        token_pixels per token (``fine_factor`` tokens per base token along each side)
        and placed at its timesteps within the sample's time window; everything else is
        MISSING_VALUE.

        Returns:
            the modalities with no data in the crop (to skip in normalization).
        """
        missing = []
        for name, raw in token_pixel_data.items():
            spec = Modality.get(name)
            assert spec.token_pixels is not None
            factor = spec.image_tile_size_factor
            out_size = sampled_hw_p * fine_factor * spec.token_pixels
            out = np.full(
                (out_size, out_size, crop["num_t"], spec.num_bands),
                MISSING_VALUE,
                dtype=self.dtype,
            )
            num_present = 0
            if raw is not None:
                mask = missing_timesteps_masks.get(name)
                present_idx = (
                    np.flatnonzero(mask)[: raw.shape[2]]
                    if mask is not None
                    else np.arange(raw.shape[2])
                )
                h0, w0 = crop["start_h"] * factor, crop["start_w"] * factor
                size = crop["sampled_hw"] * factor
                for k, t in enumerate(present_idx):
                    if not crop["start_t"] <= t < crop["start_t"] + crop["num_t"]:
                        continue
                    out[:, :, t - crop["start_t"]] = resample_to_token_pixels(
                        raw[h0 : h0 + size, w0 : w0 + size, k], out_size
                    )
                    num_present += 1
            if num_present == 0:
                missing.append(name)
            sample_dict[name] = out
        return missing

    def _get_h5_file_path(self, index: int) -> UPath:
        """Get the h5 file path."""
        return self.h5py_dir / ConvertToH5py.sample_file_pattern.format(index=index)

    @staticmethod
    def _crop_timestamps_and_masks(
        timestamps: np.ndarray, missing_timesteps_masks: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Crop the timestamps to the first and last valid timestep of the present modalities."""
        # Assumes that the missing timesteps masks has already been filtered for training modalities
        # get first present timestep
        if not missing_timesteps_masks:
            first_valid_timestep = 0
            last_valid_timestep = MAX_SEQUENCE_LENGTH
        else:
            # Timestep masks are the same length as the timestamps
            first_valid_timestep = MAX_SEQUENCE_LENGTH
            last_valid_timestep = 0
            for timestep_mask in missing_timesteps_masks.values():
                valid_timesteps = np.where(timestep_mask)[0]
                if len(valid_timesteps) > 0:
                    first_valid_timestep = min(first_valid_timestep, valid_timesteps[0])
                    last_valid_timestep = max(last_valid_timestep, valid_timesteps[-1])
        timestamps = timestamps[first_valid_timestep : last_valid_timestep + 1]
        for modality, timestep_mask in missing_timesteps_masks.items():
            missing_timesteps_masks[modality] = timestep_mask[
                first_valid_timestep : last_valid_timestep + 1
            ]
        return timestamps, missing_timesteps_masks

    @staticmethod
    def _drop_modalities_beyond(
        sample_dict: dict[str, Any],
        missing_timesteps_masks: dict[str, Any],
        num_kept: int,
        exclude: frozenset[str],
    ) -> None:
        """Keep a uniform random subset of at most ``num_kept`` budgeted modalities, in place.

        Budgeted modalities are those present in ``sample_dict`` and not in ``exclude``
        (decode-only maps are always kept). Dropped ones are removed from the sample and
        its timestep masks, so they are filled as missing downstream.
        """
        present = [
            k
            for k in sample_dict
            if k not in ("timestamps", "latlon") and k not in exclude
        ]
        if len(present) <= num_kept:
            return
        drop = np.random.choice(len(present), len(present) - num_kept, replace=False)
        for i in drop:
            name = present[int(i)]
            del sample_dict[name]
            missing_timesteps_masks.pop(name, None)

    def __getitem__(self, args: GetItemArgs) -> tuple[int, OlmoEarthSample]:
        """Get the sample at the given index."""
        if hasattr(self, "sample_indices") and self.sample_indices is not None:
            index = self.sample_indices[args.idx]
        else:
            index = args.idx
        h5_file_path = self._get_h5_file_path(index)

        sample_dict, missing_timesteps_masks = self.read_h5_file(h5_file_path)
        if args.num_kept_modalities is not None:
            self._drop_modalities_beyond(
                sample_dict,
                missing_timesteps_masks,
                args.num_kept_modalities,
                args.budget_exclude_modalities,
            )
        timestamps, missing_timesteps_masks = self._crop_timestamps_and_masks(
            sample_dict["timestamps"], missing_timesteps_masks
        )
        sample_dict["timestamps"] = timestamps
        sample_dict, current_length = self._pad_timestamps(sample_dict)
        # Fixed-input modalities stay out of the sample until it has been subset; they
        # are then cropped and resampled to token_pixels per token.
        token_pixel_data = {
            m: sample_dict.pop(m, None) for m in self.token_pixel_modalities
        }
        present_masks = [
            missing_timesteps_masks[m]
            for m, data in token_pixel_data.items()
            if data is not None and m in missing_timesteps_masks
        ]
        prefer_timesteps = (
            np.logical_or.reduce(present_masks) if present_masks else None
        )
        crop: dict[str, int] = {}
        # fill sample currently takes like .08 seconds which may bottleneck smaller models
        sample, missing_modalities = self.fill_sample_with_missing_values(
            sample_dict, missing_timesteps_masks
        )

        if self.apply_cutmix:
            if self.token_pixel_modalities:
                raise NotImplementedError(
                    "cutmix does not support fixed-input (token_pixels) modalities"
                )
            subset_sample = subset_sample_cutmix(
                sample,
                patch_size=args.patch_size,
                max_tokens_per_instance=args.token_budget,
                sampled_hw_p=args.sampled_hw_p,
                current_length=current_length,
                missing_timesteps_masks=missing_timesteps_masks,
                tokenization_config=args.tokenization_config,
                target_t=args.target_t,
                budget_exclude_modalities=args.budget_exclude_modalities,
            )
        else:
            subset_sample = subset_sample_default(
                sample,
                patch_size=args.patch_size,
                max_tokens_per_instance=args.token_budget,
                sampled_hw_p=args.sampled_hw_p,
                current_length=current_length,
                missing_timesteps_masks=missing_timesteps_masks,
                tokenization_config=args.tokenization_config,
                target_t=args.target_t,
                budget_exclude_modalities=args.budget_exclude_modalities,
                extra_budget_modalities=tuple(self.token_pixel_modalities),
                prefer_timesteps=prefer_timesteps,
                crop_out=crop,
            )

        sample_dict = subset_sample.as_dict()
        if self.token_pixel_modalities:
            missing_modalities += self._crop_token_pixel_modalities(
                sample_dict,
                token_pixel_data,
                missing_timesteps_masks,
                crop,
                args.sampled_hw_p,
                args.fine_factor,
            )

        # Compute NDVI from raw (un-normalized) S2 L2A bands if requested
        if (
            "ndvi" in sample_dict
            and "sentinel2_l2a" in sample_dict
            and "sentinel2_l2a" not in missing_modalities
        ):
            sample_dict["ndvi"], missing_modalities = self._compute_ndvi(
                sample_dict["sentinel2_l2a"], missing_modalities
            )

        if self.normalize:
            for modality_name in sample_dict.keys():
                if modality_name == "timestamps":
                    continue
                # DO NOT NORMALIZE MISSING MODALITIES otherwise the MISSING_VALUE will be normalized
                if modality_name in missing_modalities:
                    logger.debug(
                        f"Skipping normalization for {modality_name} because it is in missing_modalities"
                    )
                    continue
                logger.debug(f"Normalizing {modality_name}")
                # Sentinel Values are kept so they can be recognized by missing mask
                sample_dict[modality_name] = self._normalize_keep_missing(
                    Modality.get(modality_name), sample_dict[modality_name]
                )

        return args.patch_size, OlmoEarthSample(**sample_dict)


@dataclass
class OlmoEarthDatasetConfig(Config):
    """Configuration for the OlmoEarthDataset."""

    h5py_dir: str
    training_modalities: list[str]
    dtype: str = "float32"
    normalize: bool = True
    cache_dir: str | None = None
    samples_per_sec: float | None = None
    dataset_percentage: float = 1.0
    seed: int = 0
    apply_cutmix: bool = False
    filter_idx_file: str | None = None
    tile_size: int | None = None
    absent_modalities: list[str] | None = None
    patch_sizes: list[int] | None = None
    sampling_group: str | None = None
    # Node-local directory (e.g. ephemeral NVMe) to lazily cache sample H5 files in.
    local_cache_dir: str | None = None
    # Stop caching when free space on local_cache_dir's disk would drop below this.
    local_cache_min_free_gb: float = 200.0

    def get_numpy_dtype(self) -> np.dtype:
        """Get the numpy dtype."""
        if self.dtype == "float16":
            return np.float16
        elif self.dtype == "float32":
            return np.float32
        else:
            raise ValueError(f"Unsupported dtype: {self.dtype}")

    def validate(self) -> None:
        """Validate the configuration and build kwargs.

        Args:
            kwargs: Dictionary of arguments to validate

        Raises:
            ValueError: If any arguments are invalid
        """
        # Validate supported_modalities
        if not isinstance(self.training_modalities, list):
            raise ValueError("training_modalities must be a list")
        if self.local_cache_dir is not None and self.cache_dir is not None:
            raise ValueError("cache_dir and local_cache_dir cannot both be set")

    @property
    def h5py_dir_upath(self) -> UPath:
        """Get the h5py directory."""
        return UPath(self.h5py_dir)

    @property
    def cache_dir_upath(self) -> UPath:
        """Get the cache directory."""
        return UPath(self.cache_dir)

    def build(self) -> OlmoEarthDataset:
        """Build the dataset."""
        self.validate()
        kwargs = self.as_dict(exclude_none=True, recurse=False)
        kwargs["h5py_dir"] = self.h5py_dir_upath
        kwargs["cache_dir"] = (
            self.cache_dir_upath if self.cache_dir is not None else None
        )
        kwargs["dtype"] = self.get_numpy_dtype()
        logger.info(f"OlmoEarthDataset kwargs: {kwargs}")
        return OlmoEarthDataset(**kwargs)


HeliosSample = _deprecated_class_alias(
    OlmoEarthSample, "helios.data.dataset.HeliosSample"
)
HeliosDataset = _deprecated_class_alias(
    OlmoEarthDataset, "helios.data.dataset.HeliosDataset"
)
HeliosDatasetConfig = _deprecated_class_alias(
    OlmoEarthDatasetConfig, "helios.data.dataset.HeliosDatasetConfig"
)
