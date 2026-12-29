"""Normalizer for the OlmoEarth Pretrain dataset."""

import json
import logging
from enum import Enum
from importlib.resources import files

import numpy as np

from olmoearth_pretrain.data.constants import ModalitySpec

logger = logging.getLogger(__name__)


def load_predefined_config() -> dict[str, dict[str, dict[str, float]]]:
    """Load the predefined config.

    The normalization config maps from modality -> band name to a dictionary with min
    and max keys.
    """
    with (
        files("olmoearth_pretrain.data.norm_configs") / "predefined.json"
    ).open() as f:
        return json.load(f)


def load_computed_config() -> dict[str, dict]:
    """Load the computed config.

    The normalization config maps from modality -> band name to a dictionary with mean
    and std keys.
    """
    with (files("olmoearth_pretrain.data.norm_configs") / "computed.json").open() as f:
        return json.load(f)


class Strategy(Enum):
    """The strategy to use for normalization."""

    # Whether to use predefined or computed values for normalization
    PREDEFINED = "predefined"
    COMPUTED = "computed"


class Normalizer:
    """Normalize the data."""

    def __init__(
        self,
        strategy: Strategy,
        std_multiplier: float | None = 2,
    ) -> None:
        """Initialize the normalizer.

        Args:
            strategy: The strategy to use for normalization (predefined or computed).
            std_multiplier: Optional, only for strategy COMPUTED.
                            The multiplier for the standard deviation when using computed values.

        Returns:
            None
        """
        self.strategy = strategy
        self.std_multiplier = std_multiplier
        self.norm_config = self._load_config()

    def _load_config(self) -> dict:
        """Load the appropriate config based on the modality strategy."""
        if self.strategy == Strategy.PREDEFINED:
            return load_predefined_config()
        elif self.strategy == Strategy.COMPUTED:
            return load_computed_config()
        else:
            raise ValueError(f"Invalid strategy: {self.strategy}")

    def bounds(self, modality: ModalitySpec) -> tuple[np.ndarray, np.ndarray]:
        """Per-band ``(min, max)`` (float64) that :meth:`normalize` maps to 0 and 1.

        Raises like :meth:`normalize` when the config has no entry for the modality.
        """
        if self.strategy == Strategy.PREDEFINED:
            return self._bounds_predefined(modality)
        elif self.strategy == Strategy.COMPUTED:
            return self._bounds_computed(modality)
        else:
            raise ValueError(f"Invalid strategy: {self.strategy}")

    def _bounds_predefined(
        self, modality: ModalitySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        modality_bands = modality.band_order
        modality_norm_values = self.norm_config[modality.name]
        min_vals = []
        max_vals = []
        for band in modality_bands:
            if band not in modality_norm_values:
                raise ValueError(f"Band {band} not found in config")
            min_vals.append(modality_norm_values[band]["min"])
            max_vals.append(modality_norm_values[band]["max"])
        return np.array(min_vals), np.array(max_vals)

    def _bounds_computed(self, modality: ModalitySpec) -> tuple[np.ndarray, np.ndarray]:
        modality_bands = modality.band_order
        modality_norm_values = self.norm_config[modality.name]
        mean_vals = []
        std_vals = []
        for band in modality_bands:
            if band not in modality_norm_values:
                raise ValueError(f"Band {band} not found in config")
            mean_vals.append(modality_norm_values[band]["mean"])
            std_vals.append(modality_norm_values[band]["std"])
        min_vals = np.array(mean_vals) - self.std_multiplier * np.array(std_vals)
        max_vals = np.array(mean_vals) + self.std_multiplier * np.array(std_vals)
        return min_vals, max_vals

    def _normalize_predefined(
        self, modality: ModalitySpec, data: np.ndarray
    ) -> np.ndarray:
        """Normalize the data using predefined values."""
        # When using predefined values, we have the min and max values for each band
        modality_bands = modality.band_order
        modality_norm_values = self.norm_config[modality.name]
        min_vals = []
        max_vals = []
        for band in modality_bands:
            if band not in modality_norm_values:
                raise ValueError(f"Band {band} not found in config")
            min_val = modality_norm_values[band]["min"]
            max_val = modality_norm_values[band]["max"]
            min_vals.append(min_val)
            max_vals.append(max_val)
        # The last dimension of data is always the number of bands (channels)
        return (data - np.array(min_vals)) / (np.array(max_vals) - np.array(min_vals))

    def _normalize_computed(
        self, modality: ModalitySpec, data: np.ndarray
    ) -> np.ndarray:
        """Normalize the data using computed values."""
        # When using computed values, we compute the mean and std of each band in advance
        # Then convert the values to min and max values that cover ~90% of the data
        modality_bands = modality.band_order
        modality_norm_values = self.norm_config[modality.name]
        mean_vals = []
        std_vals = []
        for band in modality_bands:
            if band not in modality_norm_values:
                raise ValueError(f"Band {band} not found in config")
            mean_val = modality_norm_values[band]["mean"]
            std_val = modality_norm_values[band]["std"]
            mean_vals.append(mean_val)
            std_vals.append(std_val)
        min_vals = np.array(mean_vals) - self.std_multiplier * np.array(std_vals)
        max_vals = np.array(mean_vals) + self.std_multiplier * np.array(std_vals)
        return (data - min_vals) / (max_vals - min_vals)  # type: ignore

    def normalize(self, modality: ModalitySpec, data: np.ndarray) -> np.ndarray:
        """Normalize the data.

        Args:
            modality: The modality to normalize.
            data: The data to normalize.

        Returns:
            The normalized data.
        """
        # Categorical/one-hot modalities (e.g. worldcover_onehot) are already in the
        # right range and have no min/max or mean/std entries in the config.
        if modality.skip_normalization:
            return data
        if self.strategy == Strategy.PREDEFINED:
            return self._normalize_predefined(modality, data)
        elif self.strategy == Strategy.COMPUTED:
            return self._normalize_computed(modality, data)
        else:
            raise ValueError(f"Invalid strategy: {self.strategy}")


def normalize_class_codes(modality: ModalitySpec, codes: list[int]) -> list[float]:
    """Normalize raw class codes the way the pretraining dataset normalizes them.

    Supervision heads match normalized targets against class values, so the class
    values must come from the same normalization. Like
    ``OlmoEarthDataset.normalize_image``, this uses the computed stats and falls
    back to the predefined min/max if the modality has no computed entry.

    Args:
        modality: A single-band categorical modality, e.g. Modality.WORLDCOVER.
        codes: The raw class codes.

    Returns:
        The normalized code for each entry of ``codes``, rounded to float32 like
        the dataset's output.
    """
    data = np.array(codes, dtype=np.float32)[:, np.newaxis]  # [N, 1], band last
    try:
        normalized = Normalizer(Strategy.COMPUTED).normalize(modality, data)
    except Exception:
        normalized = Normalizer(Strategy.PREDEFINED).normalize(modality, data)
    return normalized[:, 0].astype(np.float32).tolist()
