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
    ZSCORE = "zscore"
    # No-op: return the data unchanged. Used when normalization is defined
    # elsewhere (e.g. an rslearn `Normalize` transform in the model.yaml) so the
    # shared computed.json is not tied to that pipeline.
    IDENTITY = "identity"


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
        elif self.strategy in (Strategy.COMPUTED, Strategy.ZSCORE):
            return load_computed_config()
        elif self.strategy == Strategy.IDENTITY:
            return {}
        else:
            raise ValueError(f"Invalid strategy: {self.strategy}")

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

    def _normalize_zscore(self, modality: ModalitySpec, data: np.ndarray) -> np.ndarray:
        """Standardize each band with computed ``(x - mean) / std``.

        Uses the same computed mean/std as ``COMPUTED`` but standardizes
        (zero-mean/unit-std) instead of min-max scaling, so the output mean is
        exactly 0. ``std`` is clamped away from 0 to avoid division by zero.
        """
        modality_bands = modality.band_order
        modality_norm_values = self.norm_config[modality.name]
        mean_vals = []
        std_vals = []
        for band in modality_bands:
            if band not in modality_norm_values:
                raise ValueError(f"Band {band} not found in config")
            mean_vals.append(modality_norm_values[band]["mean"])
            std_vals.append(modality_norm_values[band]["std"])
        std_arr = np.clip(np.array(std_vals), 1e-12, None)
        return (data - np.array(mean_vals)) / std_arr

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
        elif self.strategy == Strategy.ZSCORE:
            return self._normalize_zscore(modality, data)
        elif self.strategy == Strategy.IDENTITY:
            return data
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
