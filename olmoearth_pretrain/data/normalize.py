"""Normalizer for the OlmoEarth Pretrain dataset."""

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from importlib.resources import files

import numpy as np
from olmo_core.config import Config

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


def load_computed_config(name: str = "computed.json") -> dict[str, dict]:
    """Load the computed config.

    The normalization config maps from modality -> band name to a dictionary with mean
    and std keys.

    Args:
        name: File name of the computed config in olmoearth_pretrain/data/norm_configs.
    """
    with (files("olmoearth_pretrain.data.norm_configs") / name).open() as f:
        return json.load(f)


@dataclass
class NormalizationConfig(Config):
    """Which computed stats to normalize with, shared by training and evals.

    Args:
        computed_config: File name of the computed config in
            olmoearth_pretrain/data/norm_configs.
        percentile_modalities: Modalities scaled so that each band's p1 maps to 0 and
            its p99 to 1, instead of mean - 2 std to mean + 2 std. Every band of these
            modalities needs p1 and p99 in the computed config.
    """

    computed_config: str = "computed.json"
    percentile_modalities: list[str] = field(default_factory=list)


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
        normalization: NormalizationConfig | None = None,
    ) -> None:
        """Initialize the normalizer.

        Args:
            strategy: The strategy to use for normalization (predefined or computed).
            std_multiplier: Optional, only for strategy COMPUTED.
                            The multiplier for the standard deviation when using computed values.
            normalization: Optional, only for strategy COMPUTED. Which computed config
                to use and which modalities to scale by percentiles. Defaults to
                computed.json with mean +/- std_multiplier * std for every modality.

        Returns:
            None
        """
        self.strategy = strategy
        self.std_multiplier = std_multiplier
        self.normalization = normalization or NormalizationConfig()
        self.norm_config = self._load_config()
        if self.strategy == Strategy.COMPUTED:
            self._check_percentiles()

    def _load_config(self) -> dict:
        """Load the appropriate config based on the modality strategy."""
        if self.strategy == Strategy.PREDEFINED:
            return load_predefined_config()
        elif self.strategy == Strategy.COMPUTED:
            return load_computed_config(self.normalization.computed_config)
        else:
            raise ValueError(f"Invalid strategy: {self.strategy}")

    def _check_percentiles(self) -> None:
        """Fail now, not at the first sample, if a percentile modality lacks p1/p99.

        The training dataset falls back to predefined stats when computed
        normalization raises, so a missing entry would otherwise switch silently.
        """
        for name in self.normalization.percentile_modalities:
            bands = self.norm_config.get(name)
            if not bands:
                raise ValueError(f"{name} is not in the computed config")
            for band, values in bands.items():
                if "p1" not in values or "p99" not in values:
                    raise ValueError(f"{name} {band} has no p1/p99 in the config")
                if values["p99"] <= values["p1"]:
                    raise ValueError(f"{name} {band} has p99 <= p1")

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
        if modality.name in self.normalization.percentile_modalities:
            p1 = np.array([modality_norm_values[band]["p1"] for band in modality_bands])
            p99 = np.array(
                [modality_norm_values[band]["p99"] for band in modality_bands]
            )
            return (data - p1) / (p99 - p1)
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


def normalize_class_codes(
    modality: ModalitySpec,
    codes: list[int],
    normalization: NormalizationConfig | None = None,
) -> list[float]:
    """Normalize raw class codes the way the pretraining dataset normalizes them.

    Supervision heads match normalized targets against class values, so the class
    values must come from the same normalization. Like
    ``OlmoEarthDataset.normalize_image``, this uses the computed stats and falls
    back to the predefined min/max if the modality has no computed entry.

    Args:
        modality: A single-band categorical modality, e.g. Modality.WORLDCOVER.
        codes: The raw class codes.
        normalization: The run's computed stats, as given to the dataset. None means
            computed.json.

    Returns:
        The normalized code for each entry of ``codes``, rounded to float32 like
        the dataset's output.
    """
    data = np.array(codes, dtype=np.float32)[:, np.newaxis]  # [N, 1], band last
    try:
        normalized = Normalizer(
            Strategy.COMPUTED, normalization=normalization
        ).normalize(modality, data)
    except Exception:
        normalized = Normalizer(Strategy.PREDEFINED).normalize(modality, data)
    return normalized[:, 0].astype(np.float32).tolist()
