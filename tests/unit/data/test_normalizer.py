"""Test the normalizer."""

from types import SimpleNamespace

import numpy as np
import pytest

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataset import OlmoEarthDataset
from olmoearth_pretrain.data.normalize import (
    NormalizationConfig,
    Normalizer,
    Strategy,
    load_computed_config,
    normalize_class_codes,
)


def test_normalize_predefined() -> None:
    """Test the normalize function with predefined strategy."""
    # make data in dtype uint16
    data = np.random.randint(0, 10000, (256, 256, 12, 12), dtype=np.uint16)
    modality = Modality.SENTINEL2_L2A
    normalizer = Normalizer(Strategy.PREDEFINED)
    normalized_data = normalizer.normalize(modality, data)
    min_vals = np.array([0] * 12)
    max_vals = np.array([10000] * 12)
    expected_data = (data - min_vals) / (max_vals - min_vals)
    assert normalized_data.shape == data.shape
    assert normalized_data.dtype == np.float64
    # assert values are between 0 and 1
    assert np.all(normalized_data >= 0)
    assert np.all(normalized_data <= 1)
    assert np.allclose(normalized_data, expected_data)


def test_normalize_computed() -> None:
    """Test the normalize function with computed strategy."""
    data = np.random.randint(0, 10000, (256, 256, 12, 12), dtype=np.uint16)
    modality = Modality.SENTINEL2_L2A
    normalizer = Normalizer(Strategy.COMPUTED)
    normalized_data = normalizer.normalize(modality, data)
    assert normalized_data.shape == data.shape
    assert normalized_data.dtype == np.float64


def test_default_normalization_is_computed_json_mean_2std() -> None:
    """No NormalizationConfig keeps computed.json and mean +/- 2 std."""
    stats = load_computed_config()["sentinel1"]
    data = np.array(
        [[stats["vv"]["mean"], stats["vh"]["mean"] + 2 * stats["vh"]["std"]]]
    )
    normalized = Normalizer(Strategy.COMPUTED).normalize(Modality.SENTINEL1, data)
    np.testing.assert_allclose(normalized, [[0.5, 1.0]])


def test_percentile_modalities_map_p1_p99_to_0_1() -> None:
    """Percentile modalities use p1/p99; the others keep mean +/- 2 std."""
    config = NormalizationConfig(
        computed_config="computed_s1only_20261214.json",
        percentile_modalities=["sentinel1"],
    )
    normalizer = Normalizer(Strategy.COMPUTED, normalization=config)
    stats = load_computed_config("computed_s1only_20261214.json")
    s1 = stats["sentinel1"]
    data = np.array([[s1["vv"]["p1"], s1["vh"]["p99"]]])
    np.testing.assert_allclose(
        normalizer.normalize(Modality.SENTINEL1, data), [[0.0, 1.0]]
    )
    srtm = stats["srtm"]["srtm"]
    np.testing.assert_allclose(
        normalizer.normalize(Modality.SRTM, np.array([[srtm["mean"]]])), [[0.5]]
    )


def test_percentile_modality_without_p1_p99_fails_at_init() -> None:
    """A modality with no percentiles raises at init, not at the first sample."""
    with pytest.raises(ValueError, match="p1/p99"):
        Normalizer(
            Strategy.COMPUTED,
            normalization=NormalizationConfig(percentile_modalities=["sentinel1"]),
        )


def test_normalize_class_codes_matches_dataset() -> None:
    """normalize_class_codes gives what OlmoEarthDataset.normalize_image gives."""
    dataset = SimpleNamespace(
        normalizer_computed=Normalizer(Strategy.COMPUTED),
        normalizer_predefined=Normalizer(Strategy.PREDEFINED),
    )
    for modality in [Modality.WORLDCOVER, Modality.CDL]:
        codes = list(range(256))
        raw = np.array(codes, dtype=np.float32).reshape(-1, 1, 1, 1)  # [H, W, T, C]
        expected = OlmoEarthDataset.normalize_image(dataset, modality, raw)  # type: ignore[arg-type]
        expected = expected.astype(np.float32).ravel()
        assert normalize_class_codes(modality, codes) == expected.tolist()


def test_normalize_class_codes_follows_the_normalization_config() -> None:
    """With a NormalizationConfig, class codes follow that stats file, as the dataset does."""
    config = NormalizationConfig(computed_config="computed_20261214.json")
    dataset = SimpleNamespace(
        normalizer_computed=Normalizer(Strategy.COMPUTED, normalization=config),
        normalizer_predefined=Normalizer(Strategy.PREDEFINED),
    )
    for modality in [Modality.WORLDCOVER, Modality.CDL]:
        codes = list(range(256))
        raw = np.array(codes, dtype=np.float32).reshape(-1, 1, 1, 1)  # [H, W, T, C]
        expected = OlmoEarthDataset.normalize_image(dataset, modality, raw)  # type: ignore[arg-type]
        expected = expected.astype(np.float32).ravel()
        assert normalize_class_codes(modality, codes, config) == expected.tolist()
        assert normalize_class_codes(modality, codes, config) != normalize_class_codes(
            modality, codes
        )
