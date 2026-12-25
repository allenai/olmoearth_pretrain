"""Unit tests for the supervision head module."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality, ModalitySpec
from olmoearth_pretrain.data.dataset import OlmoEarthDataset
from olmoearth_pretrain.data.normalize import (
    Normalizer,
    Strategy,
    normalize_class_codes,
)
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionHead,
    SupervisionHeadConfig,
    SupervisionModalityConfig,
    SupervisionTaskType,
    _binary_classification_loss,
    _build_band_valid_mask,
    _build_valid_mask,
    _classification_loss,
    class_balance_weights,
    compute_supervision_loss,
)

B, P_H, P_W, D = 2, 4, 4, 8
# Output width used for the non-spatial (per-sample) head tests; latlon is the
# example non-spatial modality but any [B, C] head behaves the same.
NON_SPATIAL_CHANNELS = 3
MAX_PATCH_SIZE = 8
H_PIX, W_PIX = P_H * MAX_PATCH_SIZE, P_W * MAX_PATCH_SIZE  # 32, 32


def _make_location_token_grid() -> torch.Tensor:
    """A location-token grid [B, n_h, n_w, D] the heads read from."""
    return torch.randn(B, P_H, P_W, D, requires_grad=True)


def _make_batch_with_worldcover() -> MaskedOlmoEarthSample:
    """Batch with worldcover raw pixels [B, H, W, 1, 1]."""
    wc_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
    wc = torch.tensor(wc_values)[torch.randint(0, len(wc_values), (B, H_PIX, W_PIX))]
    wc = wc.unsqueeze(-1).unsqueeze(-1)  # [B, H, W, 1, 1]
    wc_mask = torch.full((B, H_PIX, W_PIX, 1, 1), MaskValue.DECODER.value)
    timestamps = torch.tensor([[1, 1, 2023]], dtype=torch.long).expand(B, -1, -1)
    return MaskedOlmoEarthSample(
        timestamps=timestamps,
        worldcover=wc,
        worldcover_mask=wc_mask,
    )


def _make_batch_with_srtm() -> MaskedOlmoEarthSample:
    """Batch with srtm raw pixels [B, H, W, 1, 1] for regression."""
    srtm = torch.rand(B, H_PIX, W_PIX, 1, 1)
    srtm_mask = torch.full((B, H_PIX, W_PIX, 1, 1), MaskValue.DECODER.value)
    timestamps = torch.tensor([[1, 1, 2023]], dtype=torch.long).expand(B, -1, -1)
    return MaskedOlmoEarthSample(
        timestamps=timestamps,
        srtm=srtm,
        srtm_mask=srtm_mask,
    )


class TestSupervisionHead:
    """Test SupervisionHead forward pass on the location-token grid."""

    @pytest.fixture
    def worldcover_config(self) -> dict[str, SupervisionModalityConfig]:
        """WorldCover classification config fixture."""
        return {
            "worldcover": SupervisionModalityConfig(
                task_type=SupervisionTaskType.CLASSIFICATION,
                num_output_channels=11,
                class_values=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0],
            ),
        }

    def test_forward_shape(
        self, worldcover_config: dict[str, SupervisionModalityConfig]
    ) -> None:
        """Spatial head output is resized to the target: [B, H, W, 1, C]."""
        head = SupervisionHead(
            worldcover_config, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE
        )
        preds = head(_make_location_token_grid(), _make_batch_with_worldcover())
        assert "worldcover" in preds
        assert preds["worldcover"].shape == (B, H_PIX, W_PIX, 1, 11)

    def test_forward_downsample(
        self, worldcover_config: dict[str, SupervisionModalityConfig]
    ) -> None:
        """When the unfolded grid is larger than the target, output is downsampled."""
        small_h, small_w = 16, 16
        head = SupervisionHead(
            worldcover_config, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE
        )
        wc_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
        wc = torch.tensor(wc_values)[
            torch.randint(0, len(wc_values), (B, small_h, small_w))
        ]
        wc = wc.unsqueeze(-1).unsqueeze(-1)
        timestamps = torch.tensor([[1, 1, 2023]], dtype=torch.long).expand(B, -1, -1)
        batch = MaskedOlmoEarthSample(
            timestamps=timestamps,
            worldcover=wc,
            worldcover_mask=torch.full(
                (B, small_h, small_w, 1, 1), MaskValue.DECODER.value
            ),
        )
        preds = head(_make_location_token_grid(), batch)
        assert preds["worldcover"].shape == (B, small_h, small_w, 1, 11)

    def test_missing_target_still_produces_output(
        self, worldcover_config: dict[str, SupervisionModalityConfig]
    ) -> None:
        """Heads run even when the batch has no target for them (FSDP)."""
        head = SupervisionHead(
            worldcover_config, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE
        )
        timestamps = torch.tensor([[1, 1, 2023]], dtype=torch.long).expand(B, -1, -1)
        preds = head(
            _make_location_token_grid(), MaskedOlmoEarthSample(timestamps=timestamps)
        )
        assert "worldcover" in preds
        # No target to resize to: the unfolded grid is returned as is.
        assert preds["worldcover"].shape == (
            B,
            P_H * MAX_PATCH_SIZE,
            P_W * MAX_PATCH_SIZE,
            1,
            11,
        )
        assert preds["worldcover"].requires_grad

    def test_regression_head(self) -> None:
        """Regression head produces [B, H, W, 1, 1] output."""
        cfg = {
            "srtm": SupervisionModalityConfig(
                task_type=SupervisionTaskType.REGRESSION,
                num_output_channels=1,
            ),
        }
        head = SupervisionHead(cfg, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE)
        preds = head(_make_location_token_grid(), _make_batch_with_srtm())
        assert "srtm" in preds
        assert preds["srtm"].shape == (B, H_PIX, W_PIX, 1, 1)

    def test_non_spatial_forward(self) -> None:
        """Non-spatial modality reads the mean-location-token grid and produces [B, C]."""
        cfg = {
            "latlon": SupervisionModalityConfig(
                task_type=SupervisionTaskType.REGRESSION,
                num_output_channels=NON_SPATIAL_CHANNELS,
            ),
        }
        head = SupervisionHead(cfg, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE)
        timestamps = torch.tensor([[1, 1, 2023]], dtype=torch.long).expand(B, -1, -1)
        batch = MaskedOlmoEarthSample(timestamps=timestamps, latlon=torch.rand(B, 2))
        preds = head(_make_location_token_grid(), batch)
        assert "latlon" in preds
        assert preds["latlon"].shape == (B, NON_SPATIAL_CHANNELS)
        assert preds["latlon"].requires_grad


class TestBuildValidMask:
    """Test _build_valid_mask helper."""

    def test_all_valid(self) -> None:
        """No MISSING_VALUE means all True."""
        target = torch.ones(B, H_PIX, W_PIX, 1, 1)
        mask = _build_valid_mask(target)
        assert mask.all()

    def test_some_missing(self) -> None:
        """MISSING_VALUE pixels are False."""
        target = torch.ones(B, H_PIX, W_PIX, 1, 1)
        target[0, 0, 0, 0, 0] = MISSING_VALUE
        mask = _build_valid_mask(target)
        assert not mask[0, 0, 0, 0]
        assert mask[0, 0, 1, 0]

    def test_mask_negatives(self) -> None:
        """With mask_negatives, negative fill values are False too."""
        target = torch.ones(B, H_PIX, W_PIX, 1, 1)
        target[0, 0, 0, 0, 0] = -0.125
        target[0, 0, 1, 0, 0] = MISSING_VALUE
        target[0, 0, 2, 0, 0] = 0.0
        assert _build_valid_mask(target)[0, 0, 0, 0]
        mask = _build_valid_mask(target, mask_negatives=True)
        assert not mask[0, 0, 0, 0]
        assert not mask[0, 0, 1, 0]
        assert mask[0, 0, 2, 0]

    def test_multitemporal(self) -> None:
        """Valid mask works with T > 1."""
        T = 3
        target = torch.ones(B, H_PIX, W_PIX, T, 1)
        target[0, 0, 0, 1, 0] = MISSING_VALUE
        mask = _build_valid_mask(target)
        assert mask.shape == (B, H_PIX, W_PIX, T)
        assert mask[0, 0, 0, 0]
        assert not mask[0, 0, 0, 1]
        assert mask[0, 0, 0, 2]


class TestComputeSupervisionLoss:
    """Test compute_supervision_loss for each task type."""

    def test_classification_loss(self) -> None:
        """Classification loss is positive and finite."""
        cfg = {
            "worldcover": SupervisionModalityConfig(
                task_type=SupervisionTaskType.CLASSIFICATION,
                num_output_channels=11,
                weight=0.1,
                class_values=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0],
            ),
        }
        head = SupervisionHead(cfg, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE)
        pred = torch.randn(B, H_PIX, W_PIX, 1, 11)
        batch = _make_batch_with_worldcover()
        total_loss, per_mod = compute_supervision_loss(
            {"worldcover": pred}, batch, head
        )
        assert total_loss.ndim == 0
        assert total_loss > 0
        assert "worldcover" in per_mod

    def test_regression_loss(self) -> None:
        """Regression loss is positive and finite."""
        cfg = {
            "srtm": SupervisionModalityConfig(
                task_type=SupervisionTaskType.REGRESSION,
                num_output_channels=1,
                weight=1.0,
            ),
        }
        head = SupervisionHead(cfg, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE)
        pred = torch.randn(B, H_PIX, W_PIX, 1, 1)
        batch = _make_batch_with_srtm()
        total_loss, per_mod = compute_supervision_loss({"srtm": pred}, batch, head)
        assert total_loss.ndim == 0
        assert total_loss > 0
        assert "srtm" in per_mod

    def test_multitemporal_regression_loss(self) -> None:
        """Regression loss works across multiple timesteps."""
        T = 3
        cfg = {
            "ndvi": SupervisionModalityConfig(
                task_type=SupervisionTaskType.REGRESSION,
                num_output_channels=1,
                weight=1.0,
            ),
        }
        head = SupervisionHead(cfg, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE)
        pred = torch.randn(B, H_PIX, W_PIX, T, 1)
        timestamps = torch.tensor([[1, 1, 2023]], dtype=torch.long).expand(B, -1, -1)
        ndvi_target = torch.rand(B, H_PIX, W_PIX, T, 1)
        batch = MaskedOlmoEarthSample(timestamps=timestamps, ndvi=ndvi_target)
        total_loss, per_mod = compute_supervision_loss({"ndvi": pred}, batch, head)
        assert total_loss.ndim == 0
        assert total_loss > 0
        assert "ndvi" in per_mod

    def test_all_missing_returns_zero(self) -> None:
        """Entirely missing target yields zero loss."""
        cfg = {
            "srtm": SupervisionModalityConfig(
                task_type=SupervisionTaskType.REGRESSION,
                num_output_channels=1,
            ),
        }
        head = SupervisionHead(cfg, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE)
        timestamps = torch.tensor([[1, 1, 2023]], dtype=torch.long).expand(B, -1, -1)
        srtm = torch.full((B, H_PIX, W_PIX, 1, 1), MISSING_VALUE, dtype=torch.float)
        batch = MaskedOlmoEarthSample(timestamps=timestamps, srtm=srtm)
        pred = torch.randn(B, H_PIX, W_PIX, 1, 1)
        total_loss, per_mod = compute_supervision_loss({"srtm": pred}, batch, head)
        assert total_loss == 0.0

    @pytest.mark.parametrize(
        "name,cfg",
        [
            (
                "worldcover",
                SupervisionModalityConfig(
                    task_type=SupervisionTaskType.CLASSIFICATION,
                    num_output_channels=3,
                    class_values=[0.1, 0.2, 0.3],
                ),
            ),
            (
                "srtm",
                SupervisionModalityConfig(
                    task_type=SupervisionTaskType.REGRESSION,
                    num_output_channels=1,
                    regression_loss_type="l1",
                ),
            ),
            (
                "srtm",
                SupervisionModalityConfig(
                    task_type=SupervisionTaskType.REGRESSION, num_output_channels=1
                ),
            ),
            (
                "worldcereal",
                SupervisionModalityConfig(
                    task_type=SupervisionTaskType.BINARY_CLASSIFICATION,
                    num_output_channels=4,
                    pos_weight=True,
                ),
            ),
            (
                "worldcereal",
                SupervisionModalityConfig(
                    task_type=SupervisionTaskType.BINARY_CLASSIFICATION,
                    num_output_channels=4,
                ),
            ),
        ],
    )
    def test_missing_pixels_match_valid_only_loss(
        self, name: str, cfg: SupervisionModalityConfig
    ) -> None:
        """Loss and grads with missing pixels equal those on the valid pixels alone."""
        head = SupervisionHead({name: cfg}, embedding_dim=D, max_patch_size=1)
        c = cfg.num_output_channels
        bands = 1 if cfg.task_type == SupervisionTaskType.CLASSIFICATION else c
        if cfg.class_values is not None:
            target = torch.tensor(cfg.class_values)[torch.randint(0, c, (B, 8, 8))]
            target = target[..., None, None]
        else:
            target = torch.randint(0, 2, (B, 8, 8, 1, bands)).float()
        valid = torch.rand(B, 8, 8) < 0.5
        target[~valid] = MISSING_VALUE
        target[0, 0, 0, 0, 0] = MISSING_VALUE
        valid[0, 0, 0] = False
        pred = torch.randn(B, 8, 8, 1, c, requires_grad=True)
        timestamps = torch.zeros(B, 1, 3, dtype=torch.long)

        loss, _ = compute_supervision_loss(
            {name: pred},
            MaskedOlmoEarthSample(timestamps=timestamps, **{name: target}),
            head,
        )
        (grad,) = torch.autograd.grad(loss, pred)
        n = int(valid.sum())
        ref_loss, _ = compute_supervision_loss(
            {name: pred[valid].view(n, 1, 1, 1, c)},
            MaskedOlmoEarthSample(
                timestamps=timestamps, **{name: target[valid].view(n, 1, 1, 1, bands)}
            ),
            head,
        )
        (ref_grad,) = torch.autograd.grad(ref_loss, pred)
        torch.testing.assert_close(loss, ref_loss)
        torch.testing.assert_close(grad, ref_grad)

        target[:] = MISSING_VALUE
        loss, _ = compute_supervision_loss(
            {name: pred},
            MaskedOlmoEarthSample(timestamps=timestamps, **{name: target}),
            head,
        )
        (grad,) = torch.autograd.grad(loss, pred)
        assert loss == 0.0
        assert torch.equal(grad, torch.zeros_like(grad))

    def test_binary_classification_loss(self) -> None:
        """Binary classification loss is positive and finite."""
        cfg = {
            "openstreetmap_raster": SupervisionModalityConfig(
                task_type=SupervisionTaskType.BINARY_CLASSIFICATION,
                num_output_channels=30,
            ),
        }
        head = SupervisionHead(cfg, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE)
        pred = torch.randn(B, H_PIX, W_PIX, 1, 30)
        timestamps = torch.tensor([[1, 1, 2023]], dtype=torch.long).expand(B, -1, -1)
        osm = torch.randint(0, 2, (B, H_PIX, W_PIX, 1, 30)).float()
        batch = MaskedOlmoEarthSample(
            timestamps=timestamps,
            openstreetmap_raster=osm,
        )
        total_loss, per_mod = compute_supervision_loss(
            {"openstreetmap_raster": pred}, batch, head
        )
        assert total_loss.ndim == 0
        assert "openstreetmap_raster" in per_mod


class TestSupervisionHeadConfig:
    """Test SupervisionHeadConfig building."""

    def test_build(self) -> None:
        """Config builds a SupervisionHead with correct modality heads."""
        config = SupervisionHeadConfig(
            modality_configs={
                "worldcover": SupervisionModalityConfig(
                    task_type=SupervisionTaskType.CLASSIFICATION,
                    num_output_channels=11,
                    class_values=[
                        0.1,
                        0.2,
                        0.3,
                        0.4,
                        0.5,
                        0.6,
                        0.7,
                        0.8,
                        0.9,
                        0.95,
                        1.0,
                    ],
                ),
                "srtm": SupervisionModalityConfig(
                    task_type=SupervisionTaskType.REGRESSION,
                    num_output_channels=1,
                ),
            }
        )
        head = config.build(embedding_dim=D, max_patch_size=MAX_PATCH_SIZE)
        assert isinstance(head, SupervisionHead)
        assert "worldcover" in head.heads
        assert "srtm" in head.heads
        assert head.max_patch_size == MAX_PATCH_SIZE
        assert head.heads["worldcover"].out_features == MAX_PATCH_SIZE**2 * 11
        assert head.heads["srtm"].out_features == MAX_PATCH_SIZE**2 * 1

    def test_non_spatial_modality_head_size(self) -> None:
        """Non-spatial modality (latlon) head output is num_channels, not mps^2 * num_channels."""
        config = SupervisionHeadConfig(
            modality_configs={
                "latlon": SupervisionModalityConfig(
                    task_type=SupervisionTaskType.REGRESSION,
                    num_output_channels=NON_SPATIAL_CHANNELS,
                ),
            }
        )
        head = config.build(embedding_dim=D, max_patch_size=MAX_PATCH_SIZE)
        assert head.heads["latlon"].out_features == NON_SPATIAL_CHANNELS
        assert "latlon" in head._non_spatial_modalities

    def test_classification_requires_class_values(self) -> None:
        """Classification without class_values raises ValueError."""
        with pytest.raises(ValueError, match="class_values"):
            SupervisionModalityConfig(
                task_type=SupervisionTaskType.CLASSIFICATION,
                num_output_channels=11,
            )


def _dataset_normalize(modality: ModalitySpec, codes: list[int]) -> torch.Tensor:
    """Normalize raw codes through OlmoEarthDataset.normalize_image, as float32."""
    dataset = SimpleNamespace(
        normalizer_computed=Normalizer(Strategy.COMPUTED),
        normalizer_predefined=Normalizer(Strategy.PREDEFINED),
    )
    raw = np.array(codes, dtype=np.float32).reshape(-1, 1, 1, 1)
    normalized = OlmoEarthDataset.normalize_image(dataset, modality, raw)  # type: ignore[arg-type]
    return torch.from_numpy(normalized.astype(np.float32).ravel())


class TestClassCodes:
    """Raw class codes reach the classification loss as their own class."""

    WORLDCOVER_CODES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]

    def _loss_with_one_hot_pred(
        self,
        modality: ModalitySpec,
        codes: list[int],
        class_values: list[float],
        intended: list[int],
        class_match_tolerance: float | None = None,
    ) -> torch.Tensor:
        """Loss when pixel i (raw code codes[i]) is predicted as class intended[i]."""
        target = _dataset_normalize(modality, codes).reshape(1, -1, 1, 1, 1)
        pred = torch.full((1, len(codes), 1, 1, len(class_values)), -50.0)
        pred[0, torch.arange(len(codes)), 0, 0, torch.tensor(intended)] = 50.0
        return _classification_loss(
            pred,
            target,
            _build_valid_mask(target),
            torch.tensor(class_values),
            class_match_tolerance=class_match_tolerance,
        )

    @pytest.mark.parametrize(
        "modality,codes",
        [
            (Modality.WORLDCOVER, WORLDCOVER_CODES),
            # Every uint8 code, so any subset (such as a recipe's CDL list) also works.
            (Modality.CDL, list(range(256))),
        ],
    )
    def test_each_code_is_its_own_class(
        self, modality: ModalitySpec, codes: list[int]
    ) -> None:
        """Dataset normalization plus nearest-value lookup recovers each code's index."""
        class_values = normalize_class_codes(modality, codes)
        loss = self._loss_with_one_hot_pred(
            modality, codes, class_values, list(range(len(codes)))
        )
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_tolerance_ignores_worldcover_nodata(self) -> None:
        """Raw 0 is dropped from the loss instead of being matched to tree cover."""
        class_values = normalize_class_codes(Modality.WORLDCOVER, self.WORLDCOVER_CODES)
        tolerance = min(b - a for a, b in zip(class_values, class_values[1:])) / 2
        # Pixel 0 is nodata, predicted as the wrong class (bare, index 5). Without the
        # tolerance it counts as tree cover (index 0) and the loss is large.
        codes = [0, *self.WORLDCOVER_CODES]
        intended = [5, *range(len(self.WORLDCOVER_CODES))]
        loss = self._loss_with_one_hot_pred(
            Modality.WORLDCOVER, codes, class_values, intended, tolerance
        )
        assert loss.item() == pytest.approx(0.0, abs=1e-6)
        loss_no_tolerance = self._loss_with_one_hot_pred(
            Modality.WORLDCOVER, codes, class_values, intended
        )
        assert loss_no_tolerance.item() > 1.0

    def test_tolerance_traces_as_one_graph(self) -> None:
        """The tolerance adds no branch on the data (a host sync, a graph break)."""
        class_values = normalize_class_codes(Modality.WORLDCOVER, self.WORLDCOVER_CODES)
        target = _dataset_normalize(Modality.WORLDCOVER, [0, 10, 20]).reshape(
            1, -1, 1, 1, 1
        )
        pred = torch.randn(1, 3, 1, 1, len(class_values))
        torch._dynamo.reset()
        compiled = torch.compile(_classification_loss, fullgraph=True, backend="eager")
        loss = compiled(
            pred,
            target,
            _build_valid_mask(target),
            torch.tensor(class_values),
            class_match_tolerance=0.01,
        )
        assert torch.isfinite(loss)

    def test_tolerance_all_nodata_gives_zero_loss(self) -> None:
        """A WorldCover target that is all nodata gives a zero, finite loss."""
        class_values = normalize_class_codes(Modality.WORLDCOVER, self.WORLDCOVER_CODES)
        cfg = {
            "worldcover": SupervisionModalityConfig(
                task_type=SupervisionTaskType.CLASSIFICATION,
                num_output_channels=len(class_values),
                class_values=class_values,
                class_match_tolerance=0.01,
            ),
        }
        head = SupervisionHead(cfg, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE)
        batch = _make_batch_with_worldcover()
        nodata = _dataset_normalize(Modality.WORLDCOVER, [0])
        batch = batch._replace(
            worldcover=torch.full_like(batch.worldcover, nodata.item())
        )
        pred = torch.randn(B, H_PIX, W_PIX, 1, len(class_values), requires_grad=True)
        total_loss, per_mod = compute_supervision_loss(
            {"worldcover": pred}, batch, head
        )
        assert per_mod["worldcover"].item() == 0.0
        total_loss.backward()
        assert pred.grad is not None and torch.isfinite(pred.grad).all()


class TestBinaryClassificationBandMask:
    """Per-band masking of multi-band binary targets (WorldCereal nodata, #705)."""

    C = 3

    def _targets(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Random logits and 0/1 targets whose band 1 is nodata (-0.01) at ~30% of pixels."""
        generator = torch.Generator().manual_seed(0)
        pred = torch.randn(B, H_PIX, W_PIX, 1, self.C, generator=generator)
        target = torch.randint(
            0, 2, (B, H_PIX, W_PIX, 1, self.C), generator=generator
        ).float()
        nodata = torch.rand(B, H_PIX, W_PIX, 1, generator=generator) < 0.3
        target[..., 1][nodata] = -0.01
        return pred, target, nodata

    def test_band_valid_mask(self) -> None:
        """Negative values are invalid in their band only; MISSING_VALUE stays invalid."""
        target = torch.zeros(B, H_PIX, W_PIX, 1, self.C)
        target[0, 0, 0, 0, 1] = -0.01
        target[0, 0, 1, 0, :] = MISSING_VALUE
        mask = _build_band_valid_mask(target)
        assert mask.shape == target.shape
        assert mask[0, 0, 0, 0].tolist() == [True, False, True]
        assert not mask[0, 0, 1, 0].any()

    @pytest.mark.parametrize("pos_weight", [False, True])
    def test_nodata_band_keeps_other_bands(self, pos_weight: bool) -> None:
        """The loss covers every valid (pixel, band); pos_weight uses per-band rates."""
        pred, target, nodata = self._targets()
        valid = torch.ones_like(target, dtype=torch.bool)
        valid[..., 1] = ~nodata
        loss = _binary_classification_loss(
            pred,
            target,
            _build_band_valid_mask(target),
            pos_weight=pos_weight,
        )
        weights = None
        if pos_weight:
            rates = torch.stack(
                [target[..., c][valid[..., c]].mean() for c in range(self.C)]
            ).clamp(min=1e-3, max=1.0 - 1e-3)
            weights = (1.0 - rates) / rates
        elementwise = F.binary_cross_entropy_with_logits(
            pred, target.clamp(min=0), pos_weight=weights, reduction="none"
        )
        torch.testing.assert_close(loss, elementwise[valid].mean())

    @pytest.mark.parametrize("pos_weight", [False, True])
    def test_whole_pixel_missing_unchanged(self, pos_weight: bool) -> None:
        """With MISSING_VALUE over whole pixels, the per-band mask gives the old loss."""
        pred, target, nodata = self._targets()
        target = target.clamp(min=0)
        target[nodata] = MISSING_VALUE
        per_pixel = _binary_classification_loss(
            pred, target, _build_valid_mask(target), pos_weight=pos_weight
        )
        per_band = _binary_classification_loss(
            pred, target, _build_band_valid_mask(target), pos_weight=pos_weight
        )
        torch.testing.assert_close(per_pixel, per_band)

    def test_compute_supervision_loss_masks_per_band(self) -> None:
        """A band that is nodata everywhere is ignored without masking the other bands.

        No mask_negatives here: binary targets never use negative values as labels.
        """
        cfg = {
            "worldcereal": SupervisionModalityConfig(
                task_type=SupervisionTaskType.BINARY_CLASSIFICATION,
                num_output_channels=8,
                pos_weight=True,
            ),
        }
        head = SupervisionHead(cfg, embedding_dim=D, max_patch_size=MAX_PATCH_SIZE)
        generator = torch.Generator().manual_seed(1)
        pred = torch.randn(B, H_PIX, W_PIX, 1, 8, generator=generator)
        target = torch.randint(0, 2, (B, H_PIX, W_PIX, 1, 8), generator=generator)
        target = target.float()
        target[..., 4] = -0.01
        timestamps = torch.tensor([[1, 1, 2023]], dtype=torch.long).expand(B, -1, -1)
        batch = MaskedOlmoEarthSample(timestamps=timestamps, worldcereal=target)
        _, per_mod = compute_supervision_loss({"worldcereal": pred}, batch, head)
        expected = _binary_classification_loss(
            pred, target, _build_band_valid_mask(target), pos_weight=True
        )
        assert per_mod["worldcereal"] > 0
        torch.testing.assert_close(
            per_mod["worldcereal"].float(), expected.float(), rtol=1e-4, atol=1e-5
        )


class TestClassWeights:
    """Class-balanced classification loss (``class_weights``; default off)."""

    VALUES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]

    def _cfg(self, class_weights: list[float] | None) -> dict:
        return {
            "worldcover": SupervisionModalityConfig(
                task_type=SupervisionTaskType.CLASSIFICATION,
                num_output_channels=11,
                weight=0.1,
                class_values=self.VALUES,
                class_weights=class_weights,
            ),
        }

    def test_balance_weights_mean_one_and_capped(self) -> None:
        """Inverse frequency to the power, mean 1 over the pixels, capped, unseen max."""
        counts = np.array([1000.0, 100.0, 10.0, 1.0, 0.0])
        freq = counts / counts.sum()
        w = np.array(class_balance_weights(counts, power=0.5))
        assert (freq * w).sum() == pytest.approx(1.0)
        np.testing.assert_allclose(w[:4] / w[0], np.sqrt(1000.0 / counts[:4]))
        assert w[4] == pytest.approx(w[3])  # a class never seen gets the largest
        capped = np.array(class_balance_weights(counts, power=1.0, cap=3.0))
        assert capped.max() == pytest.approx(3.0)
        assert (freq * capped).sum() == pytest.approx(1.0)
        assert (np.diff(capped[:4]) >= 0).all()  # rarer never weighs less
        np.testing.assert_allclose(class_balance_weights(counts, power=0.0), 1.0)
        for bad in ({"power": -1.0}, {"power": 1.0, "cap": 0.5}):
            with pytest.raises(ValueError):
                class_balance_weights(counts, **bad)  # type: ignore[arg-type]

    def test_config_validation(self) -> None:
        """One weight per class, classification only."""
        with pytest.raises(ValueError):
            self._cfg([1.0] * 10)
        with pytest.raises(ValueError):
            SupervisionModalityConfig(
                task_type=SupervisionTaskType.REGRESSION,
                num_output_channels=1,
                class_weights=[1.0],
            )

    def test_weighted_loss_matches_manual_and_logs_unweighted(self) -> None:
        """Weighted CE = sum(w_y * ce) / n_valid; the plain CE is logged next to it."""
        torch.manual_seed(0)
        weights = [float(i + 1) for i in range(11)]
        head = SupervisionHead(
            self._cfg(weights), embedding_dim=D, max_patch_size=MAX_PATCH_SIZE
        )
        plain_head = SupervisionHead(
            self._cfg(None), embedding_dim=D, max_patch_size=MAX_PATCH_SIZE
        )
        pred = torch.randn(B, H_PIX, W_PIX, 1, 11)
        batch = _make_batch_with_worldcover()
        # Some missing pixels.
        wc = batch.worldcover.clone()  # type: ignore[union-attr]
        wc[0, :3] = MISSING_VALUE
        batch = batch._replace(worldcover=wc)
        total, per_mod = compute_supervision_loss({"worldcover": pred}, batch, head)
        plain_total, plain_mod = compute_supervision_loss(
            {"worldcover": pred}, batch, plain_head
        )
        target = (
            (wc[..., 0, 0].unsqueeze(-1) - torch.tensor(self.VALUES)).abs().argmin(-1)
        )
        valid = wc[..., 0, 0] != MISSING_VALUE
        ce = F.cross_entropy(
            pred.reshape(-1, 11), target.reshape(-1), reduction="none"
        ).reshape(valid.shape)
        w = torch.tensor(weights)[target]
        expected = (ce * w)[valid].sum() / valid.sum()
        assert per_mod["worldcover"].item() == pytest.approx(expected.item(), rel=1e-5)
        assert total.item() == pytest.approx(0.1 * expected.item(), rel=1e-5)
        assert per_mod["worldcover_unweighted"].item() == pytest.approx(
            ce[valid].mean().item(), rel=1e-5
        )
        assert plain_mod["worldcover"].item() == pytest.approx(
            per_mod["worldcover_unweighted"].item(), rel=1e-6
        )
        # Off: no extra metric, the loss as before.
        assert set(plain_mod) == {"worldcover"}
        assert plain_total.item() == pytest.approx(
            0.1 * ce[valid].mean().item(), rel=1e-5
        )

    def test_unit_weights_equal_unweighted(self) -> None:
        """All-ones weights give exactly the unweighted loss."""
        torch.manual_seed(1)
        pred = torch.randn(B, H_PIX, W_PIX, 1, 11)
        target = _make_batch_with_worldcover().worldcover
        assert target is not None
        args = (pred, target, _build_valid_mask(target), torch.tensor(self.VALUES))
        torch.testing.assert_close(
            _classification_loss(*args, class_weights=torch.ones(11)),
            _classification_loss(*args),
        )

    def test_weights_are_not_in_the_state_dict(self) -> None:
        """Checkpoints keep the same keys with or without class weights."""
        weighted = SupervisionHead(
            self._cfg([2.0] * 11), embedding_dim=D, max_patch_size=MAX_PATCH_SIZE
        )
        plain = SupervisionHead(
            self._cfg(None), embedding_dim=D, max_patch_size=MAX_PATCH_SIZE
        )
        assert set(weighted.state_dict()) == set(plain.state_dict())
        assert weighted.get_class_weights("worldcover") is not None
        assert plain.get_class_weights("worldcover") is None
        weighted.load_state_dict(plain.state_dict())
