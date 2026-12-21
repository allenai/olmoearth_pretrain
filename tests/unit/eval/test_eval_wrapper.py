"""Unit tests for eval wrapper."""

from types import SimpleNamespace

import pytest
import torch

from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.evals.datasets.configs import TaskType
from olmoearth_pretrain.evals.eval_wrapper import (
    EvalWrapper,
    OlmoEarthEvalWrapper,
    reflect_pad_to_patch_multiple,
)
from olmoearth_pretrain.nn.pooling import PoolingType


class TestExtractCenterToken:
    """Tests for _extract_center_token static method."""

    def test_odd_spatial_dims(self) -> None:
        """Get center token for odd dimensions."""
        B, H, W, D = 2, 7, 7, 64
        x = torch.randn(B, H, W, D)
        result = EvalWrapper._extract_center_token(x)
        assert result.shape == (B, D)
        assert torch.equal(result, x[:, 3, 3, :])

    def test_even_spatial_dims(self) -> None:
        """Get bottom-right of center for even dimensions."""
        B, H, W, D = 2, 8, 8, 64
        x = torch.randn(B, H, W, D)
        result = EvalWrapper._extract_center_token(x)
        assert result.shape == (B, D)
        assert torch.equal(result, x[:, 4, 4, :])

    def test_non_square(self) -> None:
        """Correct center for non-square dimensions."""
        B, H, W, D = 3, 4, 6, 32
        x = torch.randn(B, H, W, D)
        result = EvalWrapper._extract_center_token(x)
        assert result.shape == (B, D)
        assert torch.equal(result, x[:, 2, 3, :])


class TestPoolLocationTokens:
    """Tests for the AttentionPooler eval embedding."""

    GRID = (4, 4)
    DIM = 8

    def _wrapper(
        self, task_type: TaskType, use_center_token: bool
    ) -> OlmoEarthEvalWrapper:
        return OlmoEarthEvalWrapper(
            model=SimpleNamespace(),  # type: ignore[arg-type]
            task_type=task_type,
            patch_size=1,
            pooling_type=PoolingType.MEAN,
            use_center_token=use_center_token,
        )

    def _location_tokens(self, batch: int = 2) -> torch.Tensor:
        n_h, n_w = self.GRID
        return torch.randn(batch, n_h, n_w, self.DIM)

    def test_center_token_takes_center_cell(self) -> None:
        """Center-pixel classification keeps only the center location token, not the mean."""
        wrapper = self._wrapper(TaskType.CLASSIFICATION, use_center_token=True)
        location_tokens = self._location_tokens()
        out = wrapper._pool_location_tokens({"location_tokens": location_tokens})
        n_h, n_w = self.GRID
        expected = location_tokens[:, n_h // 2, n_w // 2, :]
        assert out.shape == (location_tokens.shape[0], self.DIM)
        assert torch.equal(out, expected)

    def test_classification_without_center_token_pools(self) -> None:
        """Window-level classification still averages the whole grid."""
        wrapper = self._wrapper(TaskType.CLASSIFICATION, use_center_token=False)
        location_tokens = self._location_tokens()
        out = wrapper._pool_location_tokens({"location_tokens": location_tokens})
        assert out.shape == (location_tokens.shape[0], self.DIM)
        assert torch.allclose(out, location_tokens.mean(dim=(1, 2)))

    def test_segmentation_keeps_grid(self) -> None:
        """Dense tasks get the coarse spatial map."""
        wrapper = self._wrapper(TaskType.SEGMENTATION, use_center_token=False)
        location_tokens = self._location_tokens()
        out = wrapper._pool_location_tokens({"location_tokens": location_tokens})
        assert out.shape == (location_tokens.shape[0], *self.GRID, self.DIM)

    def test_center_token_rejected_for_segmentation(self) -> None:
        """The existing guard still forbids center-token dense tasks."""
        with pytest.raises(ValueError, match="use_center_token"):
            self._wrapper(TaskType.SEGMENTATION, use_center_token=True)


class TestPoolStudentLocationTokens:
    """Tests for probing the detached low-dim student projection."""

    GRID = (4, 4)
    DIM = 16
    PROJ_DIM = 8

    def _wrapper(
        self,
        task_type: TaskType = TaskType.SEGMENTATION,
        eval_student_dim: int | None = None,
        eval_on_student_location_tokens: bool = True,
        eval_on_encoder_tokens: bool = False,
    ) -> OlmoEarthEvalWrapper:
        return OlmoEarthEvalWrapper(
            # An AttentionPooler model with a student, which the constructor now checks for.
            model=SimpleNamespace(use_attention_pooler=True),  # type: ignore[arg-type]
            task_type=task_type,
            patch_size=1,
            pooling_type=PoolingType.MEAN,
            eval_on_student_location_tokens=eval_on_student_location_tokens,
            eval_on_encoder_tokens=eval_on_encoder_tokens,
            eval_student_dim=eval_student_dim,
        )

    def _encoder_output(self, batch: int = 2) -> dict[str, torch.Tensor]:
        n_h, n_w = self.GRID
        return {
            "location_tokens": torch.randn(batch, n_h, n_w, self.DIM),
            "student_location_tokens": torch.randn(batch, n_h, n_w, self.PROJ_DIM),
        }

    def test_projected_grid_for_segmentation(self) -> None:
        """Dense tasks get the student grid at the student width."""
        wrapper = self._wrapper()
        out = wrapper._pool_location_tokens(self._encoder_output())
        assert out.shape == (2, *self.GRID, self.PROJ_DIM)

    def test_projection_dim_takes_matryoshka_prefix(self) -> None:
        """eval_student_dim slices the first d dims of the student."""
        wrapper = self._wrapper(eval_student_dim=4)
        encoder_output = self._encoder_output()
        out = wrapper._pool_location_tokens(encoder_output)
        assert out.shape == (2, *self.GRID, 4)
        expected = encoder_output["student_location_tokens"][..., :4]
        assert torch.equal(out, expected)

    def test_missing_projection_raises(self) -> None:
        """A model without the student cannot be probed on it."""
        wrapper = self._wrapper()
        with pytest.raises(ValueError, match="student_dims"):
            wrapper._pool_location_tokens(
                {"location_tokens": torch.randn(2, 16, self.DIM)}
            )

    def test_projected_and_encoder_tokens_mutually_exclusive(self) -> None:
        """Both opt-outs at once are contradictory."""
        with pytest.raises(ValueError, match="mutually"):
            self._wrapper(eval_on_encoder_tokens=True)

    def test_projection_dim_requires_projected_flag(self) -> None:
        """A prefix width without the projected-location_tokens flag is rejected."""
        with pytest.raises(ValueError, match="eval_on_student_location_tokens"):
            self._wrapper(eval_student_dim=4, eval_on_student_location_tokens=False)


class TestReflectPadToPatchMultiple:
    """Windows that are not a multiple of the patch size (ps6 on 32 / 64 px)."""

    @staticmethod
    def _sample(size: int = 32, batch: int = 2) -> MaskedOlmoEarthSample:
        s2 = torch.randn(batch, size, size, 3, 12)
        return MaskedOlmoEarthSample(
            timestamps=torch.zeros(batch, 3, 3, dtype=torch.long),
            sentinel2_l2a=s2,
            sentinel2_l2a_mask=torch.zeros(batch, size, size, 3, 3, dtype=torch.long),
            latlon=torch.randn(batch, 2),
            latlon_mask=torch.zeros(batch, 1, dtype=torch.long),
        )

    def test_multiple_is_untouched(self) -> None:
        """A window that already divides is returned as is."""
        sample = self._sample(32)
        padded, window = reflect_pad_to_patch_multiple(sample, 8)
        assert window is None
        assert padded is sample

    @pytest.mark.parametrize("size, padded_size, offset", [(32, 36, 2), (64, 66, 1)])
    def test_pads_spatial_modalities(
        self, size: int, padded_size: int, offset: int
    ) -> None:
        """Spatial data and masks are reflect-padded; the rest is kept."""
        sample = self._sample(size)
        padded, window = reflect_pad_to_patch_multiple(sample, 6)
        assert window == (offset, offset, size, size)
        assert padded.sentinel2_l2a.shape[1:3] == (padded_size, padded_size)
        assert padded.sentinel2_l2a_mask.shape[1:3] == (padded_size, padded_size)
        assert padded.latlon is sample.latlon
        inner = padded.sentinel2_l2a[:, offset : offset + size, offset : offset + size]
        assert torch.equal(inner, sample.sentinel2_l2a)
        expected = torch.nn.functional.pad(
            sample.sentinel2_l2a.permute(0, 3, 4, 1, 2).flatten(1, 2),
            (offset, padded_size - size - offset) * 2,
            mode="reflect",
        )
        assert torch.equal(
            padded.sentinel2_l2a.permute(0, 3, 4, 1, 2).flatten(1, 2), expected
        )

    def test_wrapper_queries_only_the_window(self) -> None:
        """The wrapper pads, asks for the window's location tokens and returns them."""
        calls: dict = {}

        class FakeEncoder(torch.nn.Module):
            use_attention_pooler = True

            def forward(self, sample, **kwargs):  # type: ignore[no-untyped-def]
                calls.update(kwargs, shape=sample.sentinel2_l2a.shape)
                _, _, n_h, n_w = kwargs["location_query_window"]
                return {"location_tokens": torch.randn(2, n_h, n_w, 8)}

        wrapper = OlmoEarthEvalWrapper(
            model=FakeEncoder(),
            task_type=TaskType.SEGMENTATION,
            patch_size=6,
            pooling_type=PoolingType.MEAN,
            location_query_patch_size=1,
        )
        emb, _ = wrapper(self._sample(32), torch.zeros(2, 32, 32))
        assert calls["shape"][1:3] == (36, 36)
        assert calls["location_query_window"] == (2, 2, 32, 32)
        assert calls["fast_pass"] is True
        assert emb.shape == (2, 32, 32, 8)

    def test_wrapper_rejects_token_grid(self) -> None:
        """Without per-pixel location tokens the padded window cannot be cropped."""
        wrapper = OlmoEarthEvalWrapper(
            model=SimpleNamespace(use_attention_pooler=True),  # type: ignore[arg-type]
            task_type=TaskType.SEGMENTATION,
            patch_size=6,
            pooling_type=PoolingType.MEAN,
        )
        with pytest.raises(ValueError, match="not a multiple of patch size"):
            wrapper(self._sample(32), torch.zeros(2, 32, 32))
