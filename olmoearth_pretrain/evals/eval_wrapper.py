"""Eval wrapper contract to be able to run evals on a model."""

from logging import getLogger
from typing import Any

import torch
from einops import rearrange, reduce
from torch import nn

from olmoearth_pretrain._compat import deprecated_class_alias as _deprecated_class_alias
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.evals.datasets.configs import TaskType
from olmoearth_pretrain.evals.models import (
    AnySat,
    Clay,
    Croma,
    DINOv3,
    GalileoWrapper,
    Panopticon,
    PrecomputedEmbedding,
    PrestoWrapper,
    PrithviV2,
    Satlas,
    Terramind,
    Tessera,
)
from olmoearth_pretrain.nn.flexi_vit import (
    FlexiVitBase,
    TokensAndMasks,
)
from olmoearth_pretrain.nn.pooled_modality_predictor import EncodeEarlyAttnPool
from olmoearth_pretrain.nn.pooling import PoolingType, pool_unmasked_tokens
from olmoearth_pretrain.nn.st_model import STBase
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample, MaskValue

logger = getLogger(__name__)


def _reflect_index(size: int, before: int, after: int, device: Any) -> torch.Tensor:
    """Indices of a ``size``-long axis reflect-padded by ``before`` / ``after``."""
    idx = torch.arange(-before, size + after, device=device).abs()
    return torch.where(idx >= size, 2 * (size - 1) - idx, idx)


def reflect_pad_to_patch_multiple(
    sample: MaskedOlmoEarthSample, patch_size: int
) -> tuple[MaskedOlmoEarthSample, tuple[int, int, int, int] | None]:
    """Reflect-pad the spatial modalities so the window is a multiple of the patch size.

    For fixed patch sizes that do not divide the task windows (ps6 on 32 / 64 px
    windows -> 36 / 66). The padding is split evenly between the two sides. Masks are
    padded the same way, so padded pixels stay visible and the fast pass is kept.

    Returns:
        The padded sample and ``(top, left, height, width)`` of the original window
        inside it, in pixels; ``(sample, None)`` if no padding is needed.
    """
    spatial = {
        key: val
        for key, val in sample.as_dict(include_nones=False).items()
        if key != "timestamps"
        and Modality.get(sample.get_unmasked_modality_name(key)).is_spatial
    }
    sizes = {(val.shape[1], val.shape[2]) for val in spatial.values()}
    if len(sizes) != 1:
        if all(h % patch_size == 0 and w % patch_size == 0 for h, w in sizes):
            return sample, None
        raise ValueError(
            f"cannot pad to a multiple of patch size {patch_size}: spatial modalities "
            f"have sizes {sorted(sizes)}"
        )
    height, width = next(iter(sizes))
    pad_h, pad_w = -height % patch_size, -width % patch_size
    if pad_h == 0 and pad_w == 0:
        return sample, None
    top, left = pad_h // 2, pad_w // 2
    updates = {}
    for key, val in spatial.items():
        rows = _reflect_index(height, top, pad_h - top, val.device)
        cols = _reflect_index(width, left, pad_w - left, val.device)
        updates[key] = val.index_select(1, rows).index_select(2, cols)
    return sample._replace(**updates), (top, left, height, width)


class EvalWrapper:
    """Base class for eval wrappers.

    This is the common interface to run our evals on any model
    """

    def __init__(
        self,
        model: nn.Module,
        task_type: TaskType,
        patch_size: int,
        pooling_type: PoolingType,
        concat_features: bool = False,
        use_pooled_tokens: bool = False,
        eval_on_encoder_tokens: bool = False,
        eval_on_student_location_tokens: bool = False,
        eval_student_dim: int | None = None,
        use_center_token: bool = False,
        location_query_patch_size: int | None = None,
    ):
        """Initialize the eval wrapper.

        Args:
            model: The model to evaluate.
            task_type: The type of task to evaluate.
            patch_size: The patch size to use for the model.
            pooling_type: The pooling type to use for the model.
            concat_features: Whether to concatenate features across modalities.
            use_pooled_tokens: Whether to use pooled tokens.
            eval_on_encoder_tokens: If True and the model has an AttentionPooler,
                probe the pooled encoder patch tokens instead of the location tokens.
                No effect when the model has no AttentionPooler (encoder tokens are
                always used in that case).
            eval_on_student_location_tokens: If True and the model has a detached student
                projection (``attention_pooler_config.student_dims``), probe the low-dim
                ``student_location_tokens`` instead of the location-token grid -- the same run
                can then be evaluated at both widths. Mutually exclusive with
                eval_on_encoder_tokens.
            eval_student_dim: With ``eval_on_student_location_tokens``, probe only the
                first ``eval_student_dim`` dims of the student (a Matryoshka
                prefix, e.g. 64 of a [128, 64] student). None (default) probes the
                full student width.
            use_center_token: Whether to use the center spatial patch embedding instead
                of pooling across all patches for classification tasks.
            location_query_patch_size: For OlmoEarth models with an AttentionPooler, pixels per location query
                along each side (must divide ``patch_size``; 1 = per-pixel location queries).
                None = one location query per token. Other models ignore it.
        """
        super().__init__()
        self.model = model
        self.task_type = task_type
        self.patch_size = patch_size
        self.pooling_type = pooling_type
        self.concat_features = concat_features
        # SEGMENTATION and (dense) REGRESSION keep the spatial grid for per-pixel
        # heads. CLASSIFICATION and WINDOW_REGRESSION are per-sample, so they pool
        # over space to a single (B, D) embedding.
        self.spatial_pool = task_type in (
            TaskType.SEGMENTATION,
            TaskType.PER_PIXEL_REGRESSION,
        )
        self.use_pooled_tokens = use_pooled_tokens
        self.eval_on_encoder_tokens = eval_on_encoder_tokens
        self.eval_on_student_location_tokens = eval_on_student_location_tokens
        self.eval_student_dim = eval_student_dim
        self.use_center_token = use_center_token
        self.location_query_patch_size = location_query_patch_size
        if self.eval_on_student_location_tokens and self.eval_on_encoder_tokens:
            raise ValueError(
                "eval_on_student_location_tokens and eval_on_encoder_tokens are mutually "
                "exclusive (projected location_tokens only exist under the bottleneck)"
            )
        if (
            self.eval_student_dim is not None
            and not self.eval_on_student_location_tokens
        ):
            raise ValueError(
                "eval_student_dim requires eval_on_student_location_tokens=True"
            )
        if self.eval_on_student_location_tokens and not getattr(
            self.model, "use_attention_pooler", False
        ):
            raise ValueError(
                "eval_on_student_location_tokens set to True but the model has no attention_pooler"
            )
        if self.use_center_token and self.spatial_pool:
            raise ValueError(
                "use_center_token is only supported for classification tasks, "
                "not segmentation (spatial_pool=True)"
            )
        if self.use_pooled_tokens:
            assert isinstance(self.model, EncodeEarlyAttnPool), (
                "Pooled tokens are only supported for EncodeEarlyAttnPool"
            )

    @property
    def device(self) -> torch.device:
        """Get the device of the model."""
        dev = getattr(self.model, "device", None)

        if isinstance(dev, torch.device):
            return dev

        if isinstance(dev, str):
            return torch.device(dev)

        # For FSDP wrapped models, fall back to device of model parameters
        return next(self.model.parameters()).device

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access to the underlying model if the attribute is not found on the wrapper."""
        return getattr(self.model, name)

    @staticmethod
    def _extract_center_token(spatial_embeddings: torch.Tensor) -> torch.Tensor:
        """Extract the center spatial patch embedding.

        Args:
            spatial_embeddings: Tensor of shape (B, H, W, D).

        Returns:
            Tensor of shape (B, D) from the center patch.
        """
        H, W = spatial_embeddings.shape[1], spatial_embeddings.shape[2]
        return spatial_embeddings[:, H // 2, W // 2, :]

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        raise NotImplementedError("Subclasses must implement this method")


class OlmoEarthEvalWrapper(EvalWrapper):
    """Wrapper for OlmoEarth Pretrain models."""

    @staticmethod
    def _has_missing_tokens(masked_olmoearth_sample: MaskedOlmoEarthSample) -> bool:
        for name, value in masked_olmoearth_sample.as_dict().items():
            if name.endswith("_mask") and value is not None:
                if (value == MaskValue.MISSING.value).any():
                    return True
        return False

    def _pool_location_tokens(self, encoder_output: dict[str, Any]) -> torch.Tensor:
        """Pool the location tokens into the eval embedding.

        For spatial tasks (segmentation/regression) the grid is returned as a coarse
        ``[B, n_h, n_w, D]`` spatial map for the downstream head to upsample. For
        center-pixel classification (``use_center_token``) only the center cell is kept,
        matching the non-bottleneck path -- the label describes the center pixel, so
        averaging the whole window would mix in unlabeled context. Otherwise the
        location tokens are pooled across the grid to ``[B, D]``.

        With ``eval_on_student_location_tokens`` the low-dim detached student
        (``student_location_tokens``) is probed instead of the location-token grid; it shares
        the location tokens' grid layout, so the pooling is identical.
        ``eval_student_dim`` keeps only the first d dims (a Matryoshka prefix).
        """
        if self.eval_on_student_location_tokens:
            if "student_location_tokens" not in encoder_output:
                raise ValueError(
                    "eval_on_student_location_tokens requires a model with "
                    "attention_pooler_config.student_dims (no student_location_tokens in the encoder "
                    "output)"
                )
            grid = encoder_output["student_location_tokens"]  # [B, n_h, n_w, d]
            if self.eval_student_dim is not None:
                grid = grid[..., : self.eval_student_dim]
        else:
            grid = encoder_output["location_tokens"]  # [B, n_h, n_w, D]
        if self.spatial_pool:
            return grid
        if self.use_center_token:
            return self._extract_center_token(grid)
        return reduce(grid, "b h w d -> b d", self.pooling_type)

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        # Only forwarded when set, so encoders without the argument keep working.
        location_query_kwargs = (
            {"location_query_patch_size": self.location_query_patch_size}
            if self.location_query_patch_size is not None
            else {}
        )
        if not self.use_pooled_tokens:
            masked_olmoearth_sample, window = reflect_pad_to_patch_multiple(
                masked_olmoearth_sample, self.patch_size
            )
            if window is not None:
                # Location tokens only on the original window's pixels. The patch
                # tokens (eval_on_encoder_tokens) have no such crop.
                step = self.location_query_patch_size
                if (
                    step is None
                    or self.eval_on_encoder_tokens
                    or any(v % step != 0 for v in window)
                ):
                    raise ValueError(
                        f"a window that is not a multiple of patch size "
                        f"{self.patch_size} needs location tokens with a "
                        f"location_query_patch_size dividing the window and its "
                        f"padding (window {window}, location_query_patch_size {step})"
                    )
                location_query_kwargs["location_query_window"] = tuple(
                    v // step for v in window
                )
            fast_pass = not self._has_missing_tokens(masked_olmoearth_sample)
            encoder_output = self.model(
                masked_olmoearth_sample,
                patch_size=self.patch_size,
                fast_pass=fast_pass,
                **location_query_kwargs,
            )
            # Per-block token dicts when the encoder's capture_block_outputs is set
            # (FT multi-level head, finetune/multilevel_head.py); None otherwise.
            self.last_intermediates = encoder_output.get(
                "intermediate_tokens_and_masks"
            )
            if (
                not self.eval_on_encoder_tokens
                and getattr(self.model, "use_attention_pooler", False)
                and "location_tokens" in encoder_output
            ):
                # AttentionPooler: probe the location-token grid (the model's compressed,
                # spatially-anchored representation), not the per-modality patch tokens.
                # Opt out with eval_on_encoder_tokens to fall through to the patch tokens.
                batch_embeddings = self._pool_location_tokens(encoder_output)
            else:
                if self.eval_on_student_location_tokens:
                    raise ValueError(
                        "eval_on_student_location_tokens set to True but the model has set "
                        "use_attention_pooler=False or doesn't have location_tokens in the encoder output"
                    )
                tokens_and_masks: TokensAndMasks = encoder_output[
                    "tokens_and_masks"
                ]  # (bsz, dim)
                # Concat features across modalities in space averaged across time
                if self.use_center_token:
                    # Get spatial embeddings (B, H, W, D) then take center patch
                    batch_embeddings = pool_unmasked_tokens(
                        tokens_and_masks,
                        self.pooling_type,
                        spatial_pooling=True,
                        concat_features=self.concat_features,
                    )
                    batch_embeddings = self._extract_center_token(batch_embeddings)
                else:
                    batch_embeddings = pool_unmasked_tokens(
                        tokens_and_masks,
                        self.pooling_type,
                        spatial_pooling=self.spatial_pool,
                        concat_features=self.concat_features,
                    )
        else:
            pooled_tokens_dict = self.model(
                masked_olmoearth_sample,
                patch_size=self.patch_size,
                fast_pass=True,
                **location_query_kwargs,
            )["pooled_tokens_and_masks"]
            pooled_tokens = pooled_tokens_dict["modality_pooled_tokens"]
            # spatial pool is true means we want to keep the spatial dimensions
            # so here we just need to pool across time
            logger.info(f"pooled tokens shape in eval wrapper: {pooled_tokens.shape}")

            if self.spatial_pool:
                # B H W T C
                if pooled_tokens.shape[1] == 1 and pooled_tokens.ndim == 3:
                    # unsqueeze to get a W H C T
                    pooled_tokens = pooled_tokens.unsqueeze(1)
                pooled_tokens = reduce(
                    pooled_tokens, "b h w ... d -> b h w d", self.pooling_type
                )
            elif self.use_center_token:
                # Pool time but keep spatial, then take center patch
                if pooled_tokens.shape[1] == 1 and pooled_tokens.ndim == 3:
                    pooled_tokens = pooled_tokens.unsqueeze(1)
                pooled_tokens = reduce(
                    pooled_tokens, "b h w ... d -> b h w d", self.pooling_type
                )
                pooled_tokens = self._extract_center_token(pooled_tokens)
            else:
                # Take the mean of all dims except the first and last
                pooled_tokens = reduce(
                    pooled_tokens, "b ... d -> b d", self.pooling_type
                )
            batch_embeddings = pooled_tokens
        return batch_embeddings, labels


HeliosEvalWrapper = _deprecated_class_alias(
    OlmoEarthEvalWrapper, "helios.evals.eval_wrapper.HeliosEvalWrapper"
)


class TerramindEvalWrapper(EvalWrapper):
    """Wrapper for Terramind models."""

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        spatial_pool = self.spatial_pool or self.use_center_token
        batch_embeddings = self.model(
            masked_olmoearth_sample,
            pooling=self.pooling_type,
            spatial_pool=spatial_pool,
        )
        if self.use_center_token:
            batch_embeddings = self._extract_center_token(batch_embeddings)
        return batch_embeddings, labels


class PanopticonEvalWrapper(EvalWrapper):
    """Wrapper for Panopticon models."""

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        if self.spatial_pool or self.use_center_token:
            # Intermediate features are not yet working because of some bug internal to the model
            batch_embeddings = self.model.forward_features(
                masked_olmoearth_sample, pooling=self.pooling_type
            )
            if self.use_center_token:
                batch_embeddings = self._extract_center_token(batch_embeddings)
        else:
            batch_embeddings = self.model(
                masked_olmoearth_sample, pooling=self.pooling_type
            )
        return batch_embeddings, labels


class GalileoEvalWrapper(EvalWrapper):
    """Wrapper for Galileo models."""

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        spatial_pool = self.spatial_pool or self.use_center_token
        embeddings = self.model(
            masked_olmoearth_sample,
            pooling=self.pooling_type,
            spatial_pool=spatial_pool,
        )
        if self.use_center_token:
            embeddings = self._extract_center_token(embeddings)
        return embeddings, labels


class AnySatEvalWrapper(EvalWrapper):
    """Wrapper for AnySat model."""

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        spatial_pool = self.spatial_pool or self.use_center_token
        embeddings = self.model(
            masked_olmoearth_sample,
            pooling=self.pooling_type,
            spatial_pool=spatial_pool,
        )
        if self.use_center_token:
            embeddings = self._extract_center_token(embeddings)
            return embeddings, labels
        if is_train and (self.task_type == TaskType.SEGMENTATION):
            # this is a special case for AnySat. Since it outputs per-pixel embeddings,
            # we subsample training pixels to keep the memory requirements reasonable.
            # From https://arxiv.org/abs/2502.09356:
            # """
            # for semantic segmentation, the AnySat features are per-pixel
            # instead of per-patch. For comparable training cost, we sam-
            # ple 6.25% of its pixel features per image when training, but
            # evaluate with all pixel features when testing. We confirmed
            # the fairness of this evaluation with the the AnySat authors
            # by personal communication.
            # """
            subsample_by = 1 / 16
            embeddings = rearrange(embeddings, "b h w d -> b (h w) d")
            labels = rearrange(labels, "b h w -> b (h w)")

            assert embeddings.shape[1] == labels.shape[1]
            num_tokens = embeddings.shape[1]
            num_tokens_to_keep = int(num_tokens * subsample_by)
            sampled_indices = torch.randperm(num_tokens)[:num_tokens_to_keep]
            embeddings = embeddings[:, sampled_indices]
            labels = labels[:, sampled_indices]

            new_hw = int(num_tokens_to_keep**0.5)
            # reshape to h w
            embeddings = rearrange(
                embeddings, "b (h w) d -> b h w d", h=new_hw, w=new_hw
            )
            labels = rearrange(labels, "b (h w) -> b h w", h=new_hw, w=new_hw)
        return embeddings, labels


class PrithviV2EvalWrapper(EvalWrapper):
    """Wrapper for PrithviV2 model."""

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        spatial_pool = self.spatial_pool or self.use_center_token
        embeddings = self.model(
            masked_olmoearth_sample,
            pooling=self.pooling_type,
            spatial_pool=spatial_pool,
        )
        if self.use_center_token:
            embeddings = self._extract_center_token(embeddings)
        return embeddings, labels


class ClayEvalWrapper(EvalWrapper):
    """Wrapper for Clay models."""

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        spatial_pool = self.spatial_pool or self.use_center_token
        batch_embeddings = self.model(
            masked_olmoearth_sample,
            pooling=self.pooling_type,
            spatial_pool=spatial_pool,
        )
        if self.use_center_token:
            batch_embeddings = self._extract_center_token(batch_embeddings)
        return batch_embeddings, labels


class CromaEvalWrapper(EvalWrapper):
    """Wrapper for Croma models."""

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        spatial_pool = self.spatial_pool or self.use_center_token
        batch_embeddings = self.model(
            masked_olmoearth_sample,
            pooling=self.pooling_type,
            spatial_pool=spatial_pool,
        )
        if self.use_center_token:
            batch_embeddings = self._extract_center_token(batch_embeddings)
        return batch_embeddings, labels


class PrestoEvalWrapper(EvalWrapper):
    """Wrapper for Presto model."""

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        spatial_pool = self.spatial_pool or self.use_center_token
        batch_embeddings = self.model(
            masked_olmoearth_sample,
            pooling=self.pooling_type,
            spatial_pool=spatial_pool,
        )
        if self.use_center_token:
            batch_embeddings = self._extract_center_token(batch_embeddings)
        return batch_embeddings, labels


class DINOv3EvalWrapper(EvalWrapper):
    """Wrapper for DINOv3 models."""

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        # i need to do the apply imagenet normalizer thing in here
        if self.spatial_pool or self.use_center_token:
            # Intermediate features are not yet working because of some bug internal to the model
            batch_embeddings = self.model.forward_features(
                masked_olmoearth_sample,
                pooling=self.pooling_type,
            )
            if self.use_center_token:
                batch_embeddings = self._extract_center_token(batch_embeddings)
        else:
            # should this call model ditectly
            batch_embeddings = self.model(
                masked_olmoearth_sample,
                pooling=self.pooling_type,
            )
        return batch_embeddings, labels


class SatlasEvalWrapper(EvalWrapper):
    """Wrapper for Satlas models."""

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        spatial_pool = self.spatial_pool or self.use_center_token
        batch_embeddings = self.model(
            masked_olmoearth_sample,
            pooling=self.pooling_type,
            spatial_pool=spatial_pool,
        )
        if self.use_center_token:
            batch_embeddings = self._extract_center_token(batch_embeddings)
        return batch_embeddings, labels


class PrecomputedEmbeddingEvalWrapper(EvalWrapper):
    """Wrapper for precomputed embedding products (e.g. AlphaEarth/GSE).

    The "model" reads embeddings baked into the sample as a data modality, so
    this wrapper only handles the shared pooling/center-token conventions.
    """

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the precomputed embeddings carried by the sample."""
        spatial_pool = self.spatial_pool or self.use_center_token
        batch_embeddings = self.model(
            masked_olmoearth_sample,
            pooling=self.pooling_type,
            spatial_pool=spatial_pool,
        )
        if self.use_center_token:
            batch_embeddings = self._extract_center_token(batch_embeddings)
        return batch_embeddings, labels


class TesseraEvalWrapper(EvalWrapper):
    """Wrapper for Tessera models."""

    def __call__(
        self,
        masked_olmoearth_sample: MaskedOlmoEarthSample,
        labels: torch.Tensor,
        is_train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model produces the embedding specified by initialization."""
        spatial_pool = self.spatial_pool or self.use_center_token
        batch_embeddings = self.model(
            masked_olmoearth_sample,
            pooling=self.pooling_type,
            spatial_pool=spatial_pool,
        )
        if self.use_center_token:
            batch_embeddings = self._extract_center_token(batch_embeddings)
        return batch_embeddings, labels


def get_eval_wrapper(model: nn.Module, **kwargs: Any) -> EvalWrapper:
    """Factory function to get the appropriate eval wrapper for a given model.

    Args:
        model: The model to evaluate.
        **kwargs: Additional keyword arguments.

    Returns:
        The appropriate eval wrapper for the given model.
    """
    if isinstance(model, FlexiVitBase) or isinstance(model, STBase):
        logger.info("Using OlmoEarthEvalWrapper")
        return OlmoEarthEvalWrapper(model=model, **kwargs)
    elif isinstance(model, Panopticon):
        logger.info("Using PanopticonEvalWrapper")
        return PanopticonEvalWrapper(model=model, **kwargs)
    elif isinstance(model, DINOv3):
        logger.info("Using DINOv3EvalWrapper")
        return DINOv3EvalWrapper(model=model, **kwargs)
    elif isinstance(model, Croma):
        logger.info("Using CromaEvalWrapper")
        return CromaEvalWrapper(model=model, **kwargs)
    elif isinstance(model, Clay):
        logger.info("Using ClayEvalWrapper")
        return ClayEvalWrapper(model=model, **kwargs)
    elif isinstance(model, GalileoWrapper):
        logger.info("Using GalileoEvalWrapper")
        return GalileoEvalWrapper(model=model, **kwargs)
    elif isinstance(model, Terramind):
        logger.info("Using TerramindEvalWrapper")
        return TerramindEvalWrapper(model=model, **kwargs)
    elif isinstance(model, PrestoWrapper):
        logger.info("Using PrestoEvalWrapper")
        return PrestoEvalWrapper(model=model, **kwargs)
    elif isinstance(model, AnySat):
        logger.info("Using AnySatEvalWrapper")
        return AnySatEvalWrapper(model=model, **kwargs)
    elif isinstance(model, Satlas):
        logger.info("Using SatlasEvalWrapper")
        return SatlasEvalWrapper(model=model, **kwargs)
    elif isinstance(model, Tessera):
        logger.info("Using TesseraEvalWrapper")
        return TesseraEvalWrapper(model=model, **kwargs)
    elif isinstance(model, PrecomputedEmbedding):
        logger.info("Using PrecomputedEmbeddingEvalWrapper")
        return PrecomputedEmbeddingEvalWrapper(model=model, **kwargs)
    elif isinstance(model, PrithviV2):
        logger.info("Using PrithviEvalWrapper")
        return PrithviV2EvalWrapper(model=model, **kwargs)
    else:
        raise NotImplementedError(f"No EvalWrapper for model type {type(model)}")
