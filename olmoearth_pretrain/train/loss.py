"""Loss functions for training."""

import logging
import math
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from class_registry import ClassRegistry
from einops import rearrange, repeat
from torch import Tensor

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import _modalities
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.pooling import PoolingType, pool_unmasked_tokens
from olmoearth_pretrain.nn.tokenization import TokenizationConfig
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample, MaskValue

logger = logging.getLogger(__name__)


class Loss(ABC):
    """Abstract base class for loss functions."""

    name: str

    @abstractmethod
    def compute(self, predictions: Any, targets: Any, **kwargs: Any) -> Tensor:
        """Compute the loss between predictions and targets."""
        pass

    @staticmethod
    def _expand_and_reciprocate(t: Tensor) -> Tensor:
        """As described in the name.

        >>> _expand_and_reciprocate(torch.tensor([1, 2, 3]))
        tensor([1.0000, 0.5000, 0.5000, 0.3333, 0.3333, 0.3333])
        """
        reciprocals = torch.reciprocal(t.float())
        return torch.repeat_interleave(reciprocals, t)


LOSS_REGISTRY = ClassRegistry[Loss]()


@LOSS_REGISTRY.register("all_discrimination")
class AllDiscriminationLoss(Loss):
    """Loss function for all discrimination task.

    Discriminates across patches using all samples in a batch.
    """

    name = "AllDisc"

    def __init__(self, tau: float = 0.1, pred2unit: bool = False):
        """Initialize all patch discrimination loss.

        Args:
            tau: the softmax temperature
            pred2unit: whether to standardize the predictions using batch statistics
        """
        self.tau = tau
        self.pred2unit = pred2unit

    def compute(
        self, predictions: TokensAndMasks, targets: TokensAndMasks, **kwargs: Any
    ) -> Tensor:
        """Compute all patch discrimination loss between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        all_preds, all_masks = predictions.flatten_all_tokens_and_masks()
        all_targets = targets.flatten_all_tokens_and_masks()[0]

        pred = all_preds[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
        target = all_targets[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
        bs, nt, _ = pred.shape
        if self.pred2unit:
            pred_mu = pred.mean(1, keepdims=True)
            pred_std = pred.std(1, keepdims=True)
            pred = (pred - pred_mu) / (pred_std + 1e-4)

        pred = F.normalize(pred, p=2, dim=-1)
        target = F.normalize(target, p=2, dim=-1)

        scores = torch.einsum("npd,nqd->npq", pred, target) / self.tau
        count = (all_masks == MaskValue.DECODER.value).sum(dim=-1)

        labels = torch.arange(nt, dtype=torch.long, device=pred.device)[None].repeat(
            bs, 1
        )
        loss = F.cross_entropy(
            scores.flatten(0, 1), labels.flatten(0, 1), reduction="none"
        ) * (self.tau * 2)

        # emulate averaging across the batch dimension
        loss_multiplier = self._expand_and_reciprocate(count)
        # can't use bs here since this is after the unsqueezing, so bs == 1
        loss = (loss * loss_multiplier).sum() / all_preds.shape[0]
        return loss


@LOSS_REGISTRY.register("modality_all_discrimination")
class ModalityAllDiscriminationLoss(Loss):
    """Loss function for all discrimination task.

    Discriminates across patches using all samples in a batch.
    """

    name = "ModalityAllDisc"

    def __init__(self, tau: float = 0.1, pred2unit: bool = False):
        """Initialize all patch discrimination loss.

        Args:
            tau: the softmax temperature
            pred2unit: whether to standardize the predictions using batch statistics
        """
        self.tau = tau
        self.pred2unit = pred2unit

    def compute(
        self, predictions: TokensAndMasks, targets: TokensAndMasks, **kwargs: Any
    ) -> Tensor:
        """Compute all patch discrimination loss between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        modality_preds, modality_masks = (
            predictions.flatten_tokens_and_masks_per_modality()
        )
        modality_targets = targets.flatten_tokens_and_masks_per_modality()[0]

        total_loss = 0
        for all_preds, all_masks, all_targets in zip(
            modality_preds, modality_masks, modality_targets
        ):
            pred = all_preds[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
            target = all_targets[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
            bs, nt, _ = pred.shape
            if nt == 0:
                # If no decoded values, skip this modality
                logger.warning("No decoded values for this modality")
                continue
            if self.pred2unit:
                pred_mu = pred.mean(1, keepdims=True)
                pred_std = pred.std(1, keepdims=True)
                pred = (pred - pred_mu) / (pred_std + 1e-4)

            pred = F.normalize(pred, p=2, dim=-1)
            target = F.normalize(target, p=2, dim=-1)

            scores = torch.einsum("npd,nqd->npq", pred, target) / self.tau
            count = (all_masks == MaskValue.DECODER.value).sum(dim=-1)

            labels = torch.arange(nt, dtype=torch.long, device=pred.device)[
                None
            ].repeat(bs, 1)
            loss = F.cross_entropy(
                scores.flatten(0, 1), labels.flatten(0, 1), reduction="none"
            ) * (self.tau * 2)

            # emulate averaging across the batch dimension
            loss_multiplier = self._expand_and_reciprocate(count)
            # can't use bs here since this is after the unsqueezing, so bs == 1
            loss = (loss * loss_multiplier).sum() / all_preds.shape[0]
            total_loss += loss

        return total_loss


@LOSS_REGISTRY.register("patch_discrimination")
class PatchDiscriminationLoss(Loss):
    """Loss function for patch discrimination task.

    Memory-efficient per-sample contrastive loss. Computes similarity matrices
    per sample rather than across the full batch.
    """

    name = "PatchDisc"

    def __init__(self, tau: float = 0.1, pred2unit: bool = False, weight: float = 1.0):
        """Initialize patch discrimination loss.

        Args:
            tau: the softmax temperature
            pred2unit: whether to standardize the predictions using batch statistics
            mask_other_samples: whether to apply the contrastive loss drawing samples
                from within a sample (True) or using all other instances in a batch (False).
                If this is False, then this is the AllDisc loss from the Galileo paper
            weight: the weight to apply to this loss
        """
        self.tau = tau
        self.pred2unit = pred2unit
        self.weight = weight

    def compute(
        self, predictions: TokensAndMasks, targets: TokensAndMasks, **kwargs: Any
    ) -> Tensor:
        """Compute patch discrimination loss between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        all_preds, all_masks = predictions.flatten_all_tokens_and_masks()
        all_targets = targets.flatten_all_tokens_and_masks()[0]

        # Samples may have different number of tokens
        # TODO: Skip unqueeze and the for loop when mask_other_samples is True
        pred = all_preds[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
        target = all_targets[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
        bs, nt, _ = pred.shape

        if self.pred2unit:
            pred_mu = pred.mean(1, keepdims=True)
            pred_std = pred.std(1, keepdims=True)
            pred = (pred - pred_mu) / (pred_std + 1e-4)

        pred = F.normalize(pred, p=2, dim=-1)
        target = F.normalize(target, p=2, dim=-1)

        count = (all_masks == MaskValue.DECODER.value).sum(dim=-1)
        losses = []
        start = 0
        for c in count:
            end = start + c
            if c == 0:
                # we will occasionally get a sample with no decoded values due to missing data this will let us skip it
                logger.warning("No decoded values for this sample")
                continue
            pred_sample = pred[:, start:end, :]
            target_sample = target[:, start:end, :]
            score_sample = (
                torch.einsum("npd,nqd->npq", pred_sample, target_sample) / self.tau
            )
            labels = torch.arange(c, dtype=torch.long, device=pred.device)[None]
            loss = F.cross_entropy(
                score_sample.flatten(0, 1),
                labels.flatten(0, 1),
                reduction="none",
            ) * (self.tau * 2)
            loss = loss.mean()
            losses.append(loss)
            start = end
        loss = torch.stack(losses).mean()
        return self.weight * loss


@LOSS_REGISTRY.register("modality_patch_discrimination")
class ModalityPatchDiscriminationLoss(Loss):
    """Loss function for per-modality patch discrimination task.

    Memory-efficient per-sample contrastive loss. Computes similarity matrices
    per sample rather than across the full batch, independently for each modality.
    """

    name = "ModalityPatchDisc"

    def __init__(
        self,
        tau: float = 0.1,
        pred2unit: bool = False,
        weight: float = 1.0,
        modality_weights: dict[str, float] | None = None,
    ):
        """Initialize patch discrimination loss.

        Args:
            tau: the softmax temperature
            pred2unit: whether to standardize the predictions using batch statistics
            mask_other_samples: whether to apply the contrastive loss drawing samples
                from within a sample (True) or using all other instances in a batch (False).
                If this is False, then this is the AllDisc loss from the Galileo paper
            weight: the weight to apply to this loss
            modality_weights: the weights to apply to each modality
        """
        self.tau = tau
        self.pred2unit = pred2unit
        self.weight = weight
        self.modality_weights = modality_weights

    def compute(
        self, predictions: TokensAndMasks, targets: TokensAndMasks, **kwargs: Any
    ) -> Tensor:
        """Compute patch discrimination loss between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        modality_preds, modality_masks = (
            predictions.flatten_tokens_and_masks_per_modality()
        )
        modality_targets = targets.flatten_tokens_and_masks_per_modality()[0]

        # Accumulate to the total loss
        total_loss = 0
        for all_preds, all_masks, all_targets, modality in zip(
            modality_preds, modality_masks, modality_targets, targets.modalities
        ):
            # Samples may have different number of tokens
            # TODO: Skip unqueeze and the for loop when mask_other_samples is True
            pred = all_preds[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
            target = all_targets[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
            bs, nt, _ = pred.shape

            if self.pred2unit:
                pred_mu = pred.mean(1, keepdims=True)
                pred_std = pred.std(1, keepdims=True)
                pred = (pred - pred_mu) / (pred_std + 1e-4)

            pred = F.normalize(pred, p=2, dim=-1)
            target = F.normalize(target, p=2, dim=-1)

            count = (all_masks == MaskValue.DECODER.value).sum(dim=-1)
            losses = []
            start = 0
            for c in count:
                end = start + c
                if c == 0:
                    # we will occasionally get a sample with no decoded values due to missing data this will let us skip it
                    # logger.warning("No decoded values for this sample")
                    continue
                pred_sample = pred[:, start:end, :]
                target_sample = target[:, start:end, :]
                score_sample = (
                    torch.einsum("npd,nqd->npq", pred_sample, target_sample) / self.tau
                )
                labels = torch.arange(c, dtype=torch.long, device=pred.device)[None]
                loss = F.cross_entropy(
                    score_sample.flatten(0, 1),
                    labels.flatten(0, 1),
                    reduction="none",
                ) * (self.tau * 2)
                loss = loss.mean()
                losses.append(loss)
                start = end
            if len(losses) == 0:
                # If no losses were computed, skip this modality
                # logger.warning("No decoded values for this modality")
                continue
            loss = torch.stack(losses).mean()
            if self.modality_weights is not None:
                loss = loss * self.modality_weights[modality]
            total_loss += loss

        return self.weight * total_loss


@LOSS_REGISTRY.register("modality_patch_discrimination_masked_negatives")
class ModalityPatchDiscriminationMaskedNegatives(Loss):
    """Patch discrimination that masks out same-target negatives.

    Useful for map modalities where many tokens may have the same class/embedding.
    When computing contrastive loss, tokens with identical target embeddings
    are not treated as negatives (they are masked out from the denominator).
    """

    name = "ModalityPatchDiscMasked"

    def __init__(
        self,
        tau: float = 0.1,
        pred2unit: bool = False,
        weight: float = 1.0,
        modality_weights: dict[str, float] | None = None,
        same_target_threshold: float = 0.999,
        mask_negatives_for_modalities: list[str] | None = None,
    ):
        """Initialize masked negatives patch discrimination loss.

        Args:
            tau: the softmax temperature
            pred2unit: whether to standardize the predictions using batch statistics
            weight: the weight to apply to this loss
            modality_weights: the weights to apply to each modality
            same_target_threshold: cosine similarity threshold to consider targets as same
            mask_negatives_for_modalities: list of modality names to apply masking for.
                If None, applies to all modalities.
        """
        self.tau = tau
        self.pred2unit = pred2unit
        self.weight = weight
        self.modality_weights = modality_weights
        self.same_target_threshold = same_target_threshold
        self.mask_negatives_for_modalities = mask_negatives_for_modalities

    def compute(
        self, predictions: TokensAndMasks, targets: TokensAndMasks, **kwargs: Any
    ) -> Tensor:
        """Compute patch discrimination loss with masked same-target negatives."""
        modality_preds, modality_masks = (
            predictions.flatten_tokens_and_masks_per_modality()
        )
        modality_targets = targets.flatten_tokens_and_masks_per_modality()[0]

        total_loss = 0
        for all_preds, all_masks, all_targets, modality in zip(
            modality_preds, modality_masks, modality_targets, targets.modalities
        ):
            pred = all_preds[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
            target = all_targets[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
            pred = pred.float()
            target = target.float()
            bs, nt, _ = pred.shape
            if nt == 0:
                continue

            if self.pred2unit:
                pred_mu = pred.mean(1, keepdims=True)
                pred_std = pred.std(1, keepdims=True)
                pred = (pred - pred_mu) / (pred_std + 1e-4)

            pred = F.normalize(pred, p=2, dim=-1)
            target = F.normalize(target, p=2, dim=-1)

            # Check if we should mask negatives for this modality
            should_mask = (
                self.mask_negatives_for_modalities is None
                or modality in self.mask_negatives_for_modalities
            )

            count = (all_masks == MaskValue.DECODER.value).sum(dim=-1)
            losses = []
            start = 0

            for c in count:
                c_val = c.item() if hasattr(c, "item") else int(c)
                end = start + c_val
                if c_val == 0:
                    continue

                pred_sample = pred[:, start:end, :]
                target_sample = target[:, start:end, :]

                # Compute similarity scores
                score_sample = (
                    torch.einsum("npd,nqd->npq", pred_sample, target_sample) / self.tau
                )

                # Apply same-target masking if enabled for this modality
                if should_mask and c_val > 1:
                    target_flat = target_sample.squeeze(0)  # [c, dim]
                    target_sim = target_flat @ target_flat.T  # [c, c]
                    same_target = target_sim > self.same_target_threshold

                    # Mask: same target but not self (diagonal)
                    diagonal = torch.eye(
                        c_val, dtype=torch.bool, device=target_flat.device
                    )
                    invalid_negatives = same_target & ~diagonal

                    # Check if any token has valid negatives
                    valid_neg_count = (~same_target).sum(dim=-1)
                    if valid_neg_count.min() == 0:
                        # Some tokens have no valid negatives - skip this sample
                        start = end
                        continue

                    # Apply mask to scores: set invalid negatives to -inf
                    score_sample = score_sample.masked_fill(
                        invalid_negatives[None, :, :], float("-inf")
                    )

                # Standard cross-entropy
                labels = torch.arange(c_val, dtype=torch.long, device=pred.device)[None]
                loss = F.cross_entropy(
                    score_sample.flatten(0, 1),
                    labels.flatten(0, 1),
                    reduction="none",
                ) * (self.tau * 2)

                loss = loss.mean()
                losses.append(loss)
                start = end

            if len(losses) == 0:
                continue

            loss = torch.stack(losses).mean()
            if self.modality_weights is not None:
                loss = loss * self.modality_weights.get(modality, 1.0)

            total_loss += loss

        return self.weight * total_loss


@LOSS_REGISTRY.register("modality_patch_discrimination_masked_negatives_vec")
class ModalityPatchDiscriminationMaskedNegativesVec(Loss):
    """Vectorized patch discrimination with same-target negative masking.

    Equivalent to ModalityPatchDiscriminationMaskedNegatives but fully batched:
    no per-sample Python loops, no .item() syncs, no repeated torch.eye allocations.

    Opt-in same-month false-negative masking (``same_month_threshold``, default None:
    off): for the spatial multitemporal modalities without same-target masking (the
    continuous S2/S1/Landsat), a token's negatives from the same sample AND the same
    timestep whose target cosine with its own target exceeds the threshold are left
    out of its softmax (near-duplicates such as neighbours in a homogeneous field). A
    row left with no negative is skipped (dropped from its sample's mean), not its
    whole sample.
    """

    name = "ModalityPatchDiscMaskedVec"

    def __init__(
        self,
        tau: float = 0.1,
        pred2unit: bool = False,
        weight: float = 1.0,
        modality_weights: dict[str, float] | None = None,
        same_target_threshold: float = 0.999,
        mask_negatives_for_modalities: list[str] | None = None,
        same_month_threshold: float | None = None,
    ) -> None:
        """Initialize with same params as ModalityPatchDiscriminationMaskedNegatives.

        ``same_month_threshold``: same-month false-negative masking (see the class).
        """
        self.tau = tau
        self.pred2unit = pred2unit
        self.weight = weight
        self.modality_weights = modality_weights
        self.same_target_threshold = same_target_threshold
        self.mask_negatives_for_modalities = mask_negatives_for_modalities
        if same_month_threshold is not None and not -1.0 <= same_month_threshold <= 1.0:
            raise ValueError(
                f"same_month_threshold must be a cosine in [-1, 1], got "
                f"{same_month_threshold}"
            )
        self.same_month_threshold = same_month_threshold

    def _should_mask(self, modality: str) -> bool:
        return (
            self.mask_negatives_for_modalities is None
            or modality in self.mask_negatives_for_modalities
        )

    def _same_month(self, modality: str) -> bool:
        """Whether same-month false-negative masking applies to ``modality``."""
        if self.same_month_threshold is None or self._should_mask(modality):
            return False
        spec = Modality.get(modality)
        return spec.is_spatial and spec.is_multitemporal

    @staticmethod
    def _token_months(tokens: Tensor) -> Tensor:
        """``[N]`` timestep of each flattened token of ``[B, h, w, T, (band sets,) D]``."""
        layout = tokens.shape[1:-1]
        t = layout[2]
        view = [1, 1, t] + [1] * (len(layout) - 3)
        months = torch.arange(t, device=tokens.device).view(view)
        return months.expand(layout).reshape(-1)

    def _compute_modality_loss_parallel(
        self,
        all_preds: Tensor,
        all_masks: Tensor,
        all_targets: Tensor,
        modality: str,
    ) -> Tensor:
        return self._grouped_losses(
            all_preds, all_masks, all_targets, self._should_mask(modality), 1
        )[0]

    def _grouped_losses(
        self,
        all_preds: Tensor,
        all_masks: Tensor,
        all_targets: Tensor,
        should_mask: bool,
        num_groups: int,
        max_decoded: int | None = None,
        token_months: Tensor | None = None,
        stats: dict[str, Tensor] | None = None,
        token_kinds: Tensor | None = None,
        kind_stats: dict[str, Tensor] | None = None,
        num_kinds: int = 3,
    ) -> Tensor:
        """Per-group losses for ``num_groups`` same-shaped modalities stacked on dim 0.

        Every sample is scored independently, so stacking modalities along the batch
        dimension computes each modality's loss as on its own, up to float rounding; only
        the final per-modality mean over contributing samples is taken per group.

        ``max_decoded``: a bound on any sample's decoder tokens, known in advance (the
        lean trainer's static bucket bound). Only that many sorted tokens are scored:
        the rest are never decoder tokens, so their rows and columns are masked out
        anyway, and the loss is the same up to float rounding. None scores all tokens.

        ``token_months``: ``[batch, N]`` timestep of each token: same-month
        false-negative masking at ``same_month_threshold`` (not with ``should_mask``).
        ``stats``: with ``token_months``, filled with ``[num_groups]`` tensors: the
        share of the decoded negatives masked (``masked_negatives``) and of the decoded
        rows skipped (``skipped_rows``).

        ``token_kinds``: ``[batch, N]`` integer kind in ``[0, num_kinds)`` of each token
        (diagnostics only: the loss is unchanged); ``kind_stats``, a dict this then
        fills with ``loss_sum`` and ``count``, ``[num_groups, num_kinds]``: per group
        and kind, the sum of the (detached) per-token losses of the scored decoded
        tokens of that kind, and their number.
        """
        batch_size, num_tokens, dim = all_preds.shape
        decoder_mask = all_masks == MaskValue.DECODER.value
        count = decoder_mask.sum(dim=-1)  # (batch,)

        # Sort so decoder tokens come first per sample
        _, sort_indices = decoder_mask.long().sort(dim=1, descending=True, stable=True)
        if max_decoded is not None and max_decoded < num_tokens:
            num_tokens = max_decoded
            sort_indices = sort_indices[:, :num_tokens]
        sort_expanded = sort_indices.unsqueeze(-1).expand(-1, -1, dim)
        sorted_preds = all_preds.gather(1, sort_expanded).float()
        sorted_targets = all_targets.gather(1, sort_expanded).float()

        # valid_mask[b, i] = True iff position i is a decoder token for sample b
        range_tensor = torch.arange(num_tokens, device=count.device)
        valid_mask = range_tensor.unsqueeze(0) < count.unsqueeze(1)  # (batch, T)

        if self.pred2unit:
            mask_float = valid_mask.unsqueeze(-1).float()
            total_decoder = mask_float.sum().clamp(min=1)
            pred_mu = (sorted_preds * mask_float).sum(
                dim=(0, 1), keepdim=True
            ) / total_decoder
            centered = sorted_preds - pred_mu
            pred_var = (centered**2 * mask_float).sum(dim=(0, 1), keepdim=True) / (
                total_decoder - 1
            ).clamp(min=1)
            sorted_preds = (sorted_preds - pred_mu) / (pred_var.sqrt() + 1e-4)

        sorted_preds = F.normalize(sorted_preds, p=2, dim=-1)
        sorted_targets = F.normalize(sorted_targets, p=2, dim=-1)

        # Score matrix: (batch, T, T) — each sample independent
        scores = torch.bmm(sorted_preds, sorted_targets.transpose(1, 2)) / self.tau

        # Track which samples to skip (default: none)
        sample_skip = torch.zeros(batch_size, dtype=torch.bool, device=scores.device)

        if should_mask:
            # Target self-similarity per sample: (batch, T, T)
            target_sim = torch.bmm(sorted_targets, sorted_targets.transpose(1, 2))
            same_target = target_sim > self.same_target_threshold

            # Only consider valid token pairs
            valid_2d = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(
                2
            )  # (batch, T, T)

            # Diagonal (self) is never an invalid negative
            diag = torch.eye(num_tokens, dtype=torch.bool, device=scores.device)
            invalid_negatives = same_target & ~diag.unsqueeze(0) & valid_2d

            # The original only applies masking when c_val > 1, so restrict
            # invalid_negatives and skip-detection to samples with count > 1.
            multi_token = (count > 1).unsqueeze(1).unsqueeze(2)  # (batch, 1, 1)
            invalid_negatives = invalid_negatives & multi_token

            # Skip samples where any valid token has zero valid negatives
            valid_neg_count = (~same_target & valid_2d).sum(dim=-1)  # (batch, T)
            has_zero_neg = (
                (valid_neg_count == 0) & valid_mask & (count > 1).unsqueeze(1)
            )
            sample_skip = has_zero_neg.any(dim=1)

            scores = scores.masked_fill(invalid_negatives, float("-inf"))

        row_keep: Tensor | None = None
        if token_months is not None and not should_mask:
            assert self.same_month_threshold is not None
            months = token_months.gather(1, sort_indices)  # (batch, T)
            target_sim = torch.bmm(sorted_targets, sorted_targets.transpose(1, 2))
            diag = torch.eye(num_tokens, dtype=torch.bool, device=scores.device)
            negatives = (
                valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2) & ~diag.unsqueeze(0)
            )
            false_negatives = (
                negatives
                & (months.unsqueeze(1) == months.unsqueeze(2))
                & (target_sim > self.same_month_threshold)
            )
            scores = scores.masked_fill(false_negatives, float("-inf"))
            # A row whose every negative is masked has nothing to discriminate: skip
            # the row (a sample with one decoded token keeps its row, as without it).
            num_negatives = negatives.sum(dim=-1)
            skipped = (
                valid_mask
                & (num_negatives > 0)
                & (num_negatives == false_negatives.sum(dim=-1))
            )
            row_keep = valid_mask & ~skipped
            if stats is not None:

                def group_share(part: Tensor, whole: Tensor) -> Tensor:
                    """Per group: sum of ``part`` / sum of ``whole`` (per-row counts)."""
                    part = part.view(num_groups, -1).sum(dim=1)
                    return part / whole.view(num_groups, -1).sum(dim=1).clamp(min=1)

                stats["masked_negatives"] = group_share(
                    false_negatives.sum(dim=(1, 2)), negatives.sum(dim=(1, 2))
                )
                stats["skipped_rows"] = group_share(
                    skipped.sum(dim=1), valid_mask.sum(dim=1)
                )

        # Mask out non-decoder columns
        col_mask = valid_mask.unsqueeze(1).expand_as(scores)
        scores = scores.masked_fill(~col_mask, -torch.finfo(scores.dtype).max)

        # Mask rows for zero-count samples to prevent NaN
        row_mask = valid_mask.unsqueeze(2).expand_as(scores)
        scores = scores.masked_fill(~row_mask, 0.0)

        # Labels: diagonal (token i matches target i)
        labels = range_tensor.unsqueeze(0).expand(batch_size, -1)

        loss_per_pos = F.cross_entropy(
            scores.reshape(-1, num_tokens),
            labels.reshape(-1),
            reduction="none",
        ) * (self.tau * 2)
        loss_per_pos = loss_per_pos.reshape(batch_size, num_tokens)

        # Zero out invalid positions and skipped samples
        if row_keep is not None:
            # Same-month masking: skipped rows leave their sample's mean.
            kept = row_keep.sum(dim=1)
            sample_contributes = (kept > 0) & ~sample_skip
            effective_valid = row_keep.float() * sample_contributes.unsqueeze(1).float()
            effective_count = kept.float() * sample_contributes.float()
            num_contributing = sample_contributes.view(num_groups, -1).sum(dim=1)
            loss_per_sample = (loss_per_pos * effective_valid).sum(
                dim=1
            ) / effective_count.clamp(min=1)
            if token_kinds is not None and kind_stats is not None:
                self._fill_kind_stats(
                    kind_stats,
                    loss_per_pos,
                    effective_valid,
                    token_kinds.gather(1, sort_indices),
                    num_groups,
                    num_kinds,
                )
            return loss_per_sample.view(num_groups, -1).sum(
                dim=1
            ) / num_contributing.float().clamp(min=1)
        sample_contributes = (count > 0) & ~sample_skip
        effective_valid = valid_mask.float() * sample_contributes.unsqueeze(1).float()
        effective_count = count.float() * sample_contributes.float()
        num_contributing = sample_contributes.view(num_groups, -1).sum(dim=1)
        if token_kinds is not None and kind_stats is not None:
            self._fill_kind_stats(
                kind_stats,
                loss_per_pos,
                effective_valid,
                token_kinds.gather(1, sort_indices),
                num_groups,
                num_kinds,
            )

        loss_per_sample = (loss_per_pos * effective_valid).sum(
            dim=1
        ) / effective_count.clamp(min=1)
        return loss_per_sample.view(num_groups, -1).sum(
            dim=1
        ) / num_contributing.float().clamp(min=1)

    @staticmethod
    def _fill_kind_stats(
        kind_stats: dict[str, Tensor],
        loss_per_pos: Tensor,
        weight: Tensor,
        kinds: Tensor,
        num_groups: int,
        num_kinds: int,
    ) -> None:
        """Per group and token kind: the scored tokens' loss sum and count (detached)."""
        loss = loss_per_pos.detach() * weight
        sums, counts = [], []
        for k in range(num_kinds):
            sel = (kinds == k).float()
            sums.append((loss * sel).view(num_groups, -1).sum(dim=1))
            counts.append((weight * sel).view(num_groups, -1).sum(dim=1))
        kind_stats["loss_sum"] = torch.stack(sums, dim=1)
        kind_stats["count"] = torch.stack(counts, dim=1)

    def compute(
        self,
        predictions: TokensAndMasks,
        targets: TokensAndMasks,
        max_decoded_tokens: dict[str, int] | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Compute patch discrimination loss with masked same-target negatives (vectorized).

        Modalities with the same token layout, width, dtype and negative masking are
        scored in one batched pass (the decode-only map modalities share a shape), which
        cuts the number of kernels launched; losses match per-modality scoring up to float
        rounding.
        The layout is keyed on what the modality fixes (spatial, multitemporal, tile
        size factor, band sets), not on the token count, so that torch.compile with
        dynamic shapes does not specialize on the count.

        ``max_decoded_tokens``: optional per-modality bound on a sample's decoder tokens
        (see ``_grouped_losses``); a modality without an entry is scored over all tokens.

        ``stats``: with ``same_month_threshold``, a dict this fills, per modality it
        applies to, with ``pd_same_month/masked_negatives/<modality>`` and
        ``pd_same_month/skipped_rows/<modality>`` (shares, 0-dim tensors).

        ``token_kinds``: optional ``{modality: [B, h, w, T, band sets]}`` integer kind
        in ``[0, num_kinds)`` (``num_kinds``, default 3) of each token, for diagnostics
        (the loss is unchanged). With ``stats``, it then gets ``pd_kind_loss_sum`` and
        ``pd_kind_count``, ``[num_kinds]``: over the modalities with kinds, the sum of
        the scored decoded tokens' (detached) per-token losses of each kind, and their
        number.
        """
        stats: dict[str, Tensor] | None = kwargs.get("stats")
        token_kinds: dict[str, Tensor] | None = kwargs.get("token_kinds")
        num_kinds = int(kwargs.get("num_kinds", 3))
        modality_preds, modality_masks = (
            predictions.flatten_tokens_and_masks_per_modality()
        )
        modality_targets = targets.flatten_tokens_and_masks_per_modality()[0]
        modalities = list(_modalities(targets))

        # pred2unit standardizes with statistics pooled over a modality's batch, so
        # stacking modalities would mix them; score those one modality at a time.
        groups: dict[tuple, list[int]] = {}
        for i, (preds, modality) in enumerate(zip(modality_preds, modalities)):
            key = (
                (i,)
                if self.pred2unit
                else (
                    Modality.get(modality).is_spatial,
                    Modality.get(modality).is_multitemporal,
                    Modality.get(modality).image_tile_size_factor,
                    tuple(getattr(predictions, modality).shape[-2:]),
                    preds.dtype,
                    modality_targets[i].dtype,
                    self._should_mask(modality),
                    self._same_month(modality),
                )
            )
            groups.setdefault(key, []).append(i)

        # Quoted annotations: unquoted, this def (traced by Dynamo in the compiled glue)
        # builds a types.UnionType that Dynamo cannot wrap, a graph break per trace.
        def group_bound(members: "list[int]") -> "int | None":
            if max_decoded_tokens is None:
                return None
            bounds = [max_decoded_tokens.get(modalities[i]) for i in members]
            if any(b is None for b in bounds):
                return None
            return max(b for b in bounds if b is not None)

        losses: list[Tensor | None] = [None] * len(modalities)
        kind_sums: list[Tensor] = []
        kind_counts: list[Tensor] = []
        for members in groups.values():
            same_month = self._same_month(modalities[members[0]])
            group_kinds = None
            kind_group_stats: dict[str, Tensor] | None = None
            if token_kinds is not None and any(
                modalities[i] in token_kinds for i in members
            ):
                group_kinds = torch.cat(
                    [
                        token_kinds[modalities[i]]
                        .reshape(modality_masks[i].shape)
                        .long()
                        if modalities[i] in token_kinds
                        else torch.zeros_like(modality_masks[i], dtype=torch.long)
                        for i in members
                    ]
                )
                kind_group_stats = {}
            if (
                len(members) == 1
                and max_decoded_tokens is None
                and not same_month
                and group_kinds is None
            ):
                (i,) = members
                losses[i] = self._compute_modality_loss_parallel(
                    modality_preds[i],
                    modality_masks[i],
                    modality_targets[i],
                    modalities[i],
                )
                continue
            token_months = None
            group_stats: dict[str, Tensor] | None = None
            if same_month:
                # [batch, N]: each member's token layout (h, w, T, band sets), per row.
                token_months = torch.cat(
                    [
                        self._token_months(getattr(predictions, modalities[i])).expand(
                            modality_preds[i].shape[0], -1
                        )
                        for i in members
                    ]
                )
                group_stats = {} if stats is not None else None
            group_losses = self._grouped_losses(
                torch.cat([modality_preds[i] for i in members]),
                torch.cat([modality_masks[i] for i in members]),
                torch.cat([modality_targets[i] for i in members]),
                self._should_mask(modalities[members[0]]),
                len(members),
                max_decoded=group_bound(members),
                token_months=token_months,
                stats=group_stats,
                token_kinds=group_kinds,
                kind_stats=kind_group_stats,
                num_kinds=num_kinds,
            )
            for j, i in enumerate(members):
                losses[i] = group_losses[j]
                if stats is not None and group_stats:
                    for name, value in group_stats.items():
                        stats[f"pd_same_month/{name}/{modalities[i]}"] = value[j]
            if kind_group_stats and token_kinds is not None:
                # Only the members with kinds (no index tensor: graph-capture safe).
                for j, i in enumerate(members):
                    if modalities[i] in token_kinds:
                        kind_sums.append(kind_group_stats["loss_sum"][j])
                        kind_counts.append(kind_group_stats["count"][j])
        if stats is not None and kind_sums:
            stats["pd_kind_loss_sum"] = torch.stack(kind_sums).sum(dim=0)
            stats["pd_kind_count"] = torch.stack(kind_counts).sum(dim=0)

        total_loss = 0
        for loss, modality in zip(losses, modalities):
            assert loss is not None
            if self.modality_weights is not None:
                loss = loss * self.modality_weights.get(modality, 1.0)
            total_loss += loss

        return self.weight * total_loss


@LOSS_REGISTRY.register("modality_patch_discrimination_vec")
class ModalityPatchDiscriminationLossVec(Loss):
    """Loss function for per-modality patch discrimination task.

    This is a fully parallelized implementation with no for loops over samples.
    It does not support all discrimination loss.
    """

    name = "ModalityPatchDisc"

    def __init__(
        self,
        tau: float = 0.1,
        pred2unit: bool = False,
        weight: float = 1.0,
        modality_weights: dict[str, float] | None = None,
    ):
        """Initialize patch discrimination loss.

        Args:
            tau: the softmax temperature
            pred2unit: whether to standardize the predictions using batch statistics
            weight: the weight to apply to this loss
            modality_weights: the weights to apply to each modality
        """
        self.tau = tau
        self.pred2unit = pred2unit
        self.weight = weight
        self.modality_weights = modality_weights

    def _compute_modality_loss_parallel(
        self,
        all_preds: Tensor,
        all_masks: Tensor,
        all_targets: Tensor,
    ) -> Tensor:
        """Compute patch discrimination loss for a single modality in parallel.

        Uses sort-based token reordering and pure masking to avoid all
        boolean indexing (nonzero) and GPU→CPU sync points.

        Args:
            all_preds: Predictions tensor of shape (batch, tokens, dim)
            all_masks: Mask tensor of shape (batch, tokens)
            all_targets: Targets tensor of shape (batch, tokens, dim)

        Returns:
            The computed loss value for this modality. Zero if no decoder tokens are present.
        """
        batch_size, num_tokens, dim = all_preds.shape
        decoder_mask = all_masks == MaskValue.DECODER.value
        count = decoder_mask.sum(dim=-1)  # (batch,)
        num_valid = (count > 0).sum()  # stays as tensor, no sync

        # Sort tokens so decoder tokens come first, preserving relative order.
        _, sort_indices = decoder_mask.long().sort(dim=1, descending=True, stable=True)
        sort_expanded = sort_indices.unsqueeze(-1).expand(-1, -1, dim)
        sorted_preds = all_preds.gather(1, sort_expanded)
        sorted_targets = all_targets.gather(1, sort_expanded)

        # Validity mask: first count[b] positions per sample are decoder tokens.
        range_tensor = torch.arange(num_tokens, device=count.device)
        valid_mask = range_tensor.unsqueeze(0) < count.unsqueeze(
            1
        )  # (batch, num_tokens)

        if self.pred2unit:
            # Global mean/std across all decoder tokens (matches original flat behavior)
            mask_float = valid_mask.unsqueeze(-1).float()  # (batch, tokens, 1)
            total_decoder = mask_float.sum().clamp(min=1)
            pred_mu = (sorted_preds * mask_float).sum(
                dim=(0, 1), keepdim=True
            ) / total_decoder
            centered = sorted_preds - pred_mu
            pred_var = (centered**2 * mask_float).sum(dim=(0, 1), keepdim=True) / (
                total_decoder - 1
            ).clamp(min=1)
            pred_std = pred_var.sqrt()
            sorted_preds = (sorted_preds - pred_mu) / (pred_std + 1e-4)

        sorted_preds = F.normalize(sorted_preds, p=2, dim=-1)
        sorted_targets = F.normalize(sorted_targets, p=2, dim=-1)

        # Compute scores: (batch, num_tokens, num_tokens)
        scores = torch.bmm(sorted_preds, sorted_targets.transpose(1, 2)) / self.tau

        # Mask out non-decoder columns with -inf so they don't affect softmax
        col_mask = valid_mask.unsqueeze(1).expand_as(scores)
        scores = scores.masked_fill(~col_mask, -torch.finfo(scores.dtype).max)

        # Also mask rows for zero-count samples to prevent NaN from all-inf softmax
        row_mask = valid_mask.unsqueeze(2).expand_as(scores)
        scores = scores.masked_fill(~row_mask, 0.0)

        # Labels: diagonal (decoder token i should match decoder token i)
        labels = range_tensor.unsqueeze(0).expand(batch_size, -1)

        # Cross entropy per position
        loss_per_pos = F.cross_entropy(
            scores.reshape(-1, num_tokens),
            labels.reshape(-1),
            reduction="none",
        ) * (self.tau * 2)
        loss_per_pos = loss_per_pos.reshape(batch_size, num_tokens)

        # Zero out invalid positions, average per sample, then over valid samples only
        valid_mask_float = valid_mask.float()
        loss_per_sample = (loss_per_pos * valid_mask_float).sum(
            dim=1
        ) / count.float().clamp(min=1)
        loss = loss_per_sample.sum() / num_valid.float().clamp(min=1)

        return loss

    def compute(
        self, predictions: TokensAndMasks, targets: TokensAndMasks, **kwargs: Any
    ) -> Tensor:
        """Compute patch discrimination loss between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        modality_preds, modality_masks = (
            predictions.flatten_tokens_and_masks_per_modality()
        )
        modality_targets = targets.flatten_tokens_and_masks_per_modality()[0]

        # Accumulate to the total loss
        total_loss = 0
        for all_preds, all_masks, all_targets, modality in zip(
            modality_preds, modality_masks, modality_targets, targets.modalities
        ):
            loss = self._compute_modality_loss_parallel(
                all_preds, all_masks, all_targets
            )
            if self.modality_weights is not None:
                loss = loss * self.modality_weights[modality]
            total_loss += loss

        return self.weight * total_loss


# --- Deprecated aliases for backward compatibility ---


class _DeprecatedPatchDiscriminationLossNew(PatchDiscriminationLoss):
    def __init__(self, *args: Any, **kwargs: Any):
        warnings.warn(
            '"patch_discrimination_new" is deprecated, use "patch_discrimination" instead.',
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


LOSS_REGISTRY.register("patch_discrimination_new")(
    _DeprecatedPatchDiscriminationLossNew
)


class _DeprecatedModalityPatchDiscriminationLossNew(ModalityPatchDiscriminationLoss):
    def __init__(self, *args: Any, **kwargs: Any):
        warnings.warn(
            '"modality_patch_discrimination_new" is deprecated, '
            'use "modality_patch_discrimination" instead.',
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


LOSS_REGISTRY.register("modality_patch_discrimination_new")(
    _DeprecatedModalityPatchDiscriminationLossNew
)

# Backward-compat class name aliases
PatchDiscriminationLossNew = PatchDiscriminationLoss
ModalityPatchDiscriminationLossNew = ModalityPatchDiscriminationLoss


@LOSS_REGISTRY.register("adjusted_patch_discrimination")
class AdjustedPatchDiscriminationLoss(Loss):
    """Loss function for adjusted patch discrimination task.

    Reference: https://proceedings.neurips.cc/paper_files/paper/2023/file/48aaa5ea741ae8430bd58e25917d267d-Paper-Conference.pdf
    """

    name = "AdjustedPatchDisc"

    def __init__(
        self,
        tau: float = 0.1,
        mu: float = 0.7,
        sigma: float = 1.0,
        pred2unit: bool = False,
    ):
        """Initialize adjusted patch discrimination loss.

        Args:
            tau: the softmax temperature
            mu: the mean of the Gaussian distribution
            sigma: the standard deviation of the Gaussian distribution
            pred2unit: whether to standardize the predictions using batch statistics
        """
        self.tau = tau
        self.mu = mu
        self.sigma = sigma
        self.pred2unit = pred2unit

    def compute(
        self, predictions: TokensAndMasks, targets: TokensAndMasks, **kwargs: Any
    ) -> Tensor:
        """Compute patch discrimination loss between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        all_preds, all_masks = predictions.flatten_all_tokens_and_masks()
        all_targets = targets.flatten_all_tokens_and_masks()[0]

        pred = all_preds[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
        target = all_targets[all_masks == MaskValue.DECODER.value].unsqueeze(dim=0)
        bs, nt, _ = pred.shape

        if self.pred2unit:
            pred_mu = pred.mean(1, keepdims=True)
            pred_std = pred.std(1, keepdims=True)
            pred = (pred - pred_mu) / (pred_std + 1e-4)

        pred = F.normalize(pred, p=2, dim=-1)
        target = F.normalize(target, p=2, dim=-1)

        count = (all_masks == MaskValue.DECODER.value).sum(dim=-1)

        losses = []
        start = 0
        for c in count:
            end = start + c
            pred_sample = pred[:, start:end, :]  # (1, c, d)
            target_sample = target[:, start:end, :]  # (1, c, d)

            sim_matrix = torch.einsum(
                "npd,nqd->npq", pred_sample, target_sample
            )  # (1, c, c)

            pos_scores = torch.diagonal(sim_matrix, dim1=-2, dim2=-1)  # (1, c)
            pos_scores = pos_scores / self.tau

            # Mask out diagonal (positives) to get negatives
            mask = ~torch.eye(c, dtype=torch.bool, device=pred.device)
            neg_scores = sim_matrix.masked_select(mask).view(1, c, c - 1)  # (1, c, c-1)
            neg_scores = neg_scores / self.tau

            # Apply Gaussian-based weights to negatives
            # Weight is computed based on the neg_scores from a sample
            weight = (
                1.0
                / (self.sigma * math.sqrt(2 * math.pi))
                * torch.exp(
                    -((neg_scores * self.tau - self.mu) ** 2)
                    / (2 * math.pow(self.sigma, 2))
                )
            )  # (1, c, c-1)
            # Normalize the weights per query
            weight = weight / weight.mean(dim=-1, keepdim=True)
            neg_scores = neg_scores * weight.detach()

            # Reconstruct the sim_matrix
            sim_matrix = torch.zeros(
                1, c, c, device=pred.device, dtype=neg_scores.dtype
            )
            sim_matrix.diagonal(dim1=-2, dim2=-1).copy_(pos_scores)
            sim_matrix.masked_scatter_(mask, neg_scores)

            labels = torch.arange(c, dtype=torch.long, device=pred.device)[None]
            loss = F.cross_entropy(
                sim_matrix.flatten(0, 1),
                labels.flatten(0, 1),
                reduction="none",
            ) * (self.tau * 2)
            loss = loss.mean()
            losses.append(loss)
            start = end

        loss = torch.stack(losses).mean()
        return loss


@LOSS_REGISTRY.register("l1")
class L1Loss(Loss):
    """Loss function for L1 (mean average error)."""

    name = "L1"

    def compute(
        self, predictions: TokensAndMasks, targets: TokensAndMasks, **kwargs: Any
    ) -> Tensor:
        """Compute L1 loss between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        all_preds, all_masks = predictions.flatten_all_tokens_and_masks()
        all_targets = targets.flatten_all_tokens_and_masks()[0]
        pred = all_preds[all_masks == MaskValue.DECODER.value]
        target = all_targets[all_masks == MaskValue.DECODER.value]

        return F.l1_loss(pred, target)


@LOSS_REGISTRY.register("cosine_similarity")
class CosineSimilarityLoss(Loss):
    """Negative mean cosine similarity between predicted and target decoder tokens."""

    name = "CosineSim"

    def compute(
        self, predictions: TokensAndMasks, targets: TokensAndMasks, **kwargs: Any
    ) -> Tensor:
        """Compute negative cosine similarity loss between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value (negative mean cosine similarity).
        """
        all_preds, all_masks = predictions.flatten_all_tokens_and_masks()
        all_targets = targets.flatten_all_tokens_and_masks()[0]
        pred = all_preds[all_masks == MaskValue.DECODER.value]
        target = all_targets[all_masks == MaskValue.DECODER.value]
        return -F.cosine_similarity(pred, target, dim=-1).mean()


@LOSS_REGISTRY.register("l2")
class L2Loss(Loss):
    """Loss function for L2 (mean squared error)."""

    name = "L2"

    def compute(
        self, predictions: TokensAndMasks, targets: TokensAndMasks, **kwargs: Any
    ) -> Tensor:
        """Compute L2 loss between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        all_preds, all_masks = predictions.flatten_all_tokens_and_masks()
        all_targets = targets.flatten_all_tokens_and_masks()[0]
        pred = all_preds[all_masks == MaskValue.DECODER.value]
        target = all_targets[all_masks == MaskValue.DECODER.value]
        return F.mse_loss(pred, target)


@LOSS_REGISTRY.register("mae")
class MAELoss(Loss):
    """Loss function masked auto-encoding (reconstruction)."""

    name = "MAE"

    def __init__(
        self,
        loss_function: str = "MSELoss",
        only_decode: bool = True,
        weight: float = 1.0,
        tokenization_config: TokenizationConfig | None = None,
        **kwargs: Any,
    ):
        """Initialize MAE loss.

        Args:
            loss_function: pytorch loss to use
            only_decode: only calculate loss on DECODER masked tokens, otherwise all
            weight: the weight to apply to this loss
            tokenization_config: Optional config for custom band groupings
            **kwargs: arguments for pytorch loss constructor
        """
        self.only_decode = only_decode
        self.loss = getattr(torch.nn, loss_function)(reduction="sum", **kwargs)
        self.weight = weight
        self.tokenization_config = tokenization_config or TokenizationConfig()

    # data: [B, H, W, T, C]
    def _flatten_spatiotemporal_data(
        self, data: TokensAndMasks
    ) -> tuple[Tensor, Tensor]:
        masks = []
        datas = []
        for modality in data.modalities:
            pred = getattr(data, modality)
            if pred is not None:
                mask = getattr(data, data.get_masked_modality_name(modality))
                for idx, channel_set_idxs in enumerate(
                    self.tokenization_config.get_bandset_indices(modality)
                ):
                    bs_mask = mask[..., idx]
                    bs_mask = repeat(
                        bs_mask, "b h w t -> b h w t c", c=len(channel_set_idxs)
                    )
                    bs_mask = rearrange(bs_mask, "b h w t c -> b (h w t c)")
                    masks.append(bs_mask)
                    bs_data = pred[..., channel_set_idxs]
                    bs_data = rearrange(bs_data, "b h w t c -> b (h w t c)")
                    datas.append(bs_data)
        return torch.cat(datas, dim=1), torch.cat(masks, dim=1)

    def compute(
        self, predictions: TokensAndMasks, targets: MaskedOlmoEarthSample, **kwargs: Any
    ) -> Tensor:
        """Compute MAE loss between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        data, masks = self._flatten_spatiotemporal_data(predictions)
        valid_dict = {}
        for modality in predictions.modalities:
            if getattr(predictions, modality) is not None:
                masked_name = predictions.get_masked_modality_name(modality)
                valid_dict[modality] = getattr(targets, modality)
                valid_dict[masked_name] = getattr(targets, masked_name)
        valid_targets = TokensAndMasks(**valid_dict)
        labels, label_masks = self._flatten_spatiotemporal_data(valid_targets)
        if self.only_decode:
            decode = label_masks == MaskValue.DECODER.value
        else:
            decode = label_masks != MaskValue.MISSING.value
        data = data * decode
        labels = labels * decode
        return self.weight * self.loss(data, labels) / torch.count_nonzero(decode)


@LOSS_REGISTRY.register("cross_entropy")
class CrossEntropyLoss(Loss):
    """Loss function for cross entropy."""

    name = "CrossEntropy"

    def compute(
        self, predictions: TokensAndMasks, targets: TokensAndMasks, **kwargs: Any
    ) -> Tensor:
        """Compute cross entropy between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        all_preds, all_masks = predictions.flatten_all_tokens_and_masks()
        all_targets = targets.flatten_all_tokens_and_masks()[0]
        pred = all_preds[all_masks == MaskValue.DECODER.value]
        target = all_targets[all_masks == MaskValue.DECODER.value]

        return F.cross_entropy(pred, target.squeeze())


@LOSS_REGISTRY.register("InfoNCE")
class InfoNCELoss(Loss):
    """Loss function for InfoNCE."""

    name = "InfoNCE"

    def __init__(self, tau: float = 0.1, weight: float = 1):
        """Initialize InfoNCE loss.

        Args:
            tau: the softmax temperature
            weight: the weight to apply to this loss
        """
        self.tau = tau
        self.weight = weight

    def compute(
        self, predictions: torch.Tensor, targets: torch.Tensor, **kwargs: Any
    ) -> Tensor:
        """Compute InfoNCE between predictions and targets.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        predictions = F.normalize(predictions, p=2, dim=-1)
        targets = F.normalize(targets, p=2, dim=-1)
        logits = predictions @ targets.transpose(-2, -1)

        # Positive keys are the entries on the diagonal
        labels = torch.arange(len(predictions), device=predictions.device)
        return self.weight * F.cross_entropy(logits / self.tau, labels)


@LOSS_REGISTRY.register("KoLeo")
class KoLeoLoss(Loss):
    """Loss function for cross entropy.

    The KoLeo regularizer derives from the
    Kozachenko-Leonenko differential entropy estimator and
    encourages a uniform span of the features within a batch.

    https://github.com/facebookresearch/dinov2/blob/main/dinov2/loss/koleo_loss.py
    """

    name = "KoLeo"

    def __init__(
        self,
        weight: float = 0.1,
        mode: str = "instance",
        eps: float = 1e-8,
    ) -> None:
        """Initialize KoLeo regularizer.

        Args:
            weight: a weight to apply to the regularization value. Default value follows Dinov2
            eps: small value to avoid division by zero.
            mode: one of "instance" or "patch" - whether to compute
                nearest neighbourst at the instance or patch level
        """
        self.eps = eps
        self.pdist = torch.nn.PairwiseDistance(2, eps=eps)
        if mode not in ["instance", "patch"]:
            raise ValueError(f"Unsupported mode {mode}")
        self.mode = mode
        self.weight = weight

    @staticmethod
    def pairwise_nearest_neighbours(x: torch.Tensor) -> torch.Tensor:
        """Pairwise nearest neighbors for L2-normalized vectors.

        Uses Torch rather than Faiss to remain on GPU.

        Args:
            x: embeddings against which we want to compute nearest neighbours.

        Returns:
            indices: indices of nearest neighbour (i.e. indices[i] will return
            the index for the nearest neighbour of the ith embedding).
        """
        # parwise dot products (= inverse distance)
        dots = torch.mm(x, x.t())
        n = x.shape[0]
        dots.view(-1)[:: (n + 1)].fill_(-1)  # Trick to fill diagonal with -1
        # max inner prod -> min distance
        _, indices = torch.max(dots, dim=1)
        return indices

    def compute(
        self, predictions: TokensAndMasks, targets: None, **kwargs: Any
    ) -> Tensor:
        """Compute the KoLeo regularization term.

        Args:
            predictions: Model predictions. Unlike other losses, these are
                _online encoder outputs_, not decoder outputs.
            targets: Unused, and only kept for consistency.
            **kwargs: Additional keyword arguments.

        Returns:
            The computed loss value.
        """
        if isinstance(predictions, TokensAndMasks):
            if self.mode == "patch":
                if not isinstance(predictions, TokensAndMasks):
                    raise ValueError(
                        "predictions must be TokensAndMasks for patch mode"
                    )
                all_preds, all_masks = predictions.flatten_all_tokens_and_masks()
                online_encodings = all_preds[
                    all_masks == MaskValue.ONLINE_ENCODER.value
                ]
            else:
                online_encodings = pool_unmasked_tokens(
                    predictions, PoolingType.MEAN, spatial_pooling=False
                )
        else:
            online_encodings = predictions

        # apply l2 norm
        online_encodings = F.normalize(online_encodings, eps=self.eps, p=2, dim=-1)
        idx_of_nn = self.pairwise_nearest_neighbours(online_encodings)
        distances_to_nn = self.pdist(online_encodings, online_encodings[idx_of_nn])
        return self.weight * -torch.log(distances_to_nn + self.eps).mean()


@dataclass
class LossConfig(Config):
    """Configuration for loss functions.

    Args:
        loss_config: Loss config in the format of
        e.g.
        {
            "type": "patch_discrimination",
            # rest of init kwargs
    """

    loss_config: dict[str, Any]  # List of loss configs

    def build(self) -> Loss:
        """Build a Loss from the config."""
        # Work on a copy: this config is saved with the run after the loss is built.
        loss_kwargs = dict(self.loss_config)
        loss_key = loss_kwargs.pop("type")
        return LOSS_REGISTRY.get_class(loss_key)(**loss_kwargs)
