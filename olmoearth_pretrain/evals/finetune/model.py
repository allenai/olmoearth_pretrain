"""Model components for finetuning."""

from __future__ import annotations

from logging import getLogger
from typing import Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from olmoearth_pretrain.evals.datasets.configs import TaskType
from olmoearth_pretrain.evals.eval_wrapper import get_eval_wrapper
from olmoearth_pretrain.evals.finetune.conv_skip_head import (
    ConvSkipHead,
    pretrained_conv_skip_stem,
)
from olmoearth_pretrain.evals.finetune.multilevel_head import MultiLevelHead
from olmoearth_pretrain.evals.finetune.r3a_features import (
    PixelSkipMLP,
    center_pixel_batch,
    stride_timesteps,
)
from olmoearth_pretrain.evals.finetune.r4b_heads import R4BHead
from olmoearth_pretrain.evals.finetune.unet_head import UNetDecoder
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample

logger = getLogger(__name__)

HeadType = Literal["linear", "unet", "convskip", "multilevel", "multilevelskip"]
# Dense (per-pixel) heads that emit (B, num_classes, H, W) pixel-space logits.
_PIXEL_HEADS = ("unet", "convskip", "multilevel", "multilevelskip")
# Multi-level heads: location tokens + the encoder's outputs after these blocks.
DEFAULT_MULTILEVEL_BLOCKS = (3, 6, 9)


class BackboneWithHead(nn.Module):
    """Backbone model with a classification or segmentation head."""

    def __init__(
        self,
        model: nn.Module,
        task_type: TaskType,
        patch_size: int,
        pooling_type: str,
        num_classes: int,
        use_pooled_tokens: bool = False,
        eval_on_encoder_tokens: bool = False,
        head_type: HeadType = "linear",
        location_query_patch_size: int | None = None,
        linear_head_fix: bool = False,
        multilevel_blocks: tuple[int, ...] = DEFAULT_MULTILEVEL_BLOCKS,
        use_center_token: bool = False,
        pixel_skip: bool = False,
        timestep_stride: int = 1,
        r4b_head: str = "",
    ) -> None:
        """Initialize the backbone with head.

        linear_head_fix: size the linear segmentation head's per-cell logit block to the
        label (label_size / grid_size per side) instead of patch_size (see
        DownstreamTaskConfig.ft_linear_head_fix). ``logit_patch`` records the side used.
        multilevel_blocks: for head_type multilevel / multilevelskip, the encoder blocks
        (1-indexed counts) whose outputs are fused with the location tokens.
        use_center_token: per-sample tasks take the center cell of the token grid
        (EvalWrapper.use_center_token) instead of pooling it.
        pixel_skip: with the linear head, concatenate PixelSkipMLP features of the raw
        inputs with the location token of each pixel (segmentation: every pixel, output in
        pixel space; use_center_token: the center pixel). Ignored (logged) otherwise.
        timestep_stride: keep every k-th timestep of inputs with > 6 timesteps
        (r3a_features.stride_timesteps), in training and evaluation.
        r4b_head: an R4B head variant (r4b_heads.R4B_HEADS) in place of the linear head:
        per-pixel features -> linear; center-pixel tasks read the center pixel, other
        per-sample tasks the mean over pixels. The ``*r`` variants run the pooler with
        one location query per patch instead of ``location_query_patch_size``.
        """
        if head_type in _PIXEL_HEADS and task_type not in (
            TaskType.SEGMENTATION,
            TaskType.PER_PIXEL_REGRESSION,
        ):
            raise ValueError(
                f"head_type={head_type!r} is only supported for SEGMENTATION and "
                f"REGRESSION tasks, got {task_type}"
            )
        super().__init__()
        self.backbone = model
        self.r4b: R4BHead | None = None
        # How the R4B head reduces its per-pixel features: None (dense), center, mean.
        self.r4b_reduce: str | None = None
        if r4b_head:
            if head_type != "linear" or pixel_skip:
                raise ValueError("r4b_head needs head_type='linear' without pixel_skip")
            self.r4b = R4BHead(r4b_head, num_classes, patch_size, model)
            if self.r4b.coarse_readout:
                location_query_patch_size = patch_size
            if task_type not in (TaskType.SEGMENTATION, TaskType.PER_PIXEL_REGRESSION):
                self.r4b_reduce = "center" if use_center_token else "mean"
            if self.r4b.capture_blocks:
                model.capture_block_outputs = self.r4b.capture_blocks
        self.wrapper = get_eval_wrapper(
            model,
            task_type=task_type,
            patch_size=patch_size,
            pooling_type=pooling_type,
            concat_features=False,
            use_pooled_tokens=use_pooled_tokens,
            eval_on_encoder_tokens=eval_on_encoder_tokens,
            location_query_patch_size=location_query_patch_size,
            use_center_token=use_center_token and self.r4b is None,
        )
        if self.r4b is not None:
            # The head needs the whole location-token grid, for per-sample tasks too.
            self.wrapper.spatial_pool = True
            self.wrapper.keep_tokens_and_masks = self.r4b.needs_final_tokens
        self.task_type = task_type
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.head_type: HeadType = head_type
        self.linear_head_fix = linear_head_fix
        # Pixels per output-grid cell along each side that the linear segmentation head
        # emits (pixel-shuffled by _seg_logits_to_pixel); patch_size for the legacy head.
        self.logit_patch = patch_size
        # True when the head already outputs (B, num_classes, H, W) pixel-space logits.
        self.pixel_space_output: bool = head_type in _PIXEL_HEADS or (
            self.r4b is not None and self.r4b_reduce is None
        )
        self.multilevel_blocks = tuple(multilevel_blocks)
        if head_type in ("multilevel", "multilevelskip"):
            # The encoder returns its per-block token dicts for these blocks
            # (Encoder.apply_attn); BackboneWithHead owns the backbone during FT.
            model.capture_block_outputs = self.multilevel_blocks
        # placeholder head; real in_dim discovered on first forward
        self._head: nn.Module = nn.Linear(1, 1, bias=True)
        self._inited = False
        # Regression (per-pixel or scalar): the head predicts standardized targets and forward maps
        # them back to label units (pred = head * reg_std + reg_mean), so outputs and
        # metrics stay in label units. run_finetune_eval sets these from the train labels
        # (as the linear probe normalizes its targets); identity until then.
        self.register_buffer("reg_mean", torch.zeros(()))
        self.register_buffer("reg_std", torch.ones(()))
        self.timestep_stride = timestep_stride
        # "dense": every pixel (segmentation); "center": the center pixel; None: off.
        self.pixel_skip_mode: str | None = None
        if pixel_skip:
            if head_type != "linear":
                raise ValueError("pixel_skip needs head_type='linear'")
            if task_type == TaskType.SEGMENTATION:
                self.pixel_skip_mode = "dense"
                self.pixel_space_output = True
            elif use_center_token:
                self.pixel_skip_mode = "center"
            else:
                logger.warning(
                    f"pixel_skip ignored: {task_type} head pools the token grid "
                    "(not per-pixel)"
                )
        self.pixel_skip: PixelSkipMLP | None = (
            PixelSkipMLP() if self.pixel_skip_mode is not None else None
        )

    def _init_head(
        self,
        emb_dim: int,
        device: torch.device,
        grid_size: int | None = None,
        label_size: int | None = None,
    ) -> None:
        """Initialize the head based on the embedding dimension."""
        if self.r4b is not None:
            # R4BHead builds its own layers on its first forward.
            self._inited = True
            return
        if self.pixel_skip is not None:
            # Per-pixel (or center-pixel) linear head on [location token, pixel skip].
            self._head = nn.Linear(
                emb_dim + self.pixel_skip.out_dim, self.num_classes, bias=True
            ).to(device=device)
            self._inited = True
            return
        if self.head_type == "convskip":
            self._head = ConvSkipHead(in_dim=emb_dim, num_classes=self.num_classes)
        elif self.head_type in ("multilevel", "multilevelskip"):
            self._head = MultiLevelHead(
                in_dim=emb_dim,
                num_classes=self.num_classes,
                num_intermediate=len(self.multilevel_blocks),
                use_conv_skip=self.head_type == "multilevelskip",
            )
        elif self.head_type == "unet":
            # Per-pixel decoder; num_classes=1 yields dense regression values.
            self._head = UNetDecoder(
                in_dim=emb_dim,
                num_classes=self.num_classes,
                patch_size=self.patch_size,
            )
        elif self.task_type in (
            TaskType.CLASSIFICATION,
            TaskType.PER_PIXEL_REGRESSION,
            TaskType.WINDOW_REGRESSION,
        ):
            self._head = nn.Linear(emb_dim, self.num_classes, bias=True)
        else:
            if self.linear_head_fix and grid_size and label_size:
                if label_size % grid_size != 0:
                    raise ValueError(
                        f"label size {label_size} not a multiple of grid {grid_size}"
                    )
                self.logit_patch = label_size // grid_size
            logits_per_patch = int(self.num_classes * self.logit_patch**2)
            self._head = nn.Linear(emb_dim, logits_per_patch, bias=True)

        self._head = self._head.to(device=device)
        self._inited = True

    def forward(
        self, batch: MaskedOlmoEarthSample, labels: torch.Tensor, is_train: bool = True
    ) -> torch.Tensor:
        """Forward pass through the model and head."""
        dev = next(self.wrapper.parameters()).device
        batch = stride_timesteps(batch, self.timestep_stride)
        if self.r4b is not None:
            self.r4b.begin(batch)
        emb, labels = self.wrapper(batch, labels, is_train=is_train)
        emb = cast(torch.Tensor, emb)
        emb_dim = emb.shape[-1]
        if not self._inited:
            spatial = emb.dim() == 4 and labels.dim() >= 3
            self._init_head(
                emb_dim,
                dev,
                grid_size=emb.shape[1] if spatial else None,
                label_size=labels.shape[-1] if spatial else None,
            )
        if emb.device != dev:
            emb = emb.to(dev, non_blocking=True)
        if self.r4b is not None:
            out = self.r4b(
                emb,
                batch,
                self.wrapper.__dict__.get("last_intermediates"),
                self.wrapper.__dict__.get("last_tokens_and_masks"),
                reduce=self.r4b_reduce,
            )
        elif self.head_type == "convskip":
            out = self._head(emb, batch, stem=pretrained_conv_skip_stem(self.backbone))
        elif self.head_type in ("multilevel", "multilevelskip"):
            out = self._head(
                emb,
                self.wrapper.__dict__.get("last_intermediates") or [],
                batch,
                stem=pretrained_conv_skip_stem(self.backbone),
            )
        elif self.pixel_skip_mode == "dense":
            skip = self.pixel_skip(batch)  # (B, H, W, S)
            if emb.shape[1:3] != skip.shape[1:3]:
                emb = F.interpolate(
                    emb.permute(0, 3, 1, 2),
                    size=skip.shape[1:3],
                    mode="bilinear",
                    align_corners=False,
                ).permute(0, 2, 3, 1)
            out = self._head(torch.cat([emb, skip.to(emb.dtype)], dim=-1))
            out = out.permute(0, 3, 1, 2)  # pixel space (B, C, H, W)
        elif self.pixel_skip_mode == "center":
            skip = self.pixel_skip(center_pixel_batch(batch))[:, 0, 0]  # (B, S)
            out = self._head(torch.cat([emb, skip.to(emb.dtype)], dim=-1))
        else:
            out = self._head(emb)
        if self.task_type in (
            TaskType.PER_PIXEL_REGRESSION,
            TaskType.WINDOW_REGRESSION,
        ):
            out = out * self.reg_std.to(out.dtype) + self.reg_mean.to(out.dtype)
        return out, labels


def to_device(
    masked: MaskedOlmoEarthSample, device: torch.device
) -> MaskedOlmoEarthSample:
    """Move a MaskedOlmoEarthSample to a device with appropriate dtypes."""
    d = masked.as_dict()
    for k, v in d.items():
        if k == "timestamps":
            d[k] = v.to(device=device)
        else:
            d[k] = v.to(device=device, dtype=torch.bfloat16)
    return MaskedOlmoEarthSample.from_dict(d)


def snapshot_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Clone a module's state dict onto CPU for later restoration."""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def set_backbone_trainable(backbone: nn.Module, requires_grad: bool) -> None:
    """Toggle gradient computation for backbone parameters."""
    for param in backbone.parameters():
        param.requires_grad = requires_grad
