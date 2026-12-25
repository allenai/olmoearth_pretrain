"""Self-snapshot deep target for the lean train module (opt-in; off by default).

At a fraction of the wall-clock budget the online encoder is copied into a frozen
"snapshot" encoder (the same run's weights; never EMA-updated). From then on every step
also maps the decoder's prediction of each decoded Sentinel-2 / Sentinel-1 / Landsat
token through a light head (``LatentMIM.aux_target_head``,
:func:`~olmoearth_pretrain.nn.latent_mim.build_aux_target_head`) and scores it against
the snapshot's output for that token, computed from the UNMASKED input (every present
token of those modalities visible; no decode-only map modality). This is the dBOT /
data2vec / HuBERT-iteration-2 idea of predicting a trained network's deep features of
the full input, on top of the existing whitened frozen-projection target (which stays:
the new term is additive). The term's gradient reaches the encoder through the decoder
and the location tokens, as the v1.3 losses' do.

Target (:func:`build_snapshot_encoder`, :func:`instance_norm_tokens`):

* the snapshot is the online encoder without its AttentionPooler and contrastive head,
  cut to its first ``depth`` blocks (default: all), drop path and dropout off, band
  dropout off;
* its output is the encoder's final norm of the last kept block (``layer_avg = 1``), or
  the mean of the last ``layer_avg`` kept blocks' outputs, each layer-normalized without
  an affine (data2vec; ``Encoder.average_last_blocks``);
* ``norm="instance"`` (default) then standardizes each channel over each sample's valid
  tokens of the modality (data2vec 2.0's instance norm): it removes the component all
  tokens of a sample share, which a deep ViT's outputs are dominated by and which would
  leave the patch discrimination little to tell apart.

Loss: the patch discrimination of the base objective (per modality, negatives = the
sample's other decoded tokens of the modality, ``tau``) or ``"mse"`` (per-token mean
squared error over the channels, averaged over the decoded tokens of each modality, then
summed over the modalities, as the patch discrimination sums them). Both read only the
decoded tokens, gathered first (:func:`decoded_rows`), so the head runs on those only.

Why not the full-depth EMA target that lost before (``v13_full_depth_target``): that run
replaced the depth-0 target with an EMA of the online encoder at full depth, so the
target moved with the student and lost its low-level (spectral) content. Here the
whitened projection target is kept, the snapshot is frozen (no co-adaptation), it only
starts once the encoder has learned something, and the instance norm keeps the deep
targets discriminable.
"""

from __future__ import annotations

import copy
import inspect
import itertools

import torch
from torch import Tensor, nn

from olmoearth_pretrain.datatypes import MaskValue
from olmoearth_pretrain.nn.flexi_vit import Encoder

SELF_TARGET_NORMS = ("instance", "none")
SELF_TARGET_LOSSES = ("pd", "mse")
# When the snapshot steps' CUDA graphs are captured: with the others before step 1
# ("startup"), or each on its bucket's first step after the switch ("switch").
SELF_TARGET_CAPTURES = ("startup", "switch")


def build_snapshot_encoder(
    encoder: Encoder,
    depth: int | None = None,
    layer_avg: int = 1,
    compile_blocks: bool = False,
) -> Encoder:
    """A frozen copy of ``encoder`` that computes the self-snapshot target.

    Its weights are copied from the online encoder at the switch
    (:func:`snapshot_copy_pairs`); until then they are the online encoder's at build
    time. The copy runs in train mode (eval mode would read the padding mask on the
    host, ``Encoder._maybe_get_attn_mask``, which a CUDA graph cannot), with drop path
    and dropout removed, so it is the eval-mode function.

    Args:
        encoder: The online encoder (a plain :class:`Encoder`).
        depth: Keep the first ``depth`` blocks (None: all).
        layer_avg: Output the mean of the last ``layer_avg`` kept blocks, each
            layer-normalized without affine (1: the encoder's final norm of the last).
        compile_blocks: Compile each block as ``Encoder.apply_compile`` does.
    """
    if type(encoder) is not Encoder:
        raise ValueError(
            f"the self-snapshot target needs a plain Encoder, got {type(encoder).__name__}"
        )
    num_blocks = len(encoder.blocks)
    depth = num_blocks if depth is None else depth
    if not 1 <= depth <= num_blocks:
        raise ValueError(f"self_target_depth must be in [1, {num_blocks}], got {depth}")
    if not 1 <= layer_avg <= depth:
        raise ValueError(
            f"self_target_layer_avg must be in [1, {depth}], got {layer_avg}"
        )
    snapshot = copy.deepcopy(encoder)
    for module in snapshot.modules():
        # torch.compile's wrapper of a compiled module calls the ORIGINAL module (the
        # deepcopy copies functions by reference): drop it, recompile below.
        module._compiled_call_impl = None
        for name, value in vars(module).items():
            bound = (
                getattr(inspect.unwrap(value), "__self__", None)
                if callable(value)
                else None
            )
            if isinstance(bound, nn.Module) and bound is not module:
                raise ValueError(
                    f"{type(module).__name__}.{name} is a method patched onto another "
                    "module: build the snapshot before patching the encoder"
                )
    snapshot.attention_pooler = None
    snapshot.skip_project_aggregated = True
    snapshot.patch_embeddings.band_dropout_rate = 0.0
    snapshot.patch_embeddings.shared_resize = None
    snapshot.blocks = nn.ModuleList(list(snapshot.blocks)[:depth])
    snapshot.average_last_blocks = layer_avg
    for block in snapshot.blocks:
        if hasattr(block, "drop_path"):
            block.drop_path = nn.Identity()
    for module in snapshot.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    for p in snapshot.parameters():
        p.requires_grad_(False)
    snapshot.train()
    if compile_blocks:
        snapshot.apply_compile()
    return snapshot


def snapshot_copy_pairs(
    snapshot: nn.Module, encoder: nn.Module
) -> tuple[list[Tensor], list[Tensor]]:
    """The snapshot's parameters and buffers and the online tensors they copy (by name)."""
    sources = dict(itertools.chain(encoder.named_parameters(), encoder.named_buffers()))
    dst: list[Tensor] = []
    src: list[Tensor] = []
    for name, tensor in itertools.chain(
        snapshot.named_parameters(), snapshot.named_buffers()
    ):
        source = sources.get(name)
        if (
            source is None
            or source.shape != tensor.shape
            or source.dtype != tensor.dtype
        ):
            raise ValueError(f"the snapshot's {name} has no matching online tensor")
        if source.data_ptr() == tensor.data_ptr():
            raise ValueError(f"the snapshot's {name} shares memory with the online one")
        dst.append(tensor)
        src.append(source)
    return dst, src


def instance_norm_stats(
    tokens: Tensor, valid: Tensor, eps: float = 1e-5
) -> tuple[Tensor, Tensor]:
    """Per sample and channel: the mean and ``1 / std`` over the sample's valid tokens.

    Args:
        tokens: ``[B, N, D]`` (float).
        valid: ``[B, N]`` bool, the tokens the statistics are taken over.
        eps: Added to the (biased) variance.

    Returns:
        ``[B, 1, D]`` means and reciprocal standard deviations; a sample without valid
        tokens gets mean 0 and ``1 / sqrt(eps)``.
    """
    w = valid.unsqueeze(-1).to(tokens.dtype)
    count = w.sum(1, keepdim=True).clamp(min=1.0)
    mean = (tokens * w).sum(1, keepdim=True) / count
    var = ((tokens - mean).square() * w).sum(1, keepdim=True) / count
    return mean, torch.rsqrt(var + eps)


def instance_norm_tokens(tokens: Tensor, valid: Tensor, eps: float = 1e-5) -> Tensor:
    """``tokens`` (``[B, ..., D]``) standardized per sample and channel (fp32).

    The statistics are :func:`instance_norm_stats` over the ``valid`` (``[B, ...]``)
    tokens.
    """
    b, d = tokens.shape[0], tokens.shape[-1]
    x = tokens.float().reshape(b, -1, d)
    mean, rstd = instance_norm_stats(x, valid.reshape(b, -1), eps)
    return ((x - mean) * rstd).reshape(tokens.shape)


def decoded_rows(masks: Tensor, bound: int) -> Tensor:
    """``[B, k]`` token indices: each sample's DECODER tokens first (stable), ``k`` of them.

    ``k = min(bound, N)`` for ``masks`` ``[B, N]``; ``bound`` is a static bound on a
    sample's decoder tokens (the lean bucket's), so every decoded token is kept.
    """
    decoded = (masks == MaskValue.DECODER.value).int()
    order = decoded.sort(dim=1, descending=True, stable=True).indices
    return order[:, : min(bound, masks.shape[1])]


def rows_mse(predictions: Tensor, targets: Tensor, masks: Tensor) -> Tensor:
    """The mean over the DECODER rows of the channel-mean squared error.

    ``predictions``, ``targets``: ``[B, k, D]``; ``masks``: ``[B, k]``.
    """
    decoded = (masks == MaskValue.DECODER.value).float()
    err = (predictions.float() - targets.float()).square().mean(-1)
    return (err * decoded).sum() / decoded.sum().clamp(min=1.0)
