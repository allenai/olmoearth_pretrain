"""Second batch of Strata losses for the v1.3 recipe (card t-fb89zv).

Each piece is training-only and built only when its config is set:

* **split** (:class:`SplitInvarianceConfig`): Galileo-style split views. The main pass
  keeps the release masking and trains the MIM/supervision/student as before. A second
  student pass sees a *time-block* view of the first ``view_fraction`` samples of each
  microbatch: every encode-decode token except one contiguous span of 1-4 present
  timesteps (all sensors). Its register grid, through a predictor, must match an EMA
  copy of the encoder that sees every token (``olmoearth_strata`` ``mask_mix_view`` +
  ``split_views``).
* **mixup** (:class:`MixupConfig`): for ``frac`` of each microbatch, every token cell's
  timesteps are slot-mixed with the cell half a crop away (per cell a share ``alpha``,
  per (cell, t) a draw), under the main pass's masks. The mixed pass's registers,
  through a predictor, must match the share-weighted interpolation of the main pass's
  stop-grad registers at the two source cells (TESSERA / Strata ``_mixup_loss``).
* **resid_rec** (:class:`ResidRecConfig`): Strata hrec on OE's decoder. A head on each
  decoded S2/S1/Landsat token regresses (L1) the drawn target pixel's bands at that
  timestep minus the pixel's mean over its non-missing timesteps.

The register-grid losses share :func:`register_match_loss`. Plain ``1 - cos`` collapsed
the OE register grid in v1_3_emainv, so the default here is ``"ccos"``: ``1 - cos``
after centering predictions and targets over each sample's sampled cells, which a
position-independent grid cannot satisfy (its centered prediction is zero).
"""

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.pixel_targets import gather_pixels
from olmoearth_pretrain.nn.strata_aux import EmaInvariancePredictor
from olmoearth_pretrain.train.loss import ModalityPatchDiscriminationMaskedNegativesVec

_MASK_SUFFIX = "_mask"


def head_of_batch(batch: MaskedOlmoEarthSample, n: int) -> MaskedOlmoEarthSample:
    """The first ``n`` samples of ``batch``."""
    updates = {
        name: getattr(batch, name)[:n]
        for name in batch._fields
        if getattr(batch, name) is not None
    }
    return batch._replace(**updates)


def encode_decode_modalities(
    batch: MaskedOlmoEarthSample, only_decode: set[str]
) -> list[str]:
    """Present multitemporal spatial modalities the encoder can see (S2/S1/Landsat)."""
    names = []
    for name in batch.modalities:
        if name in only_decode:
            continue
        spec = Modality.get(name)
        if spec.is_spatial and spec.is_multitemporal:
            names.append(name)
    return names


# =========================================================================================
# Shared register-grid loss
# =========================================================================================


def register_match_loss(
    predictor: nn.Module,
    student: Tensor,
    target: Tensor,
    valid: Tensor | None,
    loss_type: str,
    num_cells: int,
    tau: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Match ``predictor(student)`` to the stop-grad ``target`` on sampled cells.

    Args:
        predictor: MLP on the student registers.
        student: ``[B, N, D]`` student registers (with grad).
        target: ``[B, N, D]`` targets (detached here).
        valid: ``[B, N]`` cells that may be sampled, or None for all.
        loss_type: ``"ccos"`` (centered 1 - cos), ``"cos"`` or ``"disc"`` (within-sample
            InfoNCE against centered targets, as ``strata_aux`` emainv).
        num_cells: Cells sampled per sample.
        tau: InfoNCE temperature for ``"disc"``.

    Returns:
        (unweighted loss, metrics)
    """
    batch, n, dim = student.shape
    target = target.detach().float()
    if valid is None:
        valid = torch.ones(batch, n, dtype=torch.bool, device=student.device)
    k = min(num_cells, n)
    scores = torch.rand(batch, n, device=student.device).masked_fill(~valid, -1.0)
    idx = scores.topk(k, dim=1).indices
    ok = valid.gather(1, idx)  # [B, k]
    okf = ok.float().unsqueeze(-1)
    pick = student.gather(1, idx.unsqueeze(-1).expand(-1, -1, dim))
    tgt = target.gather(1, idx.unsqueeze(-1).expand(-1, -1, dim))
    pred = predictor(pick).float()
    count = okf.sum(1, keepdim=True).clamp(min=1)
    tgt_c = tgt - (tgt * okf).sum(1, keepdim=True) / count
    pred_c = pred - (pred * okf).sum(1, keepdim=True) / count
    # Samples with fewer than two valid cells have nothing to center against.
    ok = ok & (ok.sum(1, keepdim=True) >= 2)
    if loss_type == "ccos":
        cos = F.cosine_similarity(pred_c, tgt_c, dim=-1, eps=1e-6)
        loss = ((1.0 - cos) * ok.float()).sum() / ok.float().sum().clamp(min=1)
    elif loss_type == "cos":
        cos = F.cosine_similarity(pred, tgt, dim=-1, eps=1e-6)
        loss = ((1.0 - cos) * ok.float()).sum() / ok.float().sum().clamp(min=1)
    elif loss_type == "disc":
        masks = torch.where(
            ok,
            torch.full_like(idx, MaskValue.DECODER.value),
            torch.full_like(idx, MaskValue.MISSING.value),
        )
        loss_fn = ModalityPatchDiscriminationMaskedNegativesVec(tau=tau)
        with torch.autocast(student.device.type, enabled=False):
            loss = loss_fn._compute_modality_loss_parallel(pred, masks, tgt_c, "match")
    else:
        raise ValueError(f"unknown register_match loss {loss_type!r}")
    with torch.no_grad():
        okw = ok.float()
        denom = okw.sum().clamp(min=1)
        raw_cos = (F.cosine_similarity(pick.float(), tgt, dim=-1) * okw).sum() / denom
        centered_cos = (
            F.cosine_similarity(pred_c, tgt_c, dim=-1, eps=1e-6) * okw
        ).sum() / denom
        unit = F.normalize(tgt, dim=-1)
        sub = unit[:, : min(k, 256)]
        within = torch.einsum("bnd,bmd->bnm", sub, sub).mean()
    metrics = {
        "loss_unweighted": loss.detach(),
        "student_target_cos": raw_cos,
        "pred_target_centered_cos": centered_cos,
        "target_within_sample_cos": within,
        "cells_per_sample": ok.float().sum(1).mean(),
    }
    return loss, metrics


# =========================================================================================
# split: time-block view -> EMA full-view teacher
# =========================================================================================


@dataclass
class SplitInvarianceConfig(Config):
    """Time-block student view vs an EMA full-view teacher (Strata ``split``).

    Args:
        weight: Loss weight.
        ema_start: Teacher momentum at step 0 (linear to ``ema_end``).
        ema_end: Teacher momentum at the last step.
        predictor_hidden_dim: Predictor MLP width.
        loss: See :func:`register_match_loss`.
        num_cells: Cells sampled per sample.
        tau: InfoNCE temperature for ``loss="disc"``.
        view_fraction: Fraction of each microbatch that gets the time-block view (the
            view encodes nearly every token, so it is the expensive part).
        block_min: Shortest hidden span, in present timesteps.
        block_max: Longest hidden span (capped at present timesteps - 1).
    """

    weight: float = 1.0
    ema_start: float = 0.996
    ema_end: float = 1.0
    predictor_hidden_dim: int = 2048
    loss: str = "ccos"
    num_cells: int = 256
    tau: float = 0.1
    view_fraction: float = 0.25
    block_min: int = 1
    block_max: int = 4

    def build_predictor(self, register_dim: int) -> EmaInvariancePredictor:
        """Build the predictor."""
        return EmaInvariancePredictor(register_dim, self.predictor_hidden_dim)


def draw_time_blocks(present: Tensor, block_min: int, block_max: int) -> Tensor:
    """One contiguous span of present timesteps per sample.

    Args:
        present: ``[B, T]`` bool, timesteps with any non-missing encode-decode token.
        block_min: Shortest span.
        block_max: Longest span (capped at the sample's present count - 1).

    Returns:
        ``[B, T]`` bool, the hidden timesteps (all False if fewer than 2 present).
    """
    batch, num_t = present.shape
    hide = torch.zeros_like(present)
    present_cpu = present.cpu()
    for b in range(batch):
        steps = torch.nonzero(present_cpu[b]).flatten().tolist()
        if len(steps) < 2:
            continue
        hi = min(block_max, len(steps) - 1)
        lo = min(block_min, hi)
        length = int(torch.randint(lo, hi + 1, ()).item())
        start = int(torch.randint(0, len(steps) - length + 1, ()).item())
        hide[b, steps[start : start + length]] = True
    return hide


def time_block_view(
    batch: MaskedOlmoEarthSample,
    only_decode: set[str],
    block_min: int,
    block_max: int,
) -> tuple[MaskedOlmoEarthSample, Tensor]:
    """Every non-missing encode-decode token visible except one time block.

    Decode-only modalities keep their masks (the encoder skips them). Static
    encode-decode modalities, if any, are fully visible.

    Returns:
        (the view, ``[B, T]`` hidden timesteps)
    """
    names = encode_decode_modalities(batch, only_decode)
    present: Tensor | None = None
    for name in names:
        mask = getattr(batch, f"{name}{_MASK_SUFFIX}")
        not_missing = (mask != MaskValue.MISSING.value).any(-1)  # [B, H, W, T]
        p = not_missing.any(dim=2).any(dim=1)  # [B, T]
        present = p if present is None else present | p
    if present is None:
        raise ValueError("time_block_view needs a multitemporal encoder modality")
    hide = draw_time_blocks(present, block_min, block_max)
    updates: dict[str, Any] = {}
    for name in batch.modalities:
        if name in only_decode:
            continue
        mask_name = f"{name}{_MASK_SUFFIX}"
        mask = getattr(batch, mask_name, None)
        if mask is None:
            continue
        missing = mask == MaskValue.MISSING.value
        visible = torch.full_like(mask, MaskValue.ONLINE_ENCODER.value)
        if name in names:
            hidden = hide[:, None, None, :, None].expand_as(mask)
            visible = torch.where(
                hidden,
                torch.full_like(mask, MaskValue.TARGET_ENCODER_ONLY.value),
                visible,
            )
        updates[mask_name] = torch.where(missing, mask, visible)
    return batch._replace(**updates), hide


# =========================================================================================
# mixup
# =========================================================================================


@dataclass
class MixupConfig(Config):
    """Slot mixup with the cell half a crop away (Strata/TESSERA mixup).

    Args:
        weight: Loss weight.
        frac: Fraction of each microbatch that gets the extra mixed pass.
        predictor_hidden_dim: Predictor MLP width.
        loss: See :func:`register_match_loss`.
        num_cells: Cells sampled per sample.
        tau: InfoNCE temperature for ``loss="disc"``.
    """

    weight: float = 1.0
    frac: float = 0.25
    predictor_hidden_dim: int = 2048
    loss: str = "ccos"
    num_cells: int = 256
    tau: float = 0.1

    def build_predictor(self, register_dim: int) -> EmaInvariancePredictor:
        """Build the predictor."""
        return EmaInvariancePredictor(register_dim, self.predictor_hidden_dim)


def mix_batch(
    batch: MaskedOlmoEarthSample,
    patch_size: int,
    grid: tuple[int, int],
    only_decode: set[str],
) -> tuple[MaskedOlmoEarthSample, Tensor, Tensor, tuple[int, int]]:
    """Slot-mix each token cell's timesteps with the cell ``(h//2, w//2)`` away.

    Data and masks of every multitemporal encode-decode modality are taken per
    (cell, t) from the cell itself (probability ``alpha_cell ~ U(0, 1)``) or from its
    rolled partner. Decode-only modalities are left alone (the mixed pass is
    encoder-only).

    Returns:
        (mixed batch, ``[B, h, w]`` share of the mixed cell's VISIBLE tokens that come
        from the cell itself, ``[B, h, w]`` cells with any visible token, the roll in
        tokens ``(dh, dw)``)
    """
    h, w = grid
    shift = (h // 2, w // 2)
    names = encode_decode_modalities(batch, only_decode)
    num_t = batch.timestamps.shape[1]
    nb = batch.batch_size
    device = batch.timestamps.device
    alpha = torch.rand(nb, h, w, 1, device=device)
    sel = torch.rand(nb, h, w, num_t, device=device) < alpha  # [B, h, w, T]
    sel_px = sel.repeat_interleave(patch_size, 1).repeat_interleave(patch_size, 2)
    px_shift = (shift[0] * patch_size, shift[1] * patch_size)
    updates: dict[str, Any] = {}
    from_self = torch.zeros(nb, h, w, device=device)
    total = torch.zeros(nb, h, w, device=device)
    for name in names:
        data = getattr(batch, name)
        mask_name = f"{name}{_MASK_SUFFIX}"
        mask = getattr(batch, mask_name)
        rolled = torch.roll(data, shifts=px_shift, dims=(1, 2))
        rolled_mask = torch.roll(mask, shifts=px_shift, dims=(1, 2))
        s = sel_px[..., None]
        updates[name] = torch.where(s, data, rolled)
        mixed_mask = torch.where(s, mask, rolled_mask)
        updates[mask_name] = mixed_mask
        # Token-level visibility: masks are constant within a patch.
        cell_mask = mixed_mask[:, ::patch_size, ::patch_size]  # [B, h, w, T, bs]
        vis = (cell_mask == MaskValue.ONLINE_ENCODER.value).float().sum(-1)
        from_self = from_self + (vis * sel.float()).sum(-1)
        total = total + vis.sum(-1)
    share = from_self / total.clamp(min=1)
    return batch._replace(**updates), share, total > 0, shift


def mixup_targets(
    registers: Tensor,
    share: Tensor,
    shift: tuple[int, int],
    patch_size: int,
    latent_stride: int,
) -> tuple[Tensor, Tensor]:
    """Share-weighted interpolation of unit registers at the two source cells.

    Args:
        registers: ``[B, H_r, W_r, D]`` main-pass registers (stop-grad).
        share: ``[B, h, w]`` from :func:`mix_batch`.
        shift: Token roll ``(dh, dw)``.
        patch_size: Patch size of the pass.
        latent_stride: Register stride (divides ``patch_size``).

    Returns:
        (``[B, H_r, W_r, D]`` targets, ``[B, H_r, W_r]`` per-register share)
    """
    per_cell = patch_size // latent_stride
    share_r = share.repeat_interleave(per_cell, 1).repeat_interleave(per_cell, 2)
    unit = F.normalize(registers.detach().float(), dim=-1)
    reg_shift = (shift[0] * per_cell, shift[1] * per_cell)
    partner = torch.roll(unit, shifts=reg_shift, dims=(1, 2))
    a = share_r.unsqueeze(-1)
    return F.normalize(a * unit + (1 - a) * partner, dim=-1), share_r


# =========================================================================================
# resid_rec
# =========================================================================================


@dataclass
class ResidRecConfig(Config):
    """Residual pixel regression on decoded tokens (Strata hrec).

    Args:
        modalities: Sensor modalities with a head.
        weight: Loss weight.
        target_scale: Multiplies the (normalized) residual. OE's computed normalization
            maps mean +- 2 std to [0, 1], so 4.0 puts the residual in std units, the
            scale Strata's L1 ran at.
        min_timesteps: Pixels need this many non-missing timesteps for a residual.
    """

    modalities: tuple[str, ...] = ("sentinel2_l2a", "sentinel1", "landsat")
    weight: float = 1.0
    target_scale: float = 4.0
    min_timesteps: int = 2


class ResidRecHead(nn.Module):
    """Per (modality, band set) ``LN -> Linear`` from decoded tokens to bands."""

    def __init__(self, token_dim: int, bands: dict[str, list[int]]) -> None:
        """``bands``: ``{"<modality>__<bandset>": band count}`` widths."""
        super().__init__()
        self.heads = nn.ModuleDict(
            {
                key: nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, n))
                for key, n in bands.items()
            }
        )

    def forward(self, key: str, tokens: Tensor) -> Tensor:
        """``[..., D] -> [..., n_bands]``."""
        return self.heads[key](tokens)


def resid_rec_head_widths(
    config: ResidRecConfig, tokenization_config: Any
) -> dict[str, int]:
    """Head output widths for every (modality, band set)."""
    widths = {}
    for name in config.modalities:
        if tokenization_config is not None:
            indices = tokenization_config.get_bandset_indices(name)
        else:
            indices = Modality.get(name).bandsets_as_indices()
        for i, idx in enumerate(indices):
            widths[f"{name}__{i}"] = len(idx)
    return widths


def resid_rec_loss(
    head: ResidRecHead,
    config: ResidRecConfig,
    decoded: Any,
    batch: MaskedOlmoEarthSample,
    pixel_offsets: Tensor | None,
    patch_size: int,
    tokenization_config: Any,
) -> tuple[Tensor | None, dict[str, Tensor]]:
    """L1 between head(decoded token) and the target pixel's temporal residual.

    The target pixel is the drawn pixel of each cell (``pixel_offsets``, shared draw) or
    the cell itself at patch size 1 / without pixel targets (then the cell's mean pixel).
    """
    unmasked = batch.unmask()
    if pixel_offsets is not None:
        pixels = gather_pixels(unmasked, pixel_offsets, patch_size)
    else:
        pixels = unmasked
    total: Tensor | None = None
    metrics: dict[str, Tensor] = {}
    for name in config.modalities:
        tokens = getattr(decoded, name, None)
        if tokens is None:
            continue
        token_mask = getattr(decoded, f"{name}{_MASK_SUFFIX}")
        x = getattr(pixels, name).float()  # [B, h', w', T, C]
        if pixel_offsets is None and patch_size > 1:
            b, hh, ww, t, c = x.shape
            missing_px = (x == MISSING_VALUE).any(-1, keepdim=True)
            xs = torch.where(missing_px, torch.zeros_like(x), x)
            xs = xs.reshape(
                b, hh // patch_size, patch_size, ww // patch_size, patch_size, t, c
            )
            cnt = (
                (~missing_px)
                .float()
                .reshape(
                    b, hh // patch_size, patch_size, ww // patch_size, patch_size, t, 1
                )
            )
            num = xs.sum((2, 4))
            den = cnt.sum((2, 4))
            x = torch.where(
                den > 0, num / den.clamp(min=1), torch.full_like(num, MISSING_VALUE)
            )
        if tokenization_config is not None:
            indices = tokenization_config.get_bandset_indices(name)
        else:
            indices = Modality.get(name).bandsets_as_indices()
        for i, idx in enumerate(indices):
            xb = x[..., idx]  # [B, h, w, T, n]
            ok_t = (xb != MISSING_VALUE).all(-1)  # [B, h, w, T]
            okf = ok_t.float().unsqueeze(-1)
            n_t = okf.sum(3, keepdim=True)
            mean = (torch.where(ok_t.unsqueeze(-1), xb, torch.zeros_like(xb))).sum(
                3, keepdim=True
            ) / n_t.clamp(min=1)
            target = (xb - mean) * config.target_scale
            use = (
                ok_t
                & (n_t.squeeze(-1) >= config.min_timesteps)
                & (token_mask[..., i] == MaskValue.DECODER.value)
            )
            pred = head(f"{name}__{i}", tokens[..., i, :]).float()
            err = (
                pred - torch.where(use.unsqueeze(-1), target, torch.zeros_like(target))
            ).abs()
            err = err.mean(-1)
            usef = use.float()
            loss = (err * usef).sum() / usef.sum().clamp(min=1)
            total = loss if total is None else total + loss
            metrics[f"resid_rec/{name}_{i}"] = loss.detach()
            metrics[f"resid_rec/{name}_{i}_tokens"] = usef.sum().detach()
    # Replicated DP all-reduces one flat buffer of every grad, so every head
    # parameter needs a grad on every rank, whatever modalities this batch has.
    touch = zero_touch(head)
    total = touch if total is None else config.weight * total + touch
    return total, metrics


def zero_touch(module: nn.Module) -> Tensor:
    """``0 * sum(params)``: gives every parameter of ``module`` a (zero) grad."""
    return sum(p.sum() for p in module.parameters()) * 0.0
