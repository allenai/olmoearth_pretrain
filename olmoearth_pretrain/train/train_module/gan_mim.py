"""Masked pixel modeling with an L1 + adversarial (GAN) loss.

The generator is the LatentMIM encoder -> register grid -> decoder, followed by the
model's ``pixel_head``: it predicts the pixels of the DECODER tokens. Losses:

* ``L1`` between the predicted and real pixels of the DECODER tokens.
* A per-patch discriminator (``model.discriminator``, a ``Predictor`` with
  ``keep_input_tokens``) whose queries are the DECODER tokens carrying real or
  generated pixels, embedded by the main encoder's patch embeddings (band dropout
  off), and which cross-attends the register grid. One logit per masked token.

Gradient routing (one optimizer, one backward):

* Discriminator loss: non-saturating BCE on real (label 1) and generated (label 0)
  tokens. The generated pixels are detached; the registers are NOT, so this loss
  trains the discriminator decoder and also the encoder + Perceiver (and the patch
  embeddings it reuses). With ``disc_trains_encoder=False`` the registers and the
  patch embeddings' parameters are detached for this loss too, so it trains only the
  discriminator decoder.
* Generator adversarial loss: ``softplus(-logit)`` on the generated tokens through a
  discriminator whose parameters (and the patch embeddings') are detached
  (``torch.func.functional_call``), with detached registers. Its gradient reaches only
  the generated pixels, and from them the pixel head, decoder, Perceiver and encoder
  (in their generator role).
* The adversarial term is scaled by the VQGAN/GAN-MAE adaptive weight
  ``|grad_w L1| / |grad_w L_adv|`` at the decoder's output layer, times a linear
  warmup ramp. The discriminator loss runs from step 0.

With ``adversarial=False`` this is plain L1 masked pixel modeling (the baseline).
"""

from dataclasses import dataclass, field
from logging import getLogger
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.gan import (
    band_indices,
    bandset_mask_to_bands,
    composite_sample,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from olmoearth_pretrain.nn.supervision_head import compute_supervision_loss
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)

logger = getLogger(__name__)

DISCRIMINATOR_PREFIX = "discriminator."


@dataclass
class GANMIMTrainModuleConfig(LatentMIMTrainModuleConfig):
    """Config for :class:`GANMIMTrainModule` (see the module docstring).

    Args:
        pixel_modalities: Modalities whose DECODER tokens are reconstructed and
            discriminated.
        supervision_only_modalities: Decode-only modalities that only feed the
            supervision heads: their DECODER tokens are re-marked
            TARGET_ENCODER_ONLY before the forward, so the generator never decodes
            them (the heads read the raw values from the batch).
        adversarial: Use the discriminator (False = L1-only baseline).
        l1_weight: Weight of the L1 pixel loss.
        adv_weight: Weight of the generator's adversarial term (times the adaptive
            weight when ``adaptive_adv_weight``).
        adaptive_adv_weight: Scale the adversarial term by
            ``|grad L1| / |grad L_adv|`` at the decoder output layer.
        max_adaptive_weight: Clamp for the adaptive weight.
        adv_warmup_start_step / adv_warmup_end_step: The adversarial term ramps
            linearly from 0 to 1 between these steps.
        disc_loss_weight: Weight of the discriminator loss.
        disc_trains_encoder: Let the discriminator loss train the shared encoder,
            Perceiver and patch embeddings (True) or only the discriminator decoder
            (False: detached registers and patch-embedding parameters).
        disc_max_grad_norm: Separate gradient clipping for the discriminator
            decoder (``max_grad_norm`` clips everything else).
    """

    pixel_modalities: list[str] = field(
        default_factory=lambda: [
            Modality.SENTINEL2_L2A.name,
            Modality.SENTINEL1.name,
            Modality.LANDSAT.name,
        ]
    )
    supervision_only_modalities: list[str] = field(default_factory=list)
    adversarial: bool = True
    l1_weight: float = 1.0
    adv_weight: float = 1.0
    adaptive_adv_weight: bool = True
    max_adaptive_weight: float = 1e4
    adv_warmup_start_step: int = 10_000
    adv_warmup_end_step: int = 20_000
    disc_loss_weight: float = 1.0
    disc_trains_encoder: bool = True
    disc_max_grad_norm: float | None = 1.0

    def build(
        self,
        model: LatentMIM,
        device: torch.device | None = None,
    ) -> "GANMIMTrainModule":
        """Build the :class:`GANMIMTrainModule`."""
        kwargs = self.prepare_kwargs()
        return GANMIMTrainModule(model=model, device=device, **kwargs)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``values`` over boolean ``mask`` without a host sync (0 if empty)."""
    maskf = mask.to(values.dtype)
    return (values * maskf).sum() / maskf.sum().clamp(min=1.0)


class GANMIMTrainModule(LatentMIMTrainModule):
    """L1 + adversarial masked pixel modeling on the LatentMIM generator."""

    def __init__(
        self,
        *args: Any,
        pixel_modalities: list[str] | None = None,
        supervision_only_modalities: list[str] | None = None,
        adversarial: bool = True,
        l1_weight: float = 1.0,
        adv_weight: float = 1.0,
        adaptive_adv_weight: bool = True,
        max_adaptive_weight: float = 1e4,
        adv_warmup_start_step: int = 10_000,
        adv_warmup_end_step: int = 20_000,
        disc_loss_weight: float = 1.0,
        disc_trains_encoder: bool = True,
        # None-valued config fields are dropped by prepare_kwargs, so None here.
        disc_max_grad_norm: float | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; see :class:`GANMIMTrainModuleConfig` for the arguments."""
        super().__init__(*args, **kwargs)
        if self.pixel_targets:
            raise ValueError("GANMIMTrainModule reconstructs whole patches")
        if self.model.pixel_head is None:
            raise ValueError("GANMIMTrainModule requires model.pixel_head")
        if adversarial and self.model.discriminator is None:
            raise ValueError("adversarial=True requires model.discriminator")
        if not adversarial and self.model.discriminator is not None:
            raise ValueError("the L1-only baseline should not build a discriminator")
        if adv_warmup_end_step < adv_warmup_start_step:
            raise ValueError("adv_warmup_end_step must be >= adv_warmup_start_step")
        self.pixel_modalities = list(
            pixel_modalities
            or GANMIMTrainModuleConfig.__dataclass_fields__[
                "pixel_modalities"
            ].default_factory()  # type: ignore[misc]
        )
        self.supervision_only_modalities = list(supervision_only_modalities or [])
        self.adversarial = adversarial
        self.l1_weight = l1_weight
        self.adv_weight = adv_weight
        self.adaptive_adv_weight = adaptive_adv_weight
        self.max_adaptive_weight = max_adaptive_weight
        self.adv_warmup_start_step = adv_warmup_start_step
        self.adv_warmup_end_step = adv_warmup_end_step
        self.disc_loss_weight = disc_loss_weight
        self.disc_trains_encoder = disc_trains_encoder
        self.disc_max_grad_norm = disc_max_grad_norm
        self.total_loss_name = "l1+adv+disc" if adversarial else "l1"
        if self.model.supervision_head is not None:
            self.total_loss_name += "+supervision"
        # Adaptive weight: computed on a step's first microbatch, reused for the rest.
        self._adaptive_weight: torch.Tensor | None = None
        self._adaptive_weight_step: int = -1

    # ------------------------------------------------------------------ helpers

    def _adv_ramp(self) -> float:
        """Linear 0 -> 1 warmup factor of the generator's adversarial term."""
        step = self.trainer.global_step
        start, end = self.adv_warmup_start_step, self.adv_warmup_end_step
        if step < start:
            return 0.0
        if end == start or step >= end:
            return 1.0
        return (step - start) / (end - start)

    def _remap_supervision_only(
        self, batch: MaskedOlmoEarthSample
    ) -> MaskedOlmoEarthSample:
        """Re-mark supervision-only modalities' DECODER tokens TARGET_ENCODER_ONLY."""
        updates: dict[str, torch.Tensor] = {}
        for name in self.supervision_only_modalities:
            mask_name = MaskedOlmoEarthSample.get_masked_modality_name(name)
            mask = getattr(batch, mask_name, None)
            if mask is None:
                continue
            updates[mask_name] = torch.where(
                mask == MaskValue.DECODER.value,
                torch.full_like(mask, MaskValue.TARGET_ENCODER_ONLY.value),
                mask,
            )
        return batch._replace(**updates) if updates else batch

    def _pixel_only(self, sample: MaskedOlmoEarthSample) -> MaskedOlmoEarthSample:
        """``sample`` restricted to the pixel modalities (plus timestamps)."""
        updates: dict[str, Any] = {}
        for name in sample.modalities:
            if name not in self.pixel_modalities:
                updates[name] = None
                updates[MaskedOlmoEarthSample.get_masked_modality_name(name)] = None
        return sample._replace(**updates) if updates else sample

    def _l1(self, pixels: TokensAndMasks, batch: MaskedOlmoEarthSample) -> torch.Tensor:
        """Mean absolute error over the DECODER pixels of all pixel modalities."""
        tok_cfg = self.model.encoder.patch_embeddings.tokenization_config
        total = torch.zeros([], device=self.device)
        count = torch.zeros([], device=self.device)
        for name in self.pixel_modalities:
            pred = getattr(pixels, name, None)
            target = getattr(batch, name, None)
            if pred is None or target is None:
                continue
            mask = getattr(batch, MaskedOlmoEarthSample.get_masked_modality_name(name))
            decode = bandset_mask_to_bands(
                mask == MaskValue.DECODER.value, name, tok_cfg
            )
            idx = torch.tensor(
                band_indices(name, tok_cfg), dtype=torch.long, device=target.device
            )
            err = (pred.float() - target.index_select(-1, idx).float()).abs()
            total = total + torch.where(decode, err, torch.zeros_like(err)).sum()
            count = count + decode.sum()
        return total / count.clamp(min=1.0)

    def _disc_logits(
        self,
        sample: MaskedOlmoEarthSample,
        patch_size: int,
        registers: torch.Tensor,
        register_positions: torch.Tensor | None,
        frozen: bool,
        frozen_embeddings: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token logits and DECODER mask, flattened over all pixel modalities.

        ``frozen`` runs the patch embeddings and the discriminator with detached
        parameters, so gradients flow only to the inputs (the generated pixels).
        ``frozen_embeddings`` (default: ``frozen``) detaches only the patch embeddings'
        parameters.
        """
        if frozen_embeddings is None:
            frozen_embeddings = frozen
        patch_embeddings = self.model.encoder.patch_embeddings
        discriminator = self.model.discriminator
        assert discriminator is not None
        sample = self._pixel_only(sample)
        was_training = patch_embeddings.training
        patch_embeddings.train(False)  # no band dropout on the discriminator input
        try:
            if frozen_embeddings:
                pe_params = {
                    n: p.detach() for n, p in patch_embeddings.named_parameters()
                }
                tokens = functional_call(
                    patch_embeddings, pe_params, (sample, patch_size)
                )
            else:
                tokens = patch_embeddings(sample, patch_size)
        finally:
            patch_embeddings.train(was_training)
        disc_kwargs = dict(
            timestamps=sample.timestamps,
            patch_size=patch_size,
            registers=registers,
            register_positions=register_positions,
        )
        disc_input = TokensAndMasks(**tokens)
        if frozen:
            d_params = {n: p.detach() for n, p in discriminator.named_parameters()}
            out = functional_call(discriminator, d_params, (disc_input,), disc_kwargs)
        else:
            out = discriminator(disc_input, **disc_kwargs)
        logits, masks = [], []
        for name in self.pixel_modalities:
            modality_logits = getattr(out, name, None)
            if modality_logits is None:
                continue
            mask = getattr(out, MaskedOlmoEarthSample.get_masked_modality_name(name))
            logits.append(modality_logits.float().reshape(-1))
            masks.append((mask == MaskValue.DECODER.value).reshape(-1))
        return torch.cat(logits), torch.cat(masks)

    def _compute_adaptive_weight(
        self, l1: torch.Tensor, g_adv: torch.Tensor
    ) -> torch.Tensor:
        """``|grad_w L1| / |grad_w L_adv|`` at the decoder output layer (detached)."""
        step = self.trainer.global_step
        if self._adaptive_weight is not None and self._adaptive_weight_step == step:
            return self._adaptive_weight
        last_layer = self.model.decoder.to_output_embed.weight
        l1_grad = torch.autograd.grad(l1, last_layer, retain_graph=True)[0]
        adv_grad = torch.autograd.grad(g_adv, last_layer, retain_graph=True)[0]
        weight = l1_grad.float().norm() / (adv_grad.float().norm() + 1e-4)
        weight = weight.clamp(0.0, self.max_adaptive_weight).detach()
        self._adaptive_weight = weight
        self._adaptive_weight_step = step
        return weight

    # ------------------------------------------------------------------ forward

    def model_forward(
        self,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        token_exit_cfg: dict[str, int],
    ) -> tuple[
        torch.Tensor,
        TokensAndMasks,
        TokensAndMasks,
        None,
        dict[str, Any] | None,
    ]:
        """Generator forward + L1, discriminator and adversarial losses."""
        batch = self._remap_supervision_only(batch)
        metrics: dict[str, Any] = {}
        with self._model_forward_context():
            (
                latent,
                decoded,
                _,
                _,
                extra_metrics,
                supervision_preds,
                student_outputs,
            ) = self.model(batch, patch_size)
            assert self.model.pixel_head is not None
            pixels = self.model.pixel_head(decoded, patch_size)

            real_logits = fake_logits = gen_logits = None
            ramp = self._adv_ramp() if self.adversarial else 0.0
            if self.adversarial:
                assert student_outputs is not None
                grid = student_outputs["register_grid"]
                grid_positions = student_outputs["register_positions"]
                # Registers seen by the discriminator loss (detached unless it also
                # trains the encoder).
                d_grid = grid if self.disc_trains_encoder else grid.detach()
                d_frozen_embeddings = not self.disc_trains_encoder
                tok_cfg = self.model.encoder.patch_embeddings.tokenization_config
                detached_pixels = TokensAndMasks(
                    **{
                        k: (v.detach() if k in self.pixel_modalities else v)
                        for k, v in pixels.as_dict().items()
                    }
                )
                real_logits, real_mask = self._disc_logits(
                    batch,
                    patch_size,
                    d_grid,
                    grid_positions,
                    frozen=False,
                    frozen_embeddings=d_frozen_embeddings,
                )
                fake_logits, fake_mask = self._disc_logits(
                    composite_sample(
                        batch, detached_pixels, self.pixel_modalities, tok_cfg
                    ),
                    patch_size,
                    d_grid,
                    grid_positions,
                    frozen=False,
                    frozen_embeddings=d_frozen_embeddings,
                )
                if ramp > 0.0:
                    gen_logits, gen_mask = self._disc_logits(
                        composite_sample(batch, pixels, self.pixel_modalities, tok_cfg),
                        patch_size,
                        grid.detach(),
                        grid_positions,
                        frozen=True,
                    )

        # Losses in fp32, outside autocast (as in LatentMIMTrainModule).
        with torch.autocast(torch.device(self.device).type, enabled=False):
            l1 = self._l1(pixels, batch)
            loss = self.l1_weight * l1
            metrics["gan/l1"] = l1.detach()
            if self.adversarial:
                assert real_logits is not None and fake_logits is not None
                d_real = _masked_mean(F.softplus(-real_logits), real_mask)
                d_fake = _masked_mean(F.softplus(fake_logits), fake_mask)
                d_loss = d_real + d_fake
                loss = loss + self.disc_loss_weight * d_loss
                acc_real = _masked_mean((real_logits > 0).float(), real_mask).detach()
                acc_fake = _masked_mean((fake_logits < 0).float(), fake_mask).detach()
                metrics["gan/d_loss"] = d_loss.detach()
                metrics["gan/d_acc_real"] = acc_real
                metrics["gan/d_acc_fake"] = acc_fake
                metrics["gan/d_logit_real"] = _masked_mean(
                    real_logits.detach(), real_mask
                )
                metrics["gan/d_logit_fake"] = _masked_mean(
                    fake_logits.detach(), fake_mask
                )
                metrics[f"gan_ps/d_acc_real_ps{patch_size}"] = acc_real
                metrics[f"gan_ps/d_acc_fake_ps{patch_size}"] = acc_fake
                metrics["gan/adv_ramp"] = ramp
                if gen_logits is not None:
                    g_adv = _masked_mean(F.softplus(-gen_logits), gen_mask)
                    weight = torch.ones([], device=self.device)
                    if self.adaptive_adv_weight:
                        weight = self._compute_adaptive_weight(l1, g_adv)
                    loss = loss + ramp * self.adv_weight * weight * g_adv
                    metrics["gan/g_adv"] = g_adv.detach()
                    metrics["gan/adaptive_weight"] = weight
                    metrics[f"gan_ps/adaptive_weight_ps{patch_size}"] = weight
            if (
                supervision_preds is not None
                and self.model.supervision_head is not None
            ):
                sup_loss, per_modality_losses = compute_supervision_loss(
                    supervision_preds, batch, self.model.supervision_head
                )
                loss = loss + sup_loss
                for mod_name, mod_loss in per_modality_losses.items():
                    metrics[f"supervision/{mod_name}"] = mod_loss
        if extra_metrics:
            metrics.update(extra_metrics)
        return loss, latent, decoded, None, metrics

    # ------------------------------------------------------------------ optim

    def optim_step(self) -> None:
        """Zero-fill missing grads (keeps the replicated all-reduce aligned), then step."""
        # A modality absent from every microbatch on this rank leaves its pixel-head
        # (or patch-embedding) params without a grad while other ranks have one; the
        # flattened all-reduce would then pair up different tensors.
        for p in self.model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
        super().optim_step()

    def _clip_grad_norm(
        self,
        max_grad_norm: float,
        norm_type: float = 2.0,
        foreach: bool | None = None,
    ) -> torch.Tensor:
        """Clip the discriminator decoder and the rest of the model separately."""
        disc_params: list[nn.Parameter] = []
        other_params: list[nn.Parameter] = []
        for name, p in self.model.named_parameters():
            if p.grad is None:
                continue
            (
                disc_params if name.startswith(DISCRIMINATOR_PREFIX) else other_params
            ).append(p)
        other_norm = nn.utils.get_total_norm(
            [p.grad for p in other_params], norm_type=norm_type, foreach=foreach
        )
        nn.utils.clip_grads_with_norm_(
            other_params, max_grad_norm, other_norm, foreach=foreach
        )
        if disc_params:
            disc_norm = nn.utils.get_total_norm(
                [p.grad for p in disc_params], norm_type=norm_type, foreach=foreach
            )
            if self.disc_max_grad_norm is not None:
                nn.utils.clip_grads_with_norm_(
                    disc_params, self.disc_max_grad_norm, disc_norm, foreach=foreach
                )
            self.trainer.record_metric(
                "discriminator grad norm",
                disc_norm,
                reduce_type=None,
                namespace="optim",
            )
        return other_norm
