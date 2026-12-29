"""Simple set up of latent predictor."""

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from einops import rearrange
from torch.distributed import DeviceMesh
from torch.distributed.fsdp import (
    MixedPrecisionPolicy,
    fully_shard,
    register_fsdp_forward_method,
)

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.nn.attention import mimetic_init, resolve_zero_init_proj
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.location_token_distillation_head import (
    LocationTokenDistillationHead,
    LocationTokenDistillationHeadConfig,
)
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionHead,
    SupervisionHeadConfig,
)
from olmoearth_pretrain.nn.utils import DistributedMixins, unpack_encoder_output

logger = logging.getLogger(__name__)

# LatentMIMConfig.mimetic_init_scope values.
MIMETIC_SCOPES = ("encoder", "pooler", "decoder")
# Seed of the online patch-embedding init's random frames (patch_embed_init_stats). Not
# patch_whitening.DEFAULT_SEED, the target whitening's: frames from one seed are slices
# of one orthonormal basis, so the target's S2, S1 and Landsat frames would be the first
# columns of the online S2 frame (an accidental, partial alignment).
PATCH_EMBED_INIT_SEED = 1


class FrozenTargetProjection(nn.Module):
    """Frozen projection-only target encoder.

    When every modality exits at depth 0 and the target is never EMA-updated
    (``ema_decay=(1.0, 1.0)``), the full target-encoder copy is dead weight: the
    encoder's ``forward`` skips ``apply_attn`` entirely and the target is just the
    frozen initial projection. This module deepcopies only the pieces that
    exit-0 actually runs (``patch_embeddings`` + optional ``embedding_projector``),
    so the transformer blocks are never copied, sharded, all-gathered, or saved.

    ``project_aggregated`` is intentionally not computed: both latent-MIM train
    modules only consume ``tokens_and_masks`` from the target output.

    An encoder whose online patch embedding is not the target projection (e.g. the
    narrow tokenizer of ``nn.factorized_encoder``) supplies it with a
    ``build_target_patch_embeddings()`` method.
    """

    def __init__(self, encoder: nn.Module):
        """Copy and freeze the projection submodules of ``encoder``."""
        super().__init__()
        build_target = getattr(encoder, "build_target_patch_embeddings", None)
        self.patch_embeddings = (
            build_target()
            if build_target is not None
            else deepcopy(encoder.patch_embeddings)
        )
        self.embedding_projector = deepcopy(encoder.embedding_projector)
        for p in self.parameters():
            p.requires_grad = False

    def forward(
        self,
        x: MaskedOlmoEarthSample,
        patch_size: int,
        token_exit_cfg: dict[str, int] | None = None,
        token_select: dict[str, tuple[torch.Tensor, int]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute exit-0 targets: patch embeddings + optional projector.

        ``token_select``: project only these tokens (see
        ``MultiModalPatchEmbeddings.forward``); the others are zero.
        """
        if token_exit_cfg is not None and any(
            exit_depth > 0 for exit_depth in token_exit_cfg.values()
        ):
            raise ValueError(
                "FrozenTargetProjection only supports token_exit_cfg with all "
                f"exit depths 0, got {token_exit_cfg}. Use the full target "
                "encoder (projection_only_target=False) for deeper exits."
            )
        patchified_tokens_and_masks = self.patch_embeddings.forward(
            x, patch_size, token_select=token_select
        )
        output = TokensAndMasks(**patchified_tokens_and_masks)
        if self.embedding_projector is not None:
            output = self.embedding_projector(output)
        return {"tokens_and_masks": output}


class LatentMIM(nn.Module, DistributedMixins):
    """Latent MIM Style."""

    supports_multiple_modalities_at_once = True

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        reconstructor: torch.nn.Module | None = None,
        supervision_head: SupervisionHead | None = None,
        location_token_distillation_head: LocationTokenDistillationHead | None = None,
        projection_only_target: bool = False,
        aux_target_head: nn.Module | None = None,
        pheno_head: nn.Module | None = None,
        location_core_dims: int | None = None,
        location_core_dropout: float = 0.0,
        landuse_head: nn.Module | None = None,
        envctx_head: nn.Module | None = None,
        eucrop_head: nn.Module | None = None,
        label_heads: nn.ModuleDict | None = None,
    ):
        """Initialize the Latent MIM Style.

        Args:
            encoder: The encoder to use.
            decoder: The decoder to use.
            reconstructor: Optional reconstructor for auto-encoding.
            supervision_head: Optional supervision head for direct supervision of
                decode-only modalities from the encoder's location-token grid.
            location_token_distillation_head: Optional head that distils the location-token grid
                into the encoder's detached student (owns the per-prefix
                back-projections and computes the loss). Training-only, like the
                supervision head.
            projection_only_target: If True, the target encoder is only the frozen
                initial projection (patch embeddings + optional embedding projector)
                instead of a full copy of the encoder. Only valid when all token
                exit depths are 0 and the target is never EMA-updated
                (ema_decay=(1.0, 1.0)).
            aux_target_head: Optional head that maps the decoder's predictions to a
                second target (the lean train module's self-snapshot target; see
                :func:`build_aux_target_head`). Training-only, like the supervision
                head; ``forward`` does not run it.
            pheno_head: Optional head that maps the location tokens to per-cell
                phenology targets (the lean train module's ``pheno_target``; see
                :func:`build_pheno_head`). Training-only; ``forward`` does not run it.
            location_core_dims: With ``location_core_dropout``: the protected core of
                the location tokens, their first ``location_core_dims`` dims (see
                :meth:`_location_core_dropout`). None: off.
            location_core_dropout: Training only: per sample, the probability that the
                decoder sees only the core (the other dims multiplied by 0). The
                supervision heads, the student and the losses on the location tokens
                read all dims. 0: off.
            landuse_head: Optional head that maps the location tokens to per-cell OSM
                land-use logits (the lean train module's ``osm_landuse``; see
                :func:`build_landuse_head`). Training-only; ``forward`` does not run it.
            envctx_head: Optional head that maps the mean of each sample's location
                tokens to its window's climate-context targets (the lean train module's
                ``envctx``; see :func:`build_envctx_head`). Training-only; ``forward``
                does not run it.
            eucrop_head: Optional head that maps the location tokens to per-cell
                EuroCrops fine + coarse crop-type logits (the lean train module's
                ``eucrop``; built like :func:`build_landuse_head`). Training-only;
                ``forward`` does not run it.
            label_heads: Optional zero-initialized heads, one per named side layer, that
                map the location tokens to per-cell class logits (the lean train
                module's legend-driven label heads, ``FR_LABELHEADS``; built like
                :func:`build_landuse_head`). Training-only; ``forward`` does not run
                them.
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.reconstructor = reconstructor
        self.supervision_head = supervision_head
        self.location_token_distillation_head = location_token_distillation_head
        self.aux_target_head = aux_target_head
        self.pheno_head = pheno_head
        # After the other heads (None registers nothing): without it the module tree
        # and parameter order are those before the option existed.
        self.landuse_head = landuse_head
        # After the land-use head, for the same reason.
        self.envctx_head = envctx_head
        # After the climate-context head (None registers nothing): without it, the
        # module tree and parameter order are those before the option existed.
        self.eucrop_head = eucrop_head
        # After the crop-type head (None registers nothing): without them, the module
        # tree and parameter order are those before the option existed.
        self.label_heads = label_heads
        if location_core_dims is not None and location_core_dims <= 0:
            raise ValueError(
                f"location_core_dims must be positive, got {location_core_dims}"
            )
        if not 0.0 <= location_core_dropout <= 1.0:
            raise ValueError(
                f"location_core_dropout must be in [0, 1], got {location_core_dropout}"
            )
        self.location_core_dims = location_core_dims
        self.location_core_dropout = float(location_core_dropout)
        if projection_only_target:
            self.target_encoder: nn.Module = FrozenTargetProjection(self.encoder)
        else:
            self.target_encoder = deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True) -> "LatentMIM":
        """Set the training mode, keeping the target encoder in eval mode.

        The target encoder only produces targets, so drop-path stays off for it.
        """
        super().train(mode)
        self.target_encoder.eval()
        return self

    def _draw_location_core_only(
        self, batch: int, device: torch.device
    ) -> torch.Tensor:
        """``[B]`` bool: the samples whose decoder sees only the location-token core.

        One method, so a compiled caller can leave the random draw to eager code.
        """
        return torch.rand(batch, device=device) < self.location_core_dropout

    def _location_core_dropout(self, location_tokens: torch.Tensor) -> torch.Tensor:
        """Nested dropout of the decoder's location tokens (training only).

        For a random ``location_core_dropout`` share of the samples, dims
        ``location_core_dims:`` of every location token are multiplied by 0, so the
        core alone must carry the latent-MIM task for them. A per-sample multiply
        (static shapes, no host sync; drawn on the tokens' device). The identity in
        eval mode or when off.
        """
        core = self.location_core_dims
        if (
            not self.training
            or core is None
            or self.location_core_dropout <= 0
            or core >= location_tokens.shape[-1]
        ):
            return location_tokens
        batch = location_tokens.shape[0]
        core_only = self._draw_location_core_only(batch, location_tokens.device)
        is_core = (
            torch.arange(location_tokens.shape[-1], device=location_tokens.device)
            < core
        )
        # [B, D]: 1 on the core, 0 elsewhere for the core-only samples.
        keep = is_core | ~core_only[:, None]
        shape = (batch,) + (1,) * (location_tokens.dim() - 2) + (keep.shape[-1],)
        return location_tokens * keep.view(shape).to(location_tokens.dtype)

    def forward(
        self,
        x: MaskedOlmoEarthSample,
        patch_size: int,
        query_pixel_shift: torch.Tensor | None = None,
        location_query_patch_size: int | None = None,
        only_decode_modalities: list[str] = [],
        max_length_of_unmasked_tokens: int | None = None,
        max_length_of_decoded_tokens: int | None = None,
        encoder_select_bounds: dict[str, int] | None = None,
        skip_unused_outputs: bool = False,
    ) -> tuple[
        TokensAndMasks,
        TokensAndMasks,
        torch.Tensor,
        TokensAndMasks | None,
        dict[str, Any],
        dict[str, torch.Tensor] | None,
        dict[str, Any] | None,
    ]:
        """Forward pass for the Latent MIM Style.

        Args:
            x: The masked input sample.
            patch_size: Patch size of this forward pass.
            query_pixel_shift: Optional ``[B, h_p, w_p, 2]`` per-cell decoder query
                shift for pixel-resolution targets (see
                ``olmoearth_pretrain.nn.pixel_targets``). None keeps the queries on
                the patch grid.
            location_query_patch_size: Pixels per location query along each side (see
                ``Encoder.forward``). None = one location query per token.
            only_decode_modalities: Modalities the masking never shows the encoder
                (see ``Encoder.forward``).
            max_length_of_unmasked_tokens: The most ``MaskValue.ONLINE_ENCODER`` tokens
                in a sample of ``x``, if known on the CPU (see
                ``count_seq_lengths``): the encoder and decoder then cut
                their sequences to it without reading it from the masks (a host
                sync, and a graph break under torch.compile).
            max_length_of_decoded_tokens: The same for ``MaskValue.DECODER`` tokens.
            encoder_select_bounds: Exact training speed-up: per modality, a bound on a
                sample's ``MaskValue.ONLINE_ENCODER`` tokens per band set; the encoder
                then patch-embeds only those (``Encoder.forward``'s
                ``embed_select_bounds``).
            skip_unused_outputs: Exact training speed-up: the AttentionPooler reads the
                compacted visible tokens and the decoder projects only the decoded
                tokens (their other outputs are zero, which the latent-MIM loss never
                reads).

        Returns:
            latent: embeddings from encoder
            decoded: predictions from decoder for masked tokens
            latent_projected_and_pooled: pooled tokens for contrastive loss
            reconstructed: MAE predictions if enabled
            extra_metrics: additional metrics to log
            supervision_preds: per-modality supervision predictions (or None)
            student_outputs: location-token outputs when the encoder has a
                AttentionPooler (else None): the teacher ``location_tokens`` and, with a
                student, the ``student_location_tokens``. Consumed by the train module's
                distillation losses. The two grids are FLATTENED to ``[B, N, D]``
                here: every consumer (Gram, cosine) is relational over cells and
                takes a token sequence.
        """
        # TODO: Input And outputs here are not consistent between encoder and decoder need a tokensandmaks++
        speedups: dict[str, Any] = {}
        if encoder_select_bounds is not None:
            speedups["embed_select_bounds"] = encoder_select_bounds
        if skip_unused_outputs:
            speedups["compact_pooler_read"] = True
        output_dict = self.encoder(
            x,
            patch_size=patch_size,
            location_query_patch_size=location_query_patch_size,
            only_decode_modalities=only_decode_modalities,
            max_length=max_length_of_unmasked_tokens,
            **speedups,
        )
        token_norm_stats = output_dict.pop("token_norm_stats", None)
        latent, latent_projected_and_pooled, decoder_kwargs = unpack_encoder_output(
            output_dict
        )
        # The decoder reads only the location tokens; the student projection is for the
        # train module's losses (and evals), never a decoder input.
        student_location_tokens = decoder_kwargs.pop("student_location_tokens", None)
        extra_metrics = {}
        if token_norm_stats is not None:
            extra_metrics["token_norm_stats"] = token_norm_stats
        reconstructed = None
        if self.reconstructor:
            reconstructed = self.reconstructor(latent, x.timestamps, patch_size)
        if query_pixel_shift is not None:
            decoder_kwargs["query_pixel_shift"] = query_pixel_shift
        if max_length_of_unmasked_tokens is not None:
            decoder_kwargs["max_length_of_unmasked_tokens"] = (
                max_length_of_unmasked_tokens
            )
        if max_length_of_decoded_tokens is not None:
            decoder_kwargs["max_length_of_decoded_tokens"] = (
                max_length_of_decoded_tokens
            )
        if skip_unused_outputs:
            decoder_kwargs["decoded_only_output"] = True
        # The encoder hands back the location-token grid as [B, n_h, n_w, D]; it is
        # otherwise visible only inside decoder_kwargs.
        location_tokens = decoder_kwargs.get("location_tokens")
        if location_tokens is not None and self.location_core_dims is not None:
            # Only the decoder's view: the heads below read every dim.
            decoder_kwargs["location_tokens"] = self._location_core_dropout(
                location_tokens
            )
        decoded = self.decoder(
            latent, timestamps=x.timestamps, patch_size=patch_size, **decoder_kwargs
        )

        supervision_preds = None
        if self.supervision_head is not None:
            if location_tokens is None:
                raise ValueError("the supervision head requires an AttentionPooler")
            supervision_preds = self.supervision_head(location_tokens, x)

        student_outputs: dict | None = None
        if location_tokens is not None:
            student_outputs = {
                "location_tokens": rearrange(location_tokens, "b h w d -> b (h w) d"),
                "student_location_tokens": None,
            }
        if student_location_tokens is not None:
            assert student_outputs is not None, (
                "a projection student cannot exist without an AttentionPooler"
            )
            student_outputs["student_location_tokens"] = rearrange(
                student_location_tokens, "b h w d -> b (h w) d"
            )

        return (
            latent,
            decoded,
            latent_projected_and_pooled,
            reconstructed,
            extra_metrics,
            supervision_preds,
            student_outputs,
        )

    def apply_fsdp(
        self,
        dp_mesh: DeviceMesh | None = None,
        param_dtype: torch.dtype | None = None,
        reduce_dtype: torch.dtype = torch.float32,
        prefetch_factor: int = 0,
    ) -> None:
        """Apply FSDP to the model."""
        mp_policy = MixedPrecisionPolicy(
            param_dtype=param_dtype, reduce_dtype=reduce_dtype
        )
        fsdp_config = dict(mesh=dp_mesh, mp_policy=mp_policy)

        self.encoder.apply_fsdp(**fsdp_config)
        self.decoder.apply_fsdp(**fsdp_config)
        if isinstance(self.target_encoder, FrozenTargetProjection):
            # Tiny frozen module: shard as a single unit (one all-gather per step)
            # instead of the per-block wrapping a full encoder copy would get.
            fully_shard(self.target_encoder, **fsdp_config)
        else:
            self.target_encoder.apply_fsdp(**fsdp_config)
        if self.reconstructor:
            self.reconstructor.apply_fsdp(**fsdp_config)
        if self.supervision_head is not None:
            fully_shard(self.supervision_head, **fsdp_config)
        if self.location_token_distillation_head is not None:
            fully_shard(self.location_token_distillation_head, **fsdp_config)
        if self.aux_target_head is not None:
            fully_shard(self.aux_target_head, **fsdp_config)
        if self.pheno_head is not None:
            fully_shard(self.pheno_head, **fsdp_config)
        if self.landuse_head is not None:
            fully_shard(self.landuse_head, **fsdp_config)
        if self.envctx_head is not None:
            fully_shard(self.envctx_head, **fsdp_config)
        if self.eucrop_head is not None:
            fully_shard(self.eucrop_head, **fsdp_config)
        if self.label_heads is not None:
            for head in self.label_heads.values():
                fully_shard(head, **fsdp_config)
        # TODO: More finegrained wrapping of the encoder transformer layers next time
        fully_shard(self, **fsdp_config)
        register_fsdp_forward_method(self.target_encoder, "forward")

    def apply_compile(self) -> None:
        """Apply torch.compile to the model."""
        logger.info("Applying torch.compile to the model")
        self.encoder.apply_compile()
        logger.info("Applied torch.compile to the encoder")
        self.decoder.apply_compile()
        logger.info("Applied torch.compile to the decoder")
        if hasattr(self.target_encoder, "apply_compile"):
            self.target_encoder.apply_compile()
            logger.info("Applied torch.compile to the target encoder")
        if self.supervision_head is not None:
            # In place, like the blocks: torch.compile(module) would wrap it, and the
            # wrapper's "_orig_mod." in its state-dict keys fails the load_path
            # compatibility check against a freshly built model.
            self.supervision_head.compile()
            logger.info("Applied torch.compile to the supervision head")


def build_aux_target_head(input_dim: int, output_dim: int) -> nn.Module:
    """A light MLP from the decoder's predictions to a second target's space.

    ``LayerNorm -> Linear(input_dim, input_dim) -> GELU -> Linear(input_dim, output_dim)``
    (the LayerNorm: the patch-discrimination loss leaves the predictions' scale free),
    Linear weights Xavier-uniform and biases zero, as the decoder's. Built from a forked
    RNG, so the caller's RNG state (and every module built after it) is unchanged.
    """
    with torch.random.fork_rng(devices=[]):
        head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, output_dim),
        )
        for module in head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    return head


def build_pheno_head(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
    """A zero-initialized head from the location tokens to the phenology targets.

    ``LayerNorm -> Linear(input_dim, hidden_dim) -> GELU -> Linear(hidden_dim,
    output_dim)``, or ``LayerNorm -> Linear(input_dim, output_dim)`` with
    ``hidden_dim = 0``. The last Linear's weight and bias are zero, so the head predicts
    0 at init and its loss sends no gradient into the location tokens on the first step;
    the hidden Linear is Xavier-uniform with a zero bias. Built from a forked RNG, so the
    caller's RNG state (and every module built after it) is unchanged.
    """
    with torch.random.fork_rng(devices=[]):
        layers: list[nn.Module] = [nn.LayerNorm(input_dim)]
        last_dim = input_dim
        if hidden_dim > 0:
            hidden = nn.Linear(input_dim, hidden_dim)
            nn.init.xavier_uniform_(hidden.weight)
            nn.init.zeros_(hidden.bias)
            layers += [hidden, nn.GELU()]
            last_dim = hidden_dim
        out = nn.Linear(last_dim, output_dim)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        layers.append(out)
    return nn.Sequential(*layers)


def build_landuse_head(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
    """A zero-initialized head from the location tokens to per-cell land-use logits.

    The structure of :func:`build_pheno_head` (``LayerNorm -> Linear(input_dim,
    output_dim)`` for ``hidden_dim = 0``, the default of the recipes: a linear readout,
    as the evals' linear probes read the tokens), its last Linear zero: the head
    predicts logit 0 at init, and its loss sends no gradient into the location tokens on
    the first step. Built from a forked RNG, so the caller's RNG state (and every module
    built after it) is unchanged.
    """
    return build_pheno_head(input_dim, hidden_dim, output_dim)


def build_envctx_head(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
    """A zero-initialized window-level head to the climate-context targets.

    It reads the mean of a sample's location tokens (``[B, input_dim]``). The structure
    of :func:`build_pheno_head` (``LayerNorm -> Linear(input_dim, output_dim)`` for
    ``hidden_dim = 0``, the recipes' default), its last Linear zero: the head predicts 0
    at init, and its loss sends no gradient into the location tokens on the first step.
    Built from a forked RNG, so the caller's RNG state (and every module built after it)
    is unchanged.
    """
    return build_pheno_head(input_dim, hidden_dim, output_dim)


@dataclass
class LatentMIMConfig(Config):
    """Configuration for the Latent Predictor."""

    encoder_config: Config
    decoder_config: Config
    reconstructor_config: Config | None = None
    # Location-token supervision heads (read the encoder's AttentionPooler).
    supervision_head_config: SupervisionHeadConfig | None = None
    # Distillation of the location-token grid into the AttentionPooler's detached student.
    location_token_distillation_head_config: (
        LocationTokenDistillationHeadConfig | None
    ) = None
    projection_only_target: bool = False
    # PCA patch-whitening init of the online encoder's patch embeddings
    # (nn/patch_whitening.py): the statistics .npz, None = off (default init). Applied
    # after the target encoder copies the encoder, so the frozen target keeps its
    # default init unless patch_whiten_target. Init only: a checkpoint load overwrites it.
    patch_whiten_stats: str | None = None
    # Whiten the online encoder's patch embeddings (False with patch_whiten_target:
    # only the target's).
    patch_whiten_online: bool = True
    # Patch principal directions whitened per band set.
    patch_whiten_k: int = 128
    # Eigenvalue regularization, relative to the mean eigenvalue.
    patch_whiten_eps: float = 0.1
    # Also whiten the target encoder's patch embeddings (its frozen projection is the
    # latent-MIM target when projection_only_target).
    patch_whiten_target: bool = False
    # How the target's patch embeddings are whitened: "patch" (the patch-space map, as
    # the online encoder's) or "pixel" (the mean channel-whitened pixel of each patch;
    # nn/patch_whitening.py pixel mode). The online encoder always uses "patch".
    patch_whiten_target_mode: str = "patch"
    # Scale of the default init kept on top of the whitening map (both encoders).
    patch_whiten_rest_scale: float = 0.1
    # PCA patch-whitening init of the online encoder's patch embeddings with statistics
    # and settings of its own (nn/patch_whitening.py patch map; the statistics .npz,
    # None = off), so it combines with target whitening (patch_whiten_target with
    # patch_whiten_online False), which keeps the patch_whiten_* settings. Applied after
    # the target copies the encoder. Init only, like the patch_whiten_* fields.
    patch_embed_init_stats: str | None = None
    # Its patch principal directions per band set, eigenvalue regularization (relative
    # to the mean eigenvalue) and scale of the default init kept on top.
    patch_embed_init_k: int = 128
    patch_embed_init_eps: float = 0.1
    patch_embed_init_rest_scale: float = 0.1
    # Mimetic attention init (nn/attention.py mimetic_init; Trockman & Kolter 2023):
    # (alpha1, beta1, alpha2, beta2), None = off. Applied to mimetic_init_scope's
    # attention modules right after the encoder and decoder are built (before the target
    # copies the encoder), from a forked RNG: the rest of the model's init is unchanged.
    # Init only: no parameter or buffer, and a checkpoint load overwrites it.
    mimetic_init: list[float] | None = None
    # Any of MIMETIC_SCOPES: "encoder" (its transformer blocks), "pooler" (the
    # encoder's AttentionPooler), "decoder".
    mimetic_init_scope: list[str] = field(default_factory=lambda: ["encoder"])
    # Output width of a head on the decoder's predictions for a second target
    # (``LatentMIM.aux_target_head``; the lean self-snapshot target sets it to the
    # encoder's output width). None: no head.
    aux_target_head_dim: int | None = None
    # Output width of a zero-initialized head on the location tokens for per-cell
    # phenology targets (``LatentMIM.pheno_head``; the lean module's pheno_target sets
    # it to ``phenology.PHENO_DIM``). None: no head.
    pheno_head_dim: int | None = None
    # Its hidden width (0: a linear head).
    pheno_head_hidden: int = 256
    # Output width (classes) of a zero-initialized head on the location tokens for
    # per-cell OSM land-use logits (``LatentMIM.landuse_head``; the lean module's
    # osm_landuse). None: no head.
    landuse_head_dim: int | None = None
    # Its hidden width (0: a linear head).
    landuse_head_hidden: int = 0
    # Output width of a zero-initialized window-level head on the mean of the location
    # tokens for the climate-context targets (``LatentMIM.envctx_head``; the lean
    # module's envctx: the 48 z-scored values, then 30 Koppen logits if on). None: no
    # head.
    envctx_head_dim: int | None = None
    # Its hidden width (0: a linear head).
    envctx_head_hidden: int = 0
    # Output width (fine + coarse classes) of a zero-initialized head on the location
    # tokens for per-cell EuroCrops crop-type logits (``LatentMIM.eucrop_head``; the
    # lean module's eucrop). None: no head.
    eucrop_head_dim: int | None = None
    # Its hidden width (0: a linear head).
    eucrop_head_hidden: int = 0
    # Zero-initialized heads on the location tokens, one per named side layer, for
    # per-cell class logits (``LatentMIM.label_heads``; the lean module's legend-driven
    # label heads, FR_LABELHEADS): ``{layer: {"dim": output width, "hidden": hidden
    # width (0: a linear head)}}``. None: no heads.
    label_heads: dict[str, dict[str, int]] | None = None
    # Nested dropout of the decoder's location tokens (training only; no parameters):
    # per sample, with probability location_core_dropout, the decoder sees only the
    # first location_core_dims dims (the rest multiplied by 0). The supervision heads,
    # the student and the location-token losses read all dims. None / 0: off.
    location_core_dims: int | None = None
    location_core_dropout: float = 0.5

    def validate(self) -> None:
        """Validate the configuration."""
        if self.patch_whiten_target_mode not in ("patch", "pixel"):
            raise ValueError(
                "patch_whiten_target_mode must be patch or pixel, got "
                f"{self.patch_whiten_target_mode!r}"
            )
        if self.patch_whiten_target_mode != "patch" and not (
            self.patch_whiten_stats is not None and self.patch_whiten_target
        ):
            raise ValueError(
                "patch_whiten_target_mode only applies with patch_whiten_stats and "
                "patch_whiten_target"
            )
        if self.patch_embed_init_stats is not None:
            if self.patch_whiten_stats is not None and self.patch_whiten_online:
                raise ValueError(
                    "patch_embed_init_stats and patch_whiten_online both initialize the "
                    "online encoder's patch embeddings: set patch_whiten_online False "
                    "(FR_PATCH_WHITEN=target with FR_PATCH_EMBED_INIT)"
                )
            if (
                self.patch_embed_init_k <= 0
                or min(self.patch_embed_init_eps, self.patch_embed_init_rest_scale) < 0
            ):
                raise ValueError(
                    "patch_embed_init needs k > 0, eps >= 0 and rest_scale >= 0, got "
                    f"{self.patch_embed_init_k}, {self.patch_embed_init_eps}, "
                    f"{self.patch_embed_init_rest_scale}"
                )
        if self.mimetic_init is not None:
            if len(self.mimetic_init) != 4:
                raise ValueError(
                    "mimetic_init is (alpha1, beta1, alpha2, beta2), got "
                    f"{self.mimetic_init!r}"
                )
            scope = self.mimetic_init_scope
            if (
                not scope
                or not set(scope) <= set(MIMETIC_SCOPES)
                or (len(set(scope)) != len(scope))
            ):
                raise ValueError(
                    f"mimetic_init_scope must list distinct values of {MIMETIC_SCOPES}, "
                    f"got {scope!r}"
                )
            # It sets the self-attention output projections that zero_init_proj zeroes
            # (in both modes). The decoder has only cross-attention, whose projections
            # the mimetic init keeps.
            zero_init = getattr(self.encoder_config, "zero_init_proj", "none")
            if {"encoder", "pooler"} & set(self.mimetic_init_scope) and (
                resolve_zero_init_proj(zero_init) != "none"
            ):
                raise ValueError(
                    "mimetic_init sets the encoder's self-attention output projections "
                    f"that zero_init_proj={zero_init!r} zeroes: use one of the two"
                )
        if (
            self.encoder_config.supported_modalities
            != self.decoder_config.supported_modalities
        ):
            raise ValueError("Encoder and decoder must support the same modalities")
        if (
            self.encoder_config.max_sequence_length
            != self.decoder_config.max_sequence_length
        ):
            raise ValueError(
                "Encoder and decoder must have the same max sequence length"
            )
        encoder_output_size = (
            self.encoder_config.output_embedding_size
            or self.encoder_config.embedding_size
        )
        if encoder_output_size != self.decoder_config.encoder_embedding_size:
            raise ValueError("Encoder embedding size must be consistent!")
        encoder_uses_location_tokens = (
            self.encoder_config.attention_pooler_config is not None
        )
        decoder_uses_location_tokens = getattr(
            self.decoder_config, "use_attention_pooler", False
        )
        if encoder_uses_location_tokens != decoder_uses_location_tokens:
            raise ValueError(
                "the decoder's use_attention_pooler must match whether the encoder "
                "has a attention_pooler_config"
            )
        if self.encoder_config.attention_pooler_config is not None:
            # The decoder cross-attends the grid the encoder ships, so its width must
            # match the bottleneck's pooler_dim.
            encoder_pooler_dim = self.encoder_config.attention_pooler_config.pooler_dim
            if self.decoder_config.pooler_dim != encoder_pooler_dim:
                raise ValueError(
                    "decoder_config.pooler_dim "
                    f"({self.decoder_config.pooler_dim}) must match the encoder's "
                    f"shipped location-token dim ({encoder_pooler_dim})"
                )
        if (
            self.supervision_head_config is not None
            and not encoder_uses_location_tokens
        ):
            raise ValueError(
                "the supervision heads read the location-token grid, so "
                "supervision_head_config requires the encoder AttentionPooler"
            )
        if self.location_core_dims is not None:
            pooler_config = self.encoder_config.attention_pooler_config
            if pooler_config is None:
                raise ValueError(
                    "location_core_dims: the nested dropout acts on the location "
                    "tokens, so it requires the encoder AttentionPooler"
                )
            if not 0 < self.location_core_dims < pooler_config.pooler_dim:
                raise ValueError(
                    "location_core_dims must be in (0, pooler_dim="
                    f"{pooler_config.pooler_dim}), got {self.location_core_dims}"
                )
        if not 0.0 <= self.location_core_dropout <= 1.0:
            raise ValueError(
                "location_core_dropout must be in [0, 1], got "
                f"{self.location_core_dropout}"
            )
        if self.pheno_head_dim is not None and not encoder_uses_location_tokens:
            raise ValueError(
                "pheno_head_dim: the phenology head reads the location tokens, so it "
                "requires the encoder AttentionPooler"
            )
        if self.envctx_head_dim is not None and not encoder_uses_location_tokens:
            raise ValueError(
                "envctx_head_dim: the climate-context head reads the location tokens, "
                "so it requires the encoder AttentionPooler"
            )
        if self.landuse_head_dim is not None and not encoder_uses_location_tokens:
            raise ValueError(
                "landuse_head_dim: the land-use head reads the location tokens, so it "
                "requires the encoder AttentionPooler"
            )
        if self.eucrop_head_dim is not None and not encoder_uses_location_tokens:
            raise ValueError(
                "eucrop_head_dim: the crop-type head reads the location tokens, so it "
                "requires the encoder AttentionPooler"
            )
        if self.label_heads:
            if not encoder_uses_location_tokens:
                raise ValueError(
                    "label_heads: the label heads read the location tokens, so they "
                    "require the encoder AttentionPooler"
                )
            for name, spec in self.label_heads.items():
                if (
                    not name.isidentifier()
                    or set(spec) - {"dim", "hidden"}
                    or int(spec.get("dim", 0)) < 1
                    or int(spec.get("hidden", 0)) < 0
                ):
                    raise ValueError(
                        f"label_heads[{name!r}]: an identifier with "
                        f'{{"dim": >= 1, "hidden": >= 0}}, got {spec}'
                    )
        if self.location_token_distillation_head_config is not None:
            attention_pooler_config = self.encoder_config.attention_pooler_config
            if (
                attention_pooler_config is None
                or attention_pooler_config.sorted_student_dims is None
            ):
                raise ValueError(
                    "location_token_distillation_head_config requires an AttentionPooler with a "
                    "student (attention_pooler_config.student_dims)"
                )

    def build(self) -> "LatentMIM":
        """Build the Latent Predictor."""
        self.validate()
        encoder = self.encoder_config.build()
        decoder = self.decoder_config.build()
        if self.mimetic_init is not None:
            self._apply_mimetic_init(encoder, decoder)
        reconstructor = (
            self.reconstructor_config.build()
            if self.reconstructor_config is not None
            else None
        )
        supervision_head = None
        if self.supervision_head_config is not None:
            # Heads read the location-token grid, so embedding_dim is the width that grid is
            # shipped at: the bottleneck's pooler_dim.
            assert self.encoder_config.attention_pooler_config is not None
            supervision_head = self.supervision_head_config.build(
                embedding_dim=self.encoder_config.attention_pooler_config.pooler_dim,
                max_patch_size=self.encoder_config.max_patch_size,
            )
        location_token_distillation_head = None
        if self.location_token_distillation_head_config is not None:
            attention_pooler_config = self.encoder_config.attention_pooler_config
            assert attention_pooler_config is not None
            assert attention_pooler_config.sorted_student_dims is not None
            location_token_distillation_head = (
                self.location_token_distillation_head_config.build(
                    pooler_dim=attention_pooler_config.pooler_dim,
                    student_dims=attention_pooler_config.sorted_student_dims,
                )
            )
        aux_target_head = None
        if self.aux_target_head_dim is not None:
            decoder_output_dim = (
                self.decoder_config.output_embedding_size
                or self.decoder_config.encoder_embedding_size
            )
            aux_target_head = build_aux_target_head(
                decoder_output_dim, self.aux_target_head_dim
            )
        pheno_head = None
        if self.pheno_head_dim is not None:
            assert self.encoder_config.attention_pooler_config is not None
            pheno_head = build_pheno_head(
                self.encoder_config.attention_pooler_config.pooler_dim,
                self.pheno_head_hidden,
                self.pheno_head_dim,
            )
        landuse_head = None
        if self.landuse_head_dim is not None:
            assert self.encoder_config.attention_pooler_config is not None
            landuse_head = build_landuse_head(
                self.encoder_config.attention_pooler_config.pooler_dim,
                self.landuse_head_hidden,
                self.landuse_head_dim,
            )
        envctx_head = None
        if self.envctx_head_dim is not None:
            assert self.encoder_config.attention_pooler_config is not None
            envctx_head = build_envctx_head(
                self.encoder_config.attention_pooler_config.pooler_dim,
                self.envctx_head_hidden,
                self.envctx_head_dim,
            )
        eucrop_head = None
        if self.eucrop_head_dim is not None:
            assert self.encoder_config.attention_pooler_config is not None
            eucrop_head = build_landuse_head(
                self.encoder_config.attention_pooler_config.pooler_dim,
                self.eucrop_head_hidden,
                self.eucrop_head_dim,
            )
        label_heads = None
        if self.label_heads:
            assert self.encoder_config.attention_pooler_config is not None
            label_heads = nn.ModuleDict(
                {
                    name: build_landuse_head(
                        self.encoder_config.attention_pooler_config.pooler_dim,
                        int(spec.get("hidden", 0)),
                        int(spec["dim"]),
                    )
                    for name, spec in self.label_heads.items()
                }
            )
        model = LatentMIM(
            encoder=encoder,
            decoder=decoder,
            reconstructor=reconstructor,
            supervision_head=supervision_head,
            location_token_distillation_head=location_token_distillation_head,
            projection_only_target=self.projection_only_target,
            aux_target_head=aux_target_head,
            pheno_head=pheno_head,
            location_core_dims=self.location_core_dims,
            location_core_dropout=(
                self.location_core_dropout
                if self.location_core_dims is not None
                else 0.0
            ),
            landuse_head=landuse_head,
            envctx_head=envctx_head,
            eucrop_head=eucrop_head,
            label_heads=label_heads,
        )
        if self.patch_whiten_stats is not None:
            from olmoearth_pretrain.nn.patch_whitening import whiten_patch_embeddings

            embeddings = []
            if self.patch_whiten_online:
                embeddings.append((model.encoder.patch_embeddings, "patch"))
            if self.patch_whiten_target:
                embeddings.append(
                    (
                        model.target_encoder.patch_embeddings,
                        self.patch_whiten_target_mode,
                    )
                )
            if not embeddings:
                raise ValueError(
                    "patch_whiten_stats is set but neither patch_whiten_online nor "
                    "patch_whiten_target"
                )
            for patch_embeddings, mode in embeddings:
                whiten_patch_embeddings(
                    patch_embeddings,
                    self.patch_whiten_stats,
                    k=self.patch_whiten_k,
                    eps=self.patch_whiten_eps,
                    rest_scale=self.patch_whiten_rest_scale,
                    mode=mode,
                )
        if self.patch_embed_init_stats is not None:
            from olmoearth_pretrain.nn.patch_whitening import whiten_patch_embeddings

            whiten_patch_embeddings(
                model.encoder.patch_embeddings,
                self.patch_embed_init_stats,
                k=self.patch_embed_init_k,
                eps=self.patch_embed_init_eps,
                rest_scale=self.patch_embed_init_rest_scale,
                seed=PATCH_EMBED_INIT_SEED,
            )
        return model

    def _apply_mimetic_init(self, encoder: nn.Module, decoder: nn.Module) -> None:
        """Mimetic init of the attention modules in ``mimetic_init_scope``.

        Drawn from a forked RNG: the draws follow the caller's seed, and the RNG state
        that every module built afterwards starts from is that of the model without it.
        """
        assert self.mimetic_init is not None
        scopes: dict[str, nn.Module | None] = {
            "encoder": getattr(encoder, "blocks", None),
            "pooler": getattr(encoder, "attention_pooler", None),
            "decoder": decoder,
        }
        counts: dict[str, int] = {}
        with torch.random.fork_rng(devices=[]):
            for scope in self.mimetic_init_scope:
                module = scopes[scope]
                if module is None:
                    raise ValueError(
                        f"mimetic_init_scope {scope!r}: the model has none"
                    )
                counts[scope] = mimetic_init(module, self.mimetic_init)
        logger.info(
            "mimetic init %s of the attention modules: %s", self.mimetic_init, counts
        )
