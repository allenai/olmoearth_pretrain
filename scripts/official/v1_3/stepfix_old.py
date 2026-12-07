"""Pre-fix implementations of the step-side speedups F7-F13, for timing only.

``profile_stepfix_replay.py`` swaps these in, one replay variant at a time, to time each
fix against the code it replaced in the same run. Do not use them for training.

The function bodies are copied verbatim from commit dab469e (the parent of the step-fix
commits on ``josiah/v1_3-speedups``), turned from methods into module-level functions
that take ``self``, with two exceptions for the predictor, whose forward was changed by
two fixes (F10 and F13):

* ``predictor_forward_e9df210``: ``Predictor.forward`` at e9df210 (F13 applied, F10 not).
* ``predictor_forward_f10_dab469e``: dab469e's ``Predictor.forward`` plus the
  location-token skip that e46f017 (F10) added, the only lines F10 changed there.

| fix | current code | pre-fix copy here |
|---|---|---|
| F7 | ``CompositeEncodings._apply_encodings_per_modality`` | ``apply_encodings_per_modality_dab469e`` |
| F8 | ``OlmoEarthTrainModule._all_reduce_grads`` / ``_clip_grad_norm`` | ``all_reduce_grads_dab469e`` / ``clip_grad_norm_dab469e`` |
| F10, F13 | ``Predictor.forward`` | ``predictor_forward_*`` (see above) |
| F12 | ``supervision_head._compute_per_modality_losses`` and the three losses | ``_compute_per_modality_losses`` etc. |
| F13 | ``Predictor.apply_attn`` | ``predictor_apply_attn_dab469e`` |

F9 (``only_decode_modalities``) and F11 (compiled pooler blocks) need no old code: F9 is
off when the encoder gets ``only_decode_modalities=[]`` and F11 when the pooler blocks
run their uncompiled forward. F15 (3e3d967, uint8 masks) is off when the batch's masks
are cast to int64. ``get_modalities_to_process`` (d765b89, not a speed fix) is
the current one throughout.
"""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange, repeat
from olmo_core.distributed.utils import get_world_size
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from olmoearth_pretrain.data.constants import BASE_GSD, Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.nn.encodings import (
    PositionEncoding,
    get_1d_sincos_pos_encoding,
    get_2d_sincos_pos_encoding_with_resolution,
)
from olmoearth_pretrain.nn.flexi_vit import (
    CompositeEncodings,
    Predictor,
    TokensAndMasks,
    get_modalities_to_process,
    return_modalities_from_dict,
)
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionHead,
    SupervisionTaskType,
    _build_valid_mask,
)
from olmoearth_pretrain.nn.utils import get_cumulative_sequence_lengths
from olmoearth_pretrain.train.train_module.train_module import OlmoEarthTrainModule

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# F7: CompositeEncodings._apply_encodings_per_modality (dab469e)
# ---------------------------------------------------------------------------


def apply_encodings_per_modality_dab469e(  # noqa: D417 (self)
    self: CompositeEncodings,
    modality_name: str,
    modality_tokens: Tensor,
    timestamps: Tensor | None = None,
    patch_size: int | None = None,
    input_res: int | None = None,
    use_modality_encodings: bool = True,
    use_temporal_encodings: bool = True,
) -> Tensor:
    """Apply the encodings to the patchified data based on modality type.

    Args:
        modality_name: Name of the modality being processed
        modality_tokens: Token embeddings for the modality
        timestamps: Optional timestamps for temporal encodings
        patch_size: Optional patch size for spatial encodings
        input_res: Optional input resolution for spatial encodings
        use_modality_encodings: Whether to use modality encodings
        use_temporal_encodings: Whether to use temporal encodings

    Returns:
        Tensor with encodings applied based on modality type
    """
    logger.debug(
        f"use_modality_encodings: {use_modality_encodings}, use_temporal_encodings: {use_temporal_encodings}"
    )
    # TODO: Improve this implementation it is quite bad

    modality = Modality.get(modality_name)
    logger.debug(f"Applying encodings to modality {modality}")
    if not use_modality_encodings and use_temporal_encodings:
        b, h, w, t, _ = modality_tokens.shape
        ein_string, ein_dict = (
            "b h w t d",
            {"b": b, "h": h, "w": w, "t": t},
        )
    elif not use_temporal_encodings and not use_modality_encodings:
        b, h, w, _ = modality_tokens.shape
        ein_string, ein_dict = (
            "b h w d",
            {"b": b, "h": h, "w": w},
        )
    elif not use_temporal_encodings and use_modality_encodings:
        raise NotImplementedError("Not implemented")
    else:
        if modality_tokens.ndim == 3:
            # modality_tokens = [B, Band_Sets, D]; static in space, static in time
            b, b_s, _ = modality_tokens.shape
            ein_string, ein_dict = "b b_s d", {"b": b, "b_s": b_s}
        elif modality_tokens.ndim == 4:
            b, t, b_s, _ = modality_tokens.shape
            ein_string, ein_dict = "b t b_s d", {"b": b, "t": t, "b_s": b_s}
        elif modality_tokens.ndim == 5:
            b, h, w, b_s, _ = modality_tokens.shape
            ein_string, ein_dict = (
                "b h w b_s d",
                {"b": b, "h": h, "w": w, "b_s": b_s},
            )
        elif modality_tokens.ndim == 6:
            b, h, w, t, b_s, _ = modality_tokens.shape
            ein_string, ein_dict = (
                "b h w t b_s d",
                {"b": b, "h": h, "w": w, "t": t, "b_s": b_s},
            )
        else:
            raise ValueError(f"Unsupported tokens shape: {modality_tokens.shape}")

    device = modality_tokens.device
    modality_embed = torch.zeros(modality_tokens.shape, device=device)
    n = self.embedding_dim_per_embedding_type
    actual_bandsets = modality_tokens.shape[-2]

    # Channel embeddings
    if use_modality_encodings:
        channel_embed = self.per_modality_channel_embeddings[modality.name]
        if channel_embed.shape[0] != actual_bandsets:
            raise ValueError(
                f"Channel embeddings for {modality.name} expect "
                f"{channel_embed.shape[0]} bandsets but tokens have "
                f"{actual_bandsets}. Ensure tokenization_config is "
                "consistently passed to the encoder/decoder and masking strategy."
            )
        channel_embed = repeat(channel_embed, f"b_s d -> {ein_string}", **ein_dict).to(
            device
        )
        modality_embed[..., :n] += channel_embed

    if modality.is_multitemporal and use_temporal_encodings:
        # Slot-index temporal encoding (additive). Skipped when 3D RoPE
        # handles temporal position rotationally inside attention.
        if not PositionEncoding.is_3d_rope(self.position_encoding):
            # Time position encodings (computed on-the-fly for arbitrary t)
            pos_embed = get_1d_sincos_pos_encoding(
                torch.arange(t, device=device),
                self.embedding_dim_per_embedding_type,
            )
            time_embed = repeat(pos_embed, f"t d -> {ein_string}", **ein_dict)
            modality_embed[..., n : n * 2] += time_embed

        # Month encodings stay additive in all modes (calendar/seasonal
        # signal is orthogonal to slot-index).
        assert timestamps is not None
        months = timestamps[:, :, 1]
        month_embed = self.month_embed(months)
        month_embed = repeat(month_embed, f"b t d -> {ein_string}", **ein_dict)
        modality_embed[..., n * 2 : n * 3] += month_embed.to(device)
    if modality.is_spatial and self.position_encoding == PositionEncoding.ABSOLUTE:
        # Spatial encodings
        assert input_res is not None
        assert patch_size is not None
        gsd_ratio = self.calculate_gsd_ratio(input_res, patch_size)
        spatial_embed = get_2d_sincos_pos_encoding_with_resolution(
            grid_size=(h, w),
            res=torch.ones(b, device=device) * gsd_ratio,
            encoding_dim=self.embedding_dim_per_embedding_type,
            device=device,
        )
        spatial_embed = rearrange(spatial_embed, "b (h w) d -> b h w d", h=h, w=w)
        spatial_embed = repeat(spatial_embed, f"b h w d -> {ein_string}", **ein_dict)
        modality_embed[..., n * 3 : n * 4] += spatial_embed
    return modality_tokens + modality_embed


# ---------------------------------------------------------------------------
# F13: Predictor.apply_attn (dab469e)
# ---------------------------------------------------------------------------


def predictor_apply_attn_dab469e(
    self: Predictor,
    x: dict[str, Tensor],
    timestamps: Tensor,
    patch_size: int,
    input_res: int,
    location_tokens: Tensor | None = None,
    location_query_positions: Tensor | None = None,
    query_pixel_shift: Tensor | None = None,
) -> dict[str, Tensor]:
    """Apply attention to the tokens."""
    tokens_only_dict, original_masks_dict, modalities_to_dims_dict = (
        self.split_tokens_masks_and_dims(x)
    )
    tokens_dict = self.composite_encodings(
        tokens_only_dict, timestamps, patch_size, input_res
    )
    positions = self.build_rope_positions(
        tokens_only_dict,
        original_masks_dict,
        patch_size,
        input_res,
        timestamps=timestamps,
        query_pixel_shift=query_pixel_shift,
    )
    tokens_dict.update(original_masks_dict)
    all_tokens, mask = self.collapse_and_combine_hwtc(tokens_dict)
    # X contains the tokens to decode, Y contains the tokens to attend to for context
    (
        tokens_to_decode,
        unmasked_tokens,
        tokens_to_decode_mask,
        unmasked_tokens_mask,
        indices,
        seqlens_tokens_to_decode,
        seqlens_unmasked_tokens,
        max_length_of_tokens_to_decode,
        max_length_of_unmasked_tokens,
    ) = self.split_x_y(all_tokens, mask)
    if positions is not None:
        positions_to_decode, unmasked_positions = self.split_x_y_positions(
            positions,
            indices,
            max_length_of_tokens_to_decode,
            max_length_of_unmasked_tokens,
        )
    else:
        positions_to_decode = None
        unmasked_positions = None
    # Pack x tokens
    if self.use_flash_attn:
        og_shape_tokens_to_decode = tokens_to_decode.shape
        tokens_to_decode = self.pack_tokens(
            tokens_to_decode, tokens_to_decode_mask.bool()
        )
        if positions_to_decode is not None:
            positions_to_decode = self.pack_tokens(
                positions_to_decode, tokens_to_decode_mask.bool()
            )
        og_shape_unmasked_tokens = unmasked_tokens.shape
        unmasked_tokens = self.pack_tokens(unmasked_tokens, unmasked_tokens_mask.bool())
        if unmasked_positions is not None:
            unmasked_positions = self.pack_tokens(
                unmasked_positions, unmasked_tokens_mask.bool()
            )
        cu_seqlens_tokens_to_decode = get_cumulative_sequence_lengths(
            seqlens_tokens_to_decode
        )
        cu_seqlens_unmasked_tokens = get_cumulative_sequence_lengths(
            seqlens_unmasked_tokens
        )
    else:
        cu_seqlens_tokens_to_decode = None
        cu_seqlens_unmasked_tokens = None

    # Decoder context: either the visible patch tokens (default) or, for the AttentionPooler,
    # the encoder location-token grid (projected to the decoder dim). The decode
    # queries are mask tokens at masked-patch coords; they attend only to this context.
    if location_tokens is not None:
        if self.location_tokens_to_decoder_embed is None:
            raise ValueError(
                "Predictor received location_tokens but was built without "
                "use_attention_pooler=True"
            )
        # Cross-attention consumes a token sequence, so flatten the grid here.
        # location_query_positions is already flat and in the same row-major order.
        context = self.location_tokens_to_decoder_embed(
            rearrange(location_tokens, "b h w d -> b (h w) d")
        )
        context_positions = location_query_positions
        batch_size, num_location_tokens = context.shape[0], context.shape[1]
        if self.use_flash_attn:
            # Every location token is valid, so "packing" for varlen is just a flatten --
            # a view, not the gather pack_tokens does for a real validity mask --
            # and every sample contributes the same num_location_tokens keys, so
            # cu_seqlens is a fixed stride.
            context = torch.flatten(context, end_dim=1)
            if context_positions is not None:
                context_positions = torch.flatten(context_positions, end_dim=1)
            cu_seqlens_context = get_cumulative_sequence_lengths(
                torch.full(
                    (batch_size,),
                    num_location_tokens,
                    dtype=torch.int32,
                    device=context.device,
                )
            )
        else:
            cu_seqlens_context = None
        max_length_of_context = num_location_tokens
        context_attn_mask = None
    else:
        context = unmasked_tokens
        context_positions = unmasked_positions
        cu_seqlens_context = cu_seqlens_unmasked_tokens
        max_length_of_context = max_length_of_unmasked_tokens
        context_attn_mask = (
            unmasked_tokens_mask.bool() if not self.use_flash_attn else None
        )

    for blk in self.blocks:
        # note that we are not taking the inverse of the mask, since split_x_y gives us
        # true values for values we want to take part in attention
        tokens_to_decode = blk(
            x=tokens_to_decode,
            y=context,
            attn_mask=context_attn_mask,
            cu_seqlens_q=cu_seqlens_tokens_to_decode,
            cu_seqlens_k=cu_seqlens_context,
            max_seqlen_q=max_length_of_tokens_to_decode,
            max_seqlen_k=max_length_of_context,
            rope_positions=positions_to_decode,
            rope_positions_y=context_positions,
        )

    if self.use_flash_attn:
        tokens_to_decode = self.unpack_tokens(
            tokens_to_decode,
            tokens_to_decode_mask.bool(),
            og_shape_tokens_to_decode,
        )
        unmasked_tokens = self.unpack_tokens(
            unmasked_tokens, unmasked_tokens_mask.bool(), og_shape_unmasked_tokens
        )

    x = self.combine_x_y(
        tokens_to_decode=tokens_to_decode,
        unmasked_tokens=unmasked_tokens,
        tokens_to_decode_mask=tokens_to_decode_mask,
        unmasked_tokens_mask=unmasked_tokens_mask,
        indices=indices,
    )
    tokens_per_modality_dict = self.split_and_expand_per_modality(
        x, modalities_to_dims_dict
    )
    tokens_per_modality_dict.update(original_masks_dict)
    return tokens_per_modality_dict


# ---------------------------------------------------------------------------
# F10 + F13 off: Predictor.forward (dab469e)
# ---------------------------------------------------------------------------


def predictor_forward_dab469e(  # noqa: D417 (self)
    self: Predictor,
    x: TokensAndMasks,
    timestamps: Tensor,
    patch_size: int,
    input_res: int = BASE_GSD,
    location_tokens: Tensor | None = None,
    location_query_positions: Tensor | None = None,
    query_pixel_shift: Tensor | None = None,
) -> TokensAndMasks:
    """Generate predictions from encoded token representations.

    Args:
        x: TokensAndMasks containing the encoded tokens to make predictions from
        timestamps: Timestamps of the tokens
        patch_size: Patch size of the tokens
        input_res: Input resolution of the tokens
        location_tokens: Optional encoder location-token grid ``[B, n_h, n_w, pooler_dim]``.
            When provided (AttentionPooler), the decoder cross-attends to it
            instead of the visible patch tokens; it is flattened to a token
            sequence here.
        location_query_positions: Optional flat ``[B, n_h * n_w, 2]`` location-query coordinates
            for RoPE, row-major to match the flattened grid.
        query_pixel_shift: Optional ``[B, h_p, w_p, 2]`` per-cell query shift in
            patch units (pixel-resolution targets; see
            ``olmoearth_pretrain.nn.pixel_targets``).

    Returns:
        TokensAndMasks containing the predicted tokens and their masks
    """
    decoder_emedded_dict = x.as_dict()
    # Apply Input Norms and encoder to decoder embeds to each modality
    available_modalities = x.modalities
    modalities_to_process = get_modalities_to_process(
        available_modalities, self.supported_modality_names
    )
    for modality in modalities_to_process:
        x_modality = getattr(x, modality)
        # Although, we do not account for missing tokens both proj and normalize are on token dimension so there is no mixing with real tokens
        x_modality = self.input_norm(x_modality)
        x_modality = self.encoder_to_decoder_embed(x_modality)
        masked_modality_name = x.get_masked_modality_name(modality)
        decoder_emedded_dict[modality] = x_modality
        decoder_emedded_dict[masked_modality_name] = getattr(x, masked_modality_name)

    tokens_only_dict = self.add_masks(decoder_emedded_dict)
    decoder_emedded_dict.update(tokens_only_dict)
    tokens_and_masks = self.apply_attn(
        decoder_emedded_dict,
        timestamps,
        patch_size,
        input_res,
        location_tokens=location_tokens,
        location_query_positions=location_query_positions,
        query_pixel_shift=query_pixel_shift,
    )
    # TODO: Factor this out into a more readable function
    output_dict = {}
    available_modalities = return_modalities_from_dict(tokens_and_masks)
    modalities_to_process = get_modalities_to_process(
        available_modalities, self.supported_modality_names
    )
    for modality in modalities_to_process:
        masked_modality_name = MaskedOlmoEarthSample.get_masked_modality_name(modality)
        modality_mask = tokens_and_masks[masked_modality_name]
        # patchify masked data
        per_modality_output_tokens = []
        modality_data = tokens_and_masks[modality]

        num_band_sets = self.tokenization_config.get_num_bandsets(modality)
        for idx in range(num_band_sets):
            per_channel_modality_data = modality_data[..., idx, :]
            output_data = self.to_output_embed(self.norm(per_channel_modality_data))
            per_modality_output_tokens.append(output_data)
        output_dict[modality] = torch.stack(per_modality_output_tokens, dim=-2)
        output_dict[masked_modality_name] = modality_mask
    return TokensAndMasks(**output_dict)


# ---------------------------------------------------------------------------
# F10 off, F13 on: Predictor.forward (e9df210)
# ---------------------------------------------------------------------------


def predictor_forward_e9df210(  # noqa: D417 (self)
    self: Predictor,
    x: TokensAndMasks,
    timestamps: Tensor,
    patch_size: int,
    input_res: int = BASE_GSD,
    location_tokens: Tensor | None = None,
    location_query_positions: Tensor | None = None,
    query_pixel_shift: Tensor | None = None,
) -> TokensAndMasks:
    """Generate predictions from encoded token representations.

    Args:
        x: TokensAndMasks containing the encoded tokens to make predictions from
        timestamps: Timestamps of the tokens
        patch_size: Patch size of the tokens
        input_res: Input resolution of the tokens
        location_tokens: Optional encoder location-token grid ``[B, n_h, n_w, pooler_dim]``.
            When provided (AttentionPooler), the decoder cross-attends to it
            instead of the visible patch tokens; it is flattened to a token
            sequence here.
        location_query_positions: Optional flat ``[B, n_h * n_w, 2]`` location-query coordinates
            for RoPE, row-major to match the flattened grid.
        query_pixel_shift: Optional ``[B, h_p, w_p, 2]`` per-cell query shift in
            patch units (pixel-resolution targets; see
            ``olmoearth_pretrain.nn.pixel_targets``).

    Returns:
        TokensAndMasks containing the predicted tokens and their masks
    """
    decoder_emedded_dict = x.as_dict()
    # Apply Input Norms and encoder to decoder embeds to each modality
    available_modalities = x.modalities
    modalities_to_process = get_modalities_to_process(
        available_modalities, self.supported_modality_names
    )
    for modality in modalities_to_process:
        x_modality = getattr(x, modality)
        # Although, we do not account for missing tokens both proj and normalize are on token dimension so there is no mixing with real tokens
        x_modality = self.input_norm(x_modality)
        x_modality = self.encoder_to_decoder_embed(x_modality)
        masked_modality_name = x.get_masked_modality_name(modality)
        decoder_emedded_dict[modality] = x_modality
        decoder_emedded_dict[masked_modality_name] = getattr(x, masked_modality_name)

    tokens_only_dict = self.add_masks(decoder_emedded_dict)
    decoder_emedded_dict.update(tokens_only_dict)
    tokens_and_masks = self.apply_attn(
        decoder_emedded_dict,
        timestamps,
        patch_size,
        input_res,
        location_tokens=location_tokens,
        location_query_positions=location_query_positions,
        query_pixel_shift=query_pixel_shift,
    )
    # TODO: Factor this out into a more readable function
    output_dict = {}
    available_modalities = return_modalities_from_dict(tokens_and_masks)
    modalities_to_process = get_modalities_to_process(
        available_modalities, self.supported_modality_names
    )
    for modality in modalities_to_process:
        masked_modality_name = MaskedOlmoEarthSample.get_masked_modality_name(modality)
        modality_mask = tokens_and_masks[masked_modality_name]
        output_dict[modality] = tokens_and_masks[modality]
        output_dict[masked_modality_name] = modality_mask
    return TokensAndMasks(**output_dict)


# ---------------------------------------------------------------------------
# F10 on, F13 off: Predictor.forward (dab469e + e46f017's location-token skip)
# ---------------------------------------------------------------------------


def predictor_forward_f10_dab469e(  # noqa: D417 (self)
    self: Predictor,
    x: TokensAndMasks,
    timestamps: Tensor,
    patch_size: int,
    input_res: int = BASE_GSD,
    location_tokens: Tensor | None = None,
    location_query_positions: Tensor | None = None,
    query_pixel_shift: Tensor | None = None,
) -> TokensAndMasks:
    """Generate predictions from encoded token representations.

    Args:
        x: TokensAndMasks containing the encoded tokens to make predictions from
        timestamps: Timestamps of the tokens
        patch_size: Patch size of the tokens
        input_res: Input resolution of the tokens
        location_tokens: Optional encoder location-token grid ``[B, n_h, n_w, pooler_dim]``.
            When provided (AttentionPooler), the decoder cross-attends to it
            instead of the visible patch tokens; it is flattened to a token
            sequence here.
        location_query_positions: Optional flat ``[B, n_h * n_w, 2]`` location-query coordinates
            for RoPE, row-major to match the flattened grid.
        query_pixel_shift: Optional ``[B, h_p, w_p, 2]`` per-cell query shift in
            patch units (pixel-resolution targets; see
            ``olmoearth_pretrain.nn.pixel_targets``).

    Returns:
        TokensAndMasks containing the predicted tokens and their masks
    """
    decoder_emedded_dict = x.as_dict()
    # Apply Input Norms and encoder to decoder embeds to each modality
    available_modalities = x.modalities
    modalities_to_process = get_modalities_to_process(
        available_modalities, self.supported_modality_names
    )
    for modality in modalities_to_process:
        x_modality = getattr(x, modality)
        if location_tokens is not None:
            # The decoder reads only the location tokens; the patch tokens survive
            # only at the positions it does not decode, so zeros stand in for them.
            decoder_emedded_dict[modality] = x_modality.new_zeros(
                (*x_modality.shape[:-1], self.embedding_size)
            )
            continue
        # Although, we do not account for missing tokens both proj and normalize are on token dimension so there is no mixing with real tokens
        x_modality = self.input_norm(x_modality)
        x_modality = self.encoder_to_decoder_embed(x_modality)
        masked_modality_name = x.get_masked_modality_name(modality)
        decoder_emedded_dict[modality] = x_modality
        decoder_emedded_dict[masked_modality_name] = getattr(x, masked_modality_name)

    tokens_only_dict = self.add_masks(decoder_emedded_dict)
    decoder_emedded_dict.update(tokens_only_dict)
    tokens_and_masks = self.apply_attn(
        decoder_emedded_dict,
        timestamps,
        patch_size,
        input_res,
        location_tokens=location_tokens,
        location_query_positions=location_query_positions,
        query_pixel_shift=query_pixel_shift,
    )
    # TODO: Factor this out into a more readable function
    output_dict = {}
    available_modalities = return_modalities_from_dict(tokens_and_masks)
    modalities_to_process = get_modalities_to_process(
        available_modalities, self.supported_modality_names
    )
    for modality in modalities_to_process:
        masked_modality_name = MaskedOlmoEarthSample.get_masked_modality_name(modality)
        modality_mask = tokens_and_masks[masked_modality_name]
        # patchify masked data
        per_modality_output_tokens = []
        modality_data = tokens_and_masks[modality]

        num_band_sets = self.tokenization_config.get_num_bandsets(modality)
        for idx in range(num_band_sets):
            per_channel_modality_data = modality_data[..., idx, :]
            output_data = self.to_output_embed(self.norm(per_channel_modality_data))
            per_modality_output_tokens.append(output_data)
        output_dict[modality] = torch.stack(per_modality_output_tokens, dim=-2)
        output_dict[masked_modality_name] = modality_mask
    return TokensAndMasks(**output_dict)


# ---------------------------------------------------------------------------
# F12: supervision losses (nn/supervision_head.py, dab469e)
# ---------------------------------------------------------------------------


def _compute_per_modality_losses(
    predictions: dict[str, Tensor],
    batch: MaskedOlmoEarthSample,
    supervision_head: SupervisionHead,
) -> dict[str, Tensor]:
    """Compute per-modality supervision losses (non-detached, unweighted).

    Returns a dict of raw loss values suitable for external weighting.
    Modalities whose target is absent or entirely missing-valued contribute
    ``0 * pred.sum()`` so that FSDP still sees gradients for all parameters.
    """
    modality_configs = supervision_head.modality_configs
    first_pred = next(iter(predictions.values()))
    dtype = first_pred.dtype
    per_modality_losses: dict[str, Tensor] = {}

    for name, pred in predictions.items():
        cfg = modality_configs[name]
        raw_target = getattr(batch, name, None)

        if raw_target is None:
            per_modality_losses[name] = (0 * pred.sum()).to(dtype)
            continue

        valid_mask = _build_valid_mask(raw_target)

        if not valid_mask.any():
            per_modality_losses[name] = (0 * pred.sum()).to(dtype)
            continue

        if cfg.task_type == SupervisionTaskType.CLASSIFICATION:
            class_values = supervision_head.get_class_values(name)
            loss = _classification_loss(pred, raw_target, valid_mask, class_values)
        elif cfg.task_type == SupervisionTaskType.BINARY_CLASSIFICATION:
            loss = _binary_classification_loss(
                pred, raw_target, valid_mask, pos_weight=cfg.pos_weight
            )
        elif cfg.task_type == SupervisionTaskType.REGRESSION:
            loss = _regression_loss(
                pred,
                raw_target,
                valid_mask,
                norm_pix_loss=cfg.norm_pix_loss,
                max_patch_size=supervision_head.max_patch_size,
                regression_loss_type=cfg.regression_loss_type,
            )
        else:
            raise ValueError(f"Unknown task type: {cfg.task_type}")

        per_modality_losses[name] = loss

    return per_modality_losses


def _classification_loss(
    pred: Tensor,
    raw_target: Tensor,
    valid_mask: Tensor,
    class_values: Tensor,
) -> Tensor:
    """Cross-entropy loss for single-band categorical modalities.

    Converts normalized float targets to integer class indices using
    class_values as the lookup table (nearest-value matching).
    """
    class_values = class_values.to(dtype=raw_target.dtype)
    # raw_target: [B, H, W, 1] -> [B, H, W]
    target_vals = raw_target[..., 0]
    distances = (target_vals.unsqueeze(-1) - class_values).abs()
    target_indices = distances.argmin(dim=-1)  # [B, H, W]

    pred_flat = pred[valid_mask]  # [N, num_classes]
    target_flat = target_indices[valid_mask]  # [N]
    return F.cross_entropy(pred_flat.float(), target_flat).to(pred.dtype)


def _binary_classification_loss(
    pred: Tensor,
    raw_target: Tensor,
    valid_mask: Tensor,
    pos_weight: bool = False,
) -> Tensor:
    """BCE loss for multi-band binary modalities (e.g., OSM raster, WorldCereal).

    If pos_weight is True, computes per-channel positive frequency over this
    batch's valid pixels and applies pos_weight = (1 - p) / p in BCE. The
    loss-minimizing constant solution moves from sigmoid(z) = p (loss = entropy
    of prior) to sigmoid(z) = 0.5 (loss = log(2)), so the model can't get away
    with predict-prior collapse.
    """
    # pred, raw_target: [B, H, W, T, C]; valid_mask: [B, H, W, T]
    valid_expanded = valid_mask.unsqueeze(-1).expand_as(pred)

    if not pos_weight:
        pred_flat = pred[valid_expanded]
        target_flat = raw_target[valid_expanded]
        return F.binary_cross_entropy_with_logits(
            pred_flat.float(), target_flat.float()
        ).to(pred.dtype)

    # Per-channel positive rate from the batch's valid pixels.
    valid_mask_f = valid_mask.float().unsqueeze(-1)  # [B, H, W, T, 1]
    valid_count = valid_mask_f.sum().clamp(min=1.0)
    pos_count_per_ch = (raw_target.float() * valid_mask_f).sum(dim=(0, 1, 2, 3))  # [C]
    p_pos = (pos_count_per_ch / valid_count).clamp(min=1e-3, max=1.0 - 1e-3)
    pos_weight_tensor = (1.0 - p_pos) / p_pos  # [C], broadcasts on last dim

    elementwise_loss = F.binary_cross_entropy_with_logits(
        pred.float(),
        raw_target.float(),
        pos_weight=pos_weight_tensor,
        reduction="none",
    )  # [B, H, W, T, C]
    return elementwise_loss[valid_expanded].mean().to(pred.dtype)


def _regression_loss(
    pred: Tensor,
    raw_target: Tensor,
    valid_mask: Tensor,
    norm_pix_loss: bool = False,
    max_patch_size: int = 1,
    regression_loss_type: str = "mse",
) -> Tensor:
    """Regression loss for continuous modalities.

    regression_loss_type selects MSE (default) or L1. L1 is more robust to
    long-tail targets — matches AlphaEarth's choice across all continuous
    reconstruction targets in arXiv:2507.22291 Table S2.

    If norm_pix_loss is True, apply MAE-style per-patch normalization to the
    target before computing the loss. The image is grouped into
    max_patch_size x max_patch_size patches at target resolution; for each
    patch, mean and variance are pooled over the (max_patch_size^2 * C) values
    (across valid pixels only) and used to normalize that patch's target.
    """
    if not norm_pix_loss:
        valid_expanded = valid_mask.unsqueeze(-1).expand_as(pred)
        pred_flat = pred[valid_expanded]
        target_flat = raw_target[valid_expanded]
        loss_fn = F.l1_loss if regression_loss_type == "l1" else F.mse_loss
        return loss_fn(pred_flat.float(), target_flat.float()).to(pred.dtype)

    b, h, w, t, c = pred.shape
    mps = max_patch_size
    if h % mps != 0 or w % mps != 0:
        raise ValueError(
            f"norm_pix_loss requires target H, W ({h}, {w}) divisible by "
            f"max_patch_size ({mps})"
        )

    pred_p = rearrange(pred, "b (ph i) (pw j) t c -> b ph pw t (i j c)", i=mps, j=mps)
    target_p = rearrange(
        raw_target, "b (ph i) (pw j) t c -> b ph pw t (i j c)", i=mps, j=mps
    )
    # Lift the spatial valid mask to per-(pixel, channel) and broadcast over T.
    valid_p = rearrange(valid_mask, "b (ph i) (pw j) -> b ph pw (i j)", i=mps, j=mps)
    valid_p_c = valid_p.unsqueeze(-1).expand(-1, -1, -1, -1, c)
    valid_p_c = rearrange(valid_p_c, "b ph pw n c -> b ph pw (n c)").unsqueeze(3)

    target_p_f = target_p.float()
    n_valid = valid_p_c.sum(dim=-1, keepdim=True).clamp(min=1).to(target_p_f.dtype)
    target_p_zeroed = target_p_f.masked_fill(~valid_p_c, 0.0)
    mean = target_p_zeroed.sum(dim=-1, keepdim=True) / n_valid
    diff = (target_p_f - mean).masked_fill(~valid_p_c, 0.0)
    var = (diff * diff).sum(dim=-1, keepdim=True) / n_valid
    target_normalized = (target_p_f - mean) / (var + 1e-6).sqrt()

    valid_full = valid_p_c.expand_as(pred_p)
    diff = pred_p.float() - target_normalized
    elementwise = diff.abs() if regression_loss_type == "l1" else diff * diff
    return elementwise[valid_full].mean().to(pred.dtype)


# ---------------------------------------------------------------------------
# F8: OlmoEarthTrainModule._all_reduce_grads / _clip_grad_norm (dab469e)
# ---------------------------------------------------------------------------


def all_reduce_grads_dab469e(self: OlmoEarthTrainModule) -> None:
    """Mean-reduce gradients across the data parallel group.

    Gradients are flattened into one buffer per dtype so the sync is a
    couple of large collectives instead of one per parameter.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return
    group = self.dp_process_group
    world_size = get_world_size(group)
    if world_size == 1:
        return
    grads_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    for p in self.model.parameters():
        if p.grad is not None:
            grads_by_dtype.setdefault(p.grad.dtype, []).append(p.grad)
    for grads in grads_by_dtype.values():
        flat = torch.cat([g.reshape(-1) for g in grads])
        dist.all_reduce(flat, group=group)
        flat.div_(world_size)
        offset = 0
        for g in grads:
            g.copy_(flat[offset : offset + g.numel()].view_as(g))
            offset += g.numel()


def clip_grad_norm_dab469e(
    self: OlmoEarthTrainModule,
    max_grad_norm: float,
    norm_type: float = 2.0,
    foreach: bool | None = None,
) -> torch.Tensor:
    """Clip the gradients."""
    # Pipeline parallel grad clipping required nightly torch
    # return torch.nn.utils.clip_grad_norm_(
    #     self.model.parameters(), max_grad_norm, norm_type=norm_type, foreach=foreach
    # )
    parameters = [p for p in self.model.parameters()]
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = nn.utils.get_total_norm(
        grads, norm_type=norm_type, error_if_nonfinite=False, foreach=foreach
    )

    # If total_norm is a DTensor, the placements must be `torch.distributed._tensor.ops.math_ops._NormPartial`.
    # We can simply reduce the DTensor to get the total norm in this tensor's process group
    # and then convert it to a local tensor.
    # NOTE: It has two purposes:
    #       1. to make sure the total norm is computed correctly when PP is used (see below)
    #       2. to return a reduced total_norm tensor whose .item() would return the correct value
    if isinstance(total_norm, DTensor):
        # Will reach here if any non-PP parallelism is used.
        # If only using PP, total_norm will be a local tensor.
        total_norm = total_norm.full_tensor()

    torch.nn.utils.clip_grads_with_norm_(
        parameters, max_grad_norm, total_norm, foreach=foreach
    )
    return total_norm
