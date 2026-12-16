"""Unit tests for the pooled-modality encoder."""

import torch

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.nn.pooled_modality_predictor import EncoderEarlyAttnPoolConfig
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample


def test_early_attn_pool_encoder_trains_with_drop_path(
    masked_sample_dict: dict[str, torch.Tensor],
) -> None:
    """Drop path runs on the encoder's padded tokens, before and after pooling.

    The encoder never packs tokens (it has no flash attention path), so its blocks
    must not get packed-sample boundaries: DropPath would read them as packed
    tokens and fail.
    """
    torch.manual_seed(0)
    encoder = EncoderEarlyAttnPoolConfig(
        supported_modality_names=[
            Modality.SENTINEL2_L2A.name,
            Modality.LATLON.name,
            Modality.WORLDCOVER.name,
        ],
        embedding_size=64,
        num_heads=2,
        depth=2,
        mlp_ratio=4.0,
        max_patch_size=8,
        min_patch_size=1,
        max_sequence_length=12,
        drop_path=0.5,
        num_pre_modality_pooling_layers=1,
    ).build()
    encoder.train()

    output = encoder(MaskedOlmoEarthSample(**masked_sample_dict), patch_size=4)

    pooled = output["pooled_tokens_and_masks"]["modality_pooled_tokens"]
    assert torch.isfinite(pooled).all()
    pooled.sum().backward()
