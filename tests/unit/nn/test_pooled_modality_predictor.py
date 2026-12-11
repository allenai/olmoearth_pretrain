"""Unit tests for the pooled-modality encoder."""

import pytest
import torch

from olmoearth_pretrain.data.constants import ModalitySpec
from olmoearth_pretrain.nn.pooled_modality_predictor import (
    DimsToPool,
    EncodeEarlyAttnPool,
)
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample


def test_encode_early_attn_pool_rejects_token_exit(
    supported_modalities: list[ModalitySpec],
    masked_sample_dict: dict[str, torch.Tensor],
) -> None:
    """A token exit config with an exit depth above 0 is rejected."""
    encoder = EncodeEarlyAttnPool(
        dims_to_pool=DimsToPool.MODALITY,
        embedding_size=64,
        max_patch_size=8,
        min_patch_size=1,
        num_heads=2,
        mlp_ratio=4.0,
        depth=2,
        drop_path=0.0,
        supported_modalities=supported_modalities,
        max_sequence_length=12,
    )
    x = MaskedOlmoEarthSample(**masked_sample_dict)

    with pytest.raises(NotImplementedError, match="token_exit_cfg"):
        encoder.forward(
            x, patch_size=4, token_exit_cfg={"sentinel2_l2a": 1, "latlon": 0}
        )
