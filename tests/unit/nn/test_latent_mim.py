"""Unit tests for the LatentMIM model wrapper."""

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.collate import (
    collate_single_masked_batched,
    count_seq_lengths,
)
from olmoearth_pretrain.data.constants import BASE_GSD, MISSING_VALUE, Modality
from olmoearth_pretrain.data.dataset import OlmoEarthSample
from olmoearth_pretrain.datatypes import MaskValue
from olmoearth_pretrain.nn.flexi_vit import (
    Encoder,
    EncoderConfig,
    PredictorBase,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import (
    FrozenTargetProjection,
    LatentMIM,
    LatentMIMConfig,
)
from olmoearth_pretrain.nn.pooled_modality_predictor import (
    EncoderEarlyAttnPoolConfig,
    PooledModalityPredictorConfig,
)
from olmoearth_pretrain.train.masking import MaskingConfig

torch.set_default_device("cpu")


@pytest.fixture
def supported_modality_names() -> list[str]:
    """Return the supported modality names for the test."""
    return [
        Modality.SENTINEL2_L2A.name,
        Modality.SENTINEL1.name,
        Modality.WORLDCOVER.name,
        Modality.LATLON.name,
    ]


def _latent_mim_config(
    supported_modality_names: list[str], projection_only_target: bool
) -> LatentMIMConfig:
    encoder_config = EncoderConfig(
        supported_modality_names=supported_modality_names,
        embedding_size=16,
        max_patch_size=8,
        num_heads=2,
        mlp_ratio=1.0,
        depth=2,
        drop_path=0.1,
        max_sequence_length=12,
    )
    predictor_config = PredictorConfig(
        supported_modality_names=supported_modality_names,
        encoder_embedding_size=16,
        decoder_embedding_size=16,
        depth=2,
        mlp_ratio=1.0,
        num_heads=2,
        max_sequence_length=12,
        drop_path=0.0,
        output_embedding_size=None,
    )
    return LatentMIMConfig(
        encoder_config=encoder_config,
        decoder_config=predictor_config,
        projection_only_target=projection_only_target,
    )


@pytest.fixture
def latent_mim_model(
    supported_modality_names: list[str], set_random_seeds: None
) -> LatentMIM:
    """A LatentMIM model with the standard full-copy target encoder."""
    model = _latent_mim_config(supported_modality_names, False).build()
    model.to(device="cpu")
    return model


def test_projection_target_matches_exit0_target_encoder(
    latent_mim_model: LatentMIM,
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
) -> None:
    """FrozenTargetProjection must reproduce the full target encoder at exit 0."""
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    patch_size, masked_batch = collate_single_masked_batched(
        samples_without_missing_modalities,
        transform=None,
        masking_strategy=masking_strategy,
    )
    unmasked = masked_batch.unmask()
    token_exit_cfg = {modality: 0 for modality in Modality.names()}

    full_target = latent_mim_model.target_encoder
    projection_target = FrozenTargetProjection(full_target)
    # eval mode so stochastic band dropout is off for both paths
    full_target.eval()
    projection_target.eval()

    with torch.no_grad():
        expected = full_target.forward(
            unmasked, patch_size=patch_size, token_exit_cfg=token_exit_cfg
        )
        actual = projection_target.forward(
            unmasked, patch_size=patch_size, token_exit_cfg=token_exit_cfg
        )

    expected_tokens = expected["tokens_and_masks"]
    actual_tokens = actual["tokens_and_masks"]
    assert set(actual_tokens.modalities) == set(expected_tokens.modalities)
    for modality in expected_tokens.modalities:
        torch.testing.assert_close(
            getattr(actual_tokens, modality), getattr(expected_tokens, modality)
        )
        mask_name = f"{modality}_mask"
        torch.testing.assert_close(
            getattr(actual_tokens, mask_name), getattr(expected_tokens, mask_name)
        )


def test_target_encoder_stays_in_eval_mode(
    latent_mim_model: LatentMIM,
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
) -> None:
    """model.train() must leave the target encoder deterministic."""
    latent_mim_model.train()
    assert latent_mim_model.encoder.training
    assert not latent_mim_model.target_encoder.training

    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    patch_size, masked_batch = collate_single_masked_batched(
        samples_without_missing_modalities,
        transform=None,
        masking_strategy=masking_strategy,
    )
    unmasked = masked_batch.unmask()
    # Exit at full depth so the targets pass through the drop-path blocks.
    token_exit_cfg = {modality: 2 for modality in Modality.names()}

    with torch.no_grad():
        first, second = (
            latent_mim_model.target_encoder.forward(
                unmasked, patch_size=patch_size, token_exit_cfg=token_exit_cfg
            )["tokens_and_masks"]
            for _ in range(2)
        )
    for modality in first.modalities:
        torch.testing.assert_close(getattr(first, modality), getattr(second, modality))


def test_projection_target_rejects_nonzero_exits(
    latent_mim_model: LatentMIM,
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
) -> None:
    """Non-zero token exit depths are not representable by the projection target."""
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    patch_size, masked_batch = collate_single_masked_batched(
        samples_without_missing_modalities,
        transform=None,
        masking_strategy=masking_strategy,
    )
    projection_target = FrozenTargetProjection(latent_mim_model.target_encoder)
    token_exit_cfg = {modality: 1 for modality in Modality.names()}
    with pytest.raises(ValueError, match="exit depths 0"):
        projection_target.forward(
            masked_batch.unmask(), patch_size=patch_size, token_exit_cfg=token_exit_cfg
        )


def test_projection_only_target_build(
    supported_modality_names: list[str], set_random_seeds: None
) -> None:
    """projection_only_target=True builds a frozen projection with no blocks."""
    model = _latent_mim_config(supported_modality_names, True).build()
    assert isinstance(model.target_encoder, FrozenTargetProjection)
    assert all(not p.requires_grad for p in model.target_encoder.parameters())
    target_keys = model.target_encoder.state_dict().keys()
    assert not any("blocks" in key for key in target_keys)
    # The projection weights match the online encoder's at init.
    torch.testing.assert_close(
        model.target_encoder.patch_embeddings.state_dict(),
        model.encoder.patch_embeddings.state_dict(),
    )


@pytest.mark.parametrize("patch_size", [1, 2, 8])
@pytest.mark.parametrize(
    "strategy_config",
    [
        {"type": "random"},
        {
            "type": "random_time_with_decode",
            "only_decode_modalities": [Modality.WORLDCOVER.name],
        },
    ],
)
@pytest.mark.parametrize(
    "samples_fixture",
    ["samples_with_missing_modalities", "samples_without_missing_modalities"],
)
def test_collated_seq_lengths_match_model(
    latent_mim_model: LatentMIM,
    request: pytest.FixtureRequest,
    samples_fixture: str,
    strategy_config: dict,
    patch_size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """count_seq_lengths' per-sample token counts give the maxima the model reads from its masks."""
    rng = np.random.default_rng(0)
    samples = []
    for _, sample in request.getfixturevalue(samples_fixture):
        # Missing pixels inside patches: the token mask is the first pixel's.
        sentinel2_l2a = sample.sentinel2_l2a.copy()
        sentinel2_l2a[rng.random(sentinel2_l2a.shape[:3]) < 0.2] = MISSING_VALUE
        # naip_10 stays in: it is not a modality of the model, so it is not counted.
        samples.append((patch_size, sample._replace(sentinel2_l2a=sentinel2_l2a)))
    masking_strategy = MaskingConfig(strategy_config=strategy_config).build()
    only_decode_modalities = strategy_config.get("only_decode_modalities", [])
    _, masked_batch = collate_single_masked_batched(
        samples, transform=None, masking_strategy=masking_strategy
    )
    assert Modality.NAIP_10.name in masked_batch.modalities
    seq_lengths = count_seq_lengths(
        masked_batch,
        patch_size,
        set(masked_batch.modalities)
        & set(latent_mim_model.encoder.supported_modality_names),
    )
    max_length_of_unmasked_tokens, max_length_of_decoded_tokens = seq_lengths.amax(
        dim=0
    ).tolist()

    computed: dict[str, list[int]] = {"encoder": [], "decoded": [], "unmasked": []}
    remove_masked_tokens = Encoder.remove_masked_tokens
    split_x_y = PredictorBase.split_x_y

    def recording_remove_masked_tokens(x, mask, max_length=None):  # type: ignore[no-untyped-def]
        computed["encoder"].append(int(mask.sum(-1).max()))
        return remove_masked_tokens(x, mask, max_length)

    def recording_split_x_y(tokens, mask, *max_lengths):  # type: ignore[no-untyped-def]
        computed["decoded"].append(int((mask == MaskValue.DECODER.value).sum(-1).max()))
        computed["unmasked"].append(
            int((mask == MaskValue.ONLINE_ENCODER.value).sum(-1).max())
        )
        return split_x_y(tokens, mask, *max_lengths)

    monkeypatch.setattr(
        Encoder, "remove_masked_tokens", staticmethod(recording_remove_masked_tokens)
    )
    monkeypatch.setattr(PredictorBase, "split_x_y", staticmethod(recording_split_x_y))

    outputs = []
    for max_lengths in [
        {},
        {
            "max_length_of_unmasked_tokens": max_length_of_unmasked_tokens,
            "max_length_of_decoded_tokens": max_length_of_decoded_tokens,
        },
    ]:
        torch.manual_seed(0)
        outputs.append(
            latent_mim_model(
                masked_batch,
                patch_size,
                only_decode_modalities=only_decode_modalities,
                **max_lengths,
            )[1]
        )

    assert computed["encoder"] and computed["decoded"]
    assert set(computed["encoder"]) == {max_length_of_unmasked_tokens}
    assert set(computed["unmasked"]) == {max_length_of_unmasked_tokens}
    assert set(computed["decoded"]) == {max_length_of_decoded_tokens}
    for modality in outputs[0].modalities:
        torch.testing.assert_close(
            getattr(outputs[1], modality), getattr(outputs[0], modality), rtol=0, atol=0
        )


def test_pooled_encoder_and_predictor_take_latent_mim_arguments(
    supported_modality_names: list[str],
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
) -> None:
    """The pooled encoder and predictor take LatentMIM.forward's arguments.

    They ignore the sequence-length hints; the encoder rejects decode-only modalities.
    """
    model = LatentMIMConfig(
        encoder_config=EncoderEarlyAttnPoolConfig(
            supported_modality_names=supported_modality_names,
            embedding_size=64,
            max_patch_size=8,
            num_heads=2,
            mlp_ratio=1.0,
            depth=2,
            drop_path=0.1,
            max_sequence_length=12,
        ),
        decoder_config=PooledModalityPredictorConfig(
            supported_modality_names=supported_modality_names,
            encoder_embedding_size=64,
            decoder_embedding_size=64,
            depth=2,
            mlp_ratio=1.0,
            num_heads=2,
            max_sequence_length=12,
            drop_path=0.0,
            output_embedding_size=None,
        ),
    ).build()
    # naip_10 is not a modality of the model.
    samples = [
        (patch_size, sample._replace(naip_10=None))
        for patch_size, sample in samples_without_missing_modalities
    ]
    patch_size, masked_batch = collate_single_masked_batched(
        samples,
        transform=None,
        masking_strategy=MaskingConfig(strategy_config={"type": "random"}).build(),
    )
    seq_lengths = count_seq_lengths(masked_batch, patch_size, masked_batch.modalities)
    max_length_of_unmasked_tokens, max_length_of_decoded_tokens = seq_lengths.amax(
        dim=0
    ).tolist()

    outputs = []
    for max_lengths in [
        {},
        {
            "max_length_of_unmasked_tokens": max_length_of_unmasked_tokens,
            "max_length_of_decoded_tokens": max_length_of_decoded_tokens,
        },
    ]:
        torch.manual_seed(0)
        outputs.append(model(masked_batch, patch_size, **max_lengths)[1])
    for modality in outputs[0].modalities:
        assert torch.equal(getattr(outputs[1], modality), getattr(outputs[0], modality))

    with pytest.raises(NotImplementedError, match="only_decode_modalities"):
        model(
            masked_batch, patch_size, only_decode_modalities=[Modality.WORLDCOVER.name]
        )
    with pytest.raises(NotImplementedError, match="only_decode_modalities"):
        model.encoder.apply_attn(
            model.encoder.patch_embeddings(masked_batch, patch_size),
            masked_batch.timestamps,
            patch_size,
            BASE_GSD,
            only_decode_modalities=[Modality.WORLDCOVER.name],
        )
