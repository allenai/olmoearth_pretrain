"""MeanPooler in the full v1.3 stack (FT-efficient arms MP8 / MP6).

Mini arm-M model (pixel targets, supervision, student + distillation) with the attention
pooler replaced by the mean pooler: hand-checked pooling, no leakage from hidden inputs,
empty cells out of the decoder keys and the losses, gradients in every encoder block and a
full train_batch.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    MeanPooler,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.nn.location_token_distillation_head import (
    LocationTokenDistillationHeadConfig,
)
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionHeadConfig,
    SupervisionModalityConfig,
    SupervisionTaskType,
)
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)

S2, WC, SRTM, LATLON = (
    Modality.SENTINEL2_L2A.name,
    Modality.WORLDCOVER.name,
    Modality.SRTM.name,
    Modality.LATLON.name,
)
MODALITIES = [S2, WC, SRTM, LATLON]
WC_VALUES = [0.1, 0.2, 0.3]
DEPTH = 3
PS = 2
HW = 8
ONLINE = MaskValue.ONLINE_ENCODER.value
DECODER = MaskValue.DECODER.value


class _Trainer:
    def __init__(self) -> None:
        self.metrics: dict[str, float] = {}
        self.global_step = 0
        self.max_steps = 10

    def record_metric(self, name, value, reduce_type=None, namespace=None) -> None:
        self.metrics[name] = value


@pytest.fixture(autouse=True)
def _fp32_matmul_highest():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _model_config() -> LatentMIMConfig:
    common = dict(
        supported_modality_names=MODALITIES,
        num_heads=2,
        mlp_ratio=1.0,
        max_sequence_length=12,
        drop_path=0.0,
        spatial_pos_encoding="rope",
    )
    return LatentMIMConfig(
        encoder_config=EncoderConfig(
            embedding_size=16,
            depth=DEPTH,
            max_patch_size=8,
            min_patch_size=1,
            attention_pooler_config=AttentionPoolerConfig(
                pooler_dim=16, mean_pool=True, student_dims=[8, 4]
            ),
            **common,
        ),
        decoder_config=PredictorConfig(
            encoder_embedding_size=16,
            decoder_embedding_size=16,
            depth=1,
            use_attention_pooler=True,
            pooler_dim=16,
            **common,
        ),
        supervision_head_config=SupervisionHeadConfig(
            modality_configs={
                WC: SupervisionModalityConfig(
                    task_type=SupervisionTaskType.CLASSIFICATION,
                    num_output_channels=len(WC_VALUES),
                    weight=0.1,
                    class_values=WC_VALUES,
                ),
                SRTM: SupervisionModalityConfig(
                    task_type=SupervisionTaskType.REGRESSION,
                    num_output_channels=1,
                    regression_loss_type="l1",
                ),
            }
        ),
        location_token_distillation_head_config=LocationTokenDistillationHeadConfig(
            back_projection_hidden=8, gram_max_tokens=10_000
        ),
        projection_only_target=True,
    )


def _train_module() -> LatentMIMTrainModule:
    torch.manual_seed(0)
    model = _model_config().build()
    assert isinstance(model.encoder.attention_pooler, MeanPooler)
    config = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=64,
        loss_config=LossConfig(
            loss_config={
                "type": "modality_patch_discrimination_masked_negatives_vec",
                "tau": 0.1,
                "same_target_threshold": 0.999,
                "mask_negatives_for_modalities": [WC, SRTM],
            }
        ),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in MODALITIES},
        pixel_targets=True,
        ema_decay=(1.0, 1.0),
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    train_module.on_attach = MagicMock(return_value=None)  # type: ignore
    train_module._attach_trainer(_Trainer())
    return train_module


def _batch(
    b: int = 4,
    t: int = 2,
    seed: int = 1,
    ps: int = PS,
    hw: int = HW,
    empty_sample: bool = True,
) -> MaskedOlmoEarthSample:
    """Patch-consistent masks (per cell, timestep and band set).

    Sample 0 has no visible S2 token (only latlon is encoded: zero valid cells) unless
    ``empty_sample`` is False; sample 1 has its whole first patch row hidden (empty
    cells); the rest are random.
    """
    g = torch.Generator().manual_seed(seed)
    n = hw // ps
    s2 = torch.randn(b, hw, hw, t, 12, generator=g)
    cell_mask = torch.where(
        torch.rand(b, n, n, t, 3, generator=g) < 0.5, ONLINE, DECODER
    )
    if empty_sample:
        cell_mask[0] = DECODER
    cell_mask[1, 0] = DECODER
    s2_mask = cell_mask.repeat_interleave(ps, 1).repeat_interleave(ps, 2).float()
    wc = torch.tensor(WC_VALUES)[torch.randint(0, 3, (b, hw, hw, 1, 1), generator=g)]
    srtm = torch.randn(b, hw, hw, 1, 1, generator=g)
    decode = torch.full((b, hw, hw, 1, 1), DECODER, dtype=torch.float32)
    days = torch.randint(1, 25, (b, t, 1), generator=g)
    months = torch.randint(0, 12, (b, t, 1), generator=g)
    return MaskedOlmoEarthSample(
        timestamps=torch.cat([days, months, torch.full((b, t, 1), 2021)], -1),
        sentinel2_l2a=s2,
        sentinel2_l2a_mask=s2_mask,
        worldcover=wc,
        worldcover_mask=decode,
        srtm=srtm,
        srtm_mask=decode.clone(),
        latlon=torch.randn(b, 2, generator=g),
        latlon_mask=torch.full((b, 1), ONLINE, dtype=torch.float32),
    )


def _expected_valid(batch: MaskedOlmoEarthSample) -> torch.Tensor:
    m = batch.sentinel2_l2a_mask[:, ::PS, ::PS]  # [B, n, n, T, S]
    return (m == ONLINE).flatten(3).any(-1)


def _forward(model, batch: MaskedOlmoEarthSample, seed: int = 5, ps: int = PS):
    torch.manual_seed(seed)  # pixel-target draw
    return model.forward(batch, patch_size=ps)


def test_encoder_location_tokens_are_the_masked_mean() -> None:
    """location_tokens = norm(mean of the visible S2 output tokens per cell)."""
    model = _train_module().model
    batch = _batch()
    out = model.encoder(batch, patch_size=PS, input_res=10)
    loc, valid = out["location_tokens"], out["location_valid"]
    assert loc.shape == (4, HW // PS, HW // PS, 16)
    assert torch.equal(valid, _expected_valid(batch))
    assert not valid[0].any() and not valid[1, 0].any() and valid[1, 1:].any()

    tm = out["tokens_and_masks"]
    tokens = getattr(tm, S2)  # [B, n, n, T, S, D] post-norm encoder outputs
    visible = getattr(tm, f"{S2}_mask") == ONLINE
    sums = (tokens * visible[..., None]).sum(dim=(3, 4))
    counts = visible.sum(dim=(3, 4))
    means = sums / counts.clamp(min=1)[..., None]
    want = model.encoder.attention_pooler.norm(means)
    torch.testing.assert_close(loc, want)
    # an empty cell is the norm of zero
    torch.testing.assert_close(
        loc[0, 0, 0], model.encoder.attention_pooler.norm(torch.zeros(16))
    )
    assert out["student_location_tokens"].shape == (4, HW // PS, HW // PS, 8)


def test_hidden_inputs_do_not_leak() -> None:
    """+100 on every hidden S2 value changes no location token, decoder output or student.

    At the base patch size (8): below it FlexiPatchEmbed resizes the whole image before
    patchifying, so neighbouring pixels already bleed into a patch's embedding (true of
    the released model too, unrelated to the pooler).
    """
    model = _train_module().model
    batch = _batch(ps=8, hw=32)
    noise = torch.zeros_like(batch.sentinel2_l2a)
    for s, bands in enumerate(Modality.SENTINEL2_L2A.bandsets_as_indices()):
        noise[..., bands] = 100.0 * (batch.sentinel2_l2a_mask[..., s : s + 1] != ONLINE)
    assert noise.any()
    noisy = batch._replace(sentinel2_l2a=batch.sentinel2_l2a + noise)

    a = _forward(model, batch, ps=8)
    b = _forward(model, noisy, ps=8)
    latent_a, decoded_a = a[0], a[1]
    latent_b, decoded_b = b[0], b[1]
    for name in (S2,):
        va = getattr(latent_a, f"{name}_mask") == ONLINE
        torch.testing.assert_close(
            getattr(latent_a, name)[va], getattr(latent_b, name)[va]
        )
    torch.testing.assert_close(a[6]["location_tokens"], b[6]["location_tokens"])
    for name in decoded_a.modalities:
        torch.testing.assert_close(getattr(decoded_a, name), getattr(decoded_b, name))
    for k in a[5]:
        torch.testing.assert_close(a[5][k], b[5][k])
    torch.testing.assert_close(
        a[6]["student_location_tokens"], b[6]["student_location_tokens"]
    )


def _perturb_invalid_cells(pooler: MeanPooler):
    """Forward hook: +100 on the location tokens of the empty cells."""

    def hook(module, args, output):
        loc, pos, student, valid = output
        loc = loc + 100.0 * (~valid)[..., None]
        if student is not None:
            student = student + 100.0 * (~valid)[..., None]
        return loc, pos, student, valid

    return pooler.register_forward_hook(hook)


def _losses(train_module: LatentMIMTrainModule, batch: MaskedOlmoEarthSample):
    torch.manual_seed(7)
    train_module.trainer.metrics.clear()
    loss, *_ = train_module.model_forward(batch, PS, train_module.token_exit_cfg)
    return loss, dict(train_module.trainer.metrics)


def test_empty_cells_are_out_of_the_decoder_and_losses() -> None:
    """Changing the tokens of empty cells changes neither the decoder nor any loss.

    (A sample with no valid cell at all keeps every key, so it is left out here.)
    """
    train_module = _train_module()
    model = train_module.model
    batch = _batch(empty_sample=False)
    assert not _expected_valid(batch).all()
    a = _forward(model, batch)
    loss_a, metrics_a = _losses(train_module, batch)
    handle = _perturb_invalid_cells(model.encoder.attention_pooler)
    try:
        b = _forward(model, batch)
        loss_b, metrics_b = _losses(train_module, batch)
    finally:
        handle.remove()
    assert not torch.allclose(a[6]["location_tokens"], b[6]["location_tokens"])
    for name in a[1].modalities:
        torch.testing.assert_close(getattr(a[1], name), getattr(b[1], name))
    torch.testing.assert_close(loss_a, loss_b)
    for k, v in metrics_a.items():
        torch.testing.assert_close(torch.as_tensor(metrics_b[k]), torch.as_tensor(v))


def test_no_nan_and_gradients_reach_every_encoder_block() -> None:
    """Sample 0 has zero valid cells: loss and grads stay finite; all blocks get grads."""
    train_module = _train_module()
    model = train_module.model
    batch = _batch()
    torch.manual_seed(7)
    loss, *_ = train_module.model_forward(batch, PS, train_module.token_exit_cfg)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    for i in range(DEPTH):
        grads = [
            p.grad
            for n, p in model.encoder.named_parameters()
            if n.startswith(f"blocks.{i}.")
        ]
        assert grads and all(g is not None and g.abs().sum() > 0 for g in grads), i
    pooler = model.encoder.attention_pooler
    assert pooler.norm.weight.grad.abs().sum() > 0
    assert pooler.student[0].weight.grad.abs().sum() > 0


def test_train_batch_runs() -> None:
    """A full train_batch (pixel targets + supervision + distillation) gives finite metrics."""
    train_module = _train_module()
    torch.manual_seed(3)
    train_module.train_batch((PS, _batch(), None))  # no lqps budget
    metrics = train_module.trainer.metrics
    assert any("distill" in k for k in metrics), metrics.keys()
    assert any(WC in k for k in metrics), metrics.keys()
    for k, v in metrics.items():
        assert torch.isfinite(torch.as_tensor(v)).all(), k
