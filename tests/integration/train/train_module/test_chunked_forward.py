"""Chunked model forward (``max_forward_location_queries``): same loss, same gradients."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from olmo_core.config import DType
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.nn.location_token_distillation_head import (
    LocationTokenDistillationHeadConfig,
)
from olmoearth_pretrain.nn.open_set_pixel_head import OpenSetPixelHeadConfig
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionHeadConfig,
    SupervisionModalityConfig,
    SupervisionTaskType,
)
from olmoearth_pretrain.train.chunked_forward import chunked_forward
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)

S2, WC, SRTM = (
    Modality.SENTINEL2_L2A.name,
    Modality.WORLDCOVER.name,
    Modality.SRTM.name,
)
MODALITIES = [S2, WC, SRTM]
WC_VALUES = [0.1, 0.2, 0.3]


class _Trainer:
    def __init__(self) -> None:
        self.metrics: dict[str, float] = {}
        self.global_step = 0
        self.max_steps = 10

    def record_metric(self, name, value, reduce_type=None, namespace=None) -> None:
        self.metrics[name] = value


@pytest.fixture(autouse=True)
def _fp32_matmul_highest():
    """Exact fp32 matmuls (importing the train callbacks sets "medium" process-wide)."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _open_set_head_config(tmp_dir: Path) -> OpenSetPixelHeadConfig:
    mapping = {
        "open_set": {
            "num_classes": 4,
            "classes": [
                {"global_id": i, "name": n}
                for i, n in enumerate(["Wheat", "Maize", "Building", "Road"])
            ],
            "training_datasets": [{"global_ids": [0, 1]}, {"global_ids": [2, 3]}],
        },
        "open_set_regression": {"datasets": [{"value_range": [0.0, 1.0]}]},
    }
    path = tmp_dir / "class_mapping.json"
    path.write_text(json.dumps(mapping))
    return OpenSetPixelHeadConfig(
        pixel_embedding_dim=8, max_pixels_per_sample=16, class_mapping_path=str(path)
    )


def _model_config(open_set_dir: Path | None = None) -> LatentMIMConfig:
    """Arm M in miniature: pooler + student, pixel targets, supervision, distillation.

    With ``open_set_dir``, arm O: plus the per-pixel open-set head.
    """
    common = dict(
        supported_modality_names=MODALITIES,
        num_heads=2,
        depth=1,
        mlp_ratio=1.0,
        max_sequence_length=12,
        drop_path=0.0,
        spatial_pos_encoding="rope",
    )
    return LatentMIMConfig(
        encoder_config=EncoderConfig(
            embedding_size=16,
            max_patch_size=8,
            min_patch_size=1,
            attention_pooler_config=AttentionPoolerConfig(
                pooler_dim=16, pooler_depth=1, student_dims=[8, 4]
            ),
            **common,
        ),
        decoder_config=PredictorConfig(
            encoder_embedding_size=16,
            decoder_embedding_size=16,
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
        open_set_head_config=(
            None if open_set_dir is None else _open_set_head_config(open_set_dir)
        ),
    )


def _train_module(
    max_forward_location_queries: int | None,
    open_set_dir: Path | None = None,
    cast_once: bool | None = None,
) -> LatentMIMTrainModule:
    """``cast_once`` None: fp32; False: bf16 autocast; True: bf16 autocast + cast-once."""
    torch.manual_seed(0)
    model = _model_config(open_set_dir).build()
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
        max_forward_location_queries=max_forward_location_queries,
        autocast_precision=None if cast_once is None else DType.bfloat16,
        cast_linear_weights_once=bool(cast_once),
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    train_module.on_attach = MagicMock(return_value=None)  # type: ignore
    train_module._attach_trainer(_Trainer())
    return train_module


def _batch(b: int = 6, hw: int = 8, t: int = 2) -> MaskedOlmoEarthSample:
    g = torch.Generator().manual_seed(1)
    s2 = torch.randn(b, hw, hw, t, 12, generator=g)
    s2_mask = torch.where(
        torch.rand(b, hw, hw, t, 3, generator=g) < 0.5,
        MaskValue.ONLINE_ENCODER.value,
        MaskValue.DECODER.value,
    )
    wc = torch.tensor(WC_VALUES)[torch.randint(0, 3, (b, hw, hw, 1, 1), generator=g)]
    srtm = torch.randn(b, hw, hw, 1, 1, generator=g)
    decode = torch.full((b, hw, hw, 1, 1), MaskValue.DECODER.value)
    days = torch.randint(1, 25, (b, t, 1), generator=g)
    months = torch.randint(0, 12, (b, t, 1), generator=g)
    labels = torch.randint(0, 4, (b, hw, hw, 1, 1), generator=g).float()
    labels[0] = 65535  # sample 0 unlabeled
    reg = torch.zeros(b, hw, hw, 1, 2)
    reg[1, ..., 0, 0] = 1
    reg[1, ..., 0, 1] = 30000
    return MaskedOlmoEarthSample(
        timestamps=torch.cat([days, months, torch.full((b, t, 1), 2021)], -1),
        sentinel2_l2a=s2,
        sentinel2_l2a_mask=s2_mask,
        worldcover=wc,
        worldcover_mask=decode,
        srtm=srtm,
        srtm_mask=decode.clone(),
        open_set=labels,
        open_set_mask=torch.full_like(labels, MaskValue.DECODER.value),
        open_set_regression=reg,
        open_set_regression_mask=torch.full_like(reg[..., :1], MaskValue.DECODER.value),
    )


def _loss_and_grads(
    max_forward_location_queries: int | None,
    patch_size: int,
    lqps: int,
    open_set_dir: Path | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], LatentMIMTrainModule]:
    train_module = _train_module(max_forward_location_queries, open_set_dir)
    batch = _batch()
    torch.manual_seed(2)  # the pixel-target draw
    loss, _, _, _, _ = train_module.model_forward(
        batch, patch_size, train_module.token_exit_cfg, location_query_patch_size=lqps
    )
    loss.backward()
    grads = {
        n: p.grad.clone()
        for n, p in train_module.model.named_parameters()
        if p.grad is not None
    }
    return loss.detach(), grads, train_module


def _assert_grad_close(got: torch.Tensor, want: torch.Tensor, name: str) -> None:
    """Equal up to fp32 summation order (observed: 3e-6 to 2e-5 relative per tensor)."""
    err = (got - want).norm() / want.norm().clamp(min=1e-12)
    assert err < 1e-4, f"{name}: relative gradient error {err:.2e}"


@pytest.mark.parametrize("open_set", [False, True])
@pytest.mark.parametrize("patch_size,lqps", [(2, 1), (4, 2), (2, 2)])
def test_chunked_forward_matches_full_batch(
    set_random_seeds: None, tmp_path: Path, patch_size: int, lqps: int, open_set: bool
) -> None:
    """2 and 3 chunks give the full-batch loss and every parameter gradient."""
    open_set_dir = tmp_path if open_set else None
    loss, grads, full = _loss_and_grads(None, patch_size, lqps, open_set_dir)
    if open_set:
        assert any(n.startswith("open_set_head.") for n in grads)
    batch = _batch()
    queries = (8 // lqps) ** 2  # per sample (8 x 8 pixel crop)
    assert full.num_forward_chunks(batch, patch_size, lqps) == 1
    assert len(grads) > 20
    for chunks in (2, 3):
        limit = -(-batch.batch_size * queries // chunks)
        loss_c, grads_c, chunked = _loss_and_grads(
            limit, patch_size, lqps, open_set_dir
        )
        assert chunked.num_forward_chunks(batch, patch_size, lqps) == chunks
        torch.testing.assert_close(loss_c, loss, rtol=1e-5, atol=1e-6)
        assert grads_c.keys() == grads.keys()
        for name, g in grads.items():
            _assert_grad_close(grads_c[name], g, name)


def test_train_batch_chunked_matches_full(set_random_seeds: None) -> None:
    """A whole train_batch (incl. loss scaling and metrics) is unchanged by chunking."""
    results = []
    for limit in (None, 6 * 64 // 2):
        train_module = _train_module(limit)
        torch.manual_seed(3)
        train_module.train_batch((2, _batch(), 1))
        results.append(
            (
                train_module.trainer.metrics,
                {
                    n: p.grad.clone()
                    for n, p in train_module.model.named_parameters()
                    if p.grad is not None
                },
            )
        )
    (m_full, g_full), (m_chunk, g_chunk) = results
    name = next(k for k in m_full if k.startswith("train/"))
    torch.testing.assert_close(m_chunk[name], m_full[name], rtol=1e-5, atol=1e-6)
    for n, g in g_full.items():
        _assert_grad_close(g_chunk[n], g, n)


def test_chunked_forward_replays_rng() -> None:
    """Dropout masks drawn in the forward are replayed in the backward recompute."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(5, 7), torch.nn.Dropout(0.5), torch.nn.Linear(7, 3)
    )
    x = torch.randn(9, 5)
    chunks = x.split(4)

    def run(i: int) -> dict[str, torch.Tensor]:
        return {"y": net(chunks[i]), "idx": torch.arange(len(chunks[i]))}

    torch.manual_seed(1)
    ref = torch.cat([run(i)["y"] for i in range(len(chunks))])
    (ref**2).sum().backward()
    ref_grads = [p.grad.clone() for p in net.parameters()]
    net.zero_grad()

    torch.manual_seed(1)
    out = chunked_forward(run, len(chunks), torch.device("cpu"))
    torch.testing.assert_close(out["y"], ref.detach())
    assert not out["idx"].requires_grad
    (out["y"] ** 2).sum().backward()
    for p, g in zip(net.parameters(), ref_grads, strict=True):
        torch.testing.assert_close(p.grad, g)


def test_chunk_count_rule() -> None:
    """Chunks = ceil(samples x location queries / limit), at most one per sample."""
    train_module = _train_module(1000)
    batch = _batch(b=6, hw=8)
    assert train_module.num_forward_chunks(batch, 2, 1) == 1  # 6 x 64 = 384
    assert train_module.num_forward_chunks(batch, 8, 8) == 1  # 6 x 1
    train_module.max_forward_location_queries = 100
    assert train_module.num_forward_chunks(batch, 2, 1) == 4  # ceil(384 / 100)
    assert train_module.num_forward_chunks(batch, 2, 2) == 1  # 6 x 16 = 96
    train_module.max_forward_location_queries = 1
    assert train_module.num_forward_chunks(batch, 2, 1) == 6


def test_chunk_count_spatial_token_rule() -> None:
    """With a spatial-token limit too, chunks = the larger of the two rules."""
    train_module = _train_module(None)
    batch = _batch(b=6, hw=8)  # 8 x 8 pixels
    train_module.max_forward_spatial_tokens = 20
    assert train_module.num_forward_chunks(batch, 2, 2) == 5  # 6 x 4 x 4 = 96 tokens
    assert train_module.num_forward_chunks(batch, 4, 4) == 2  # 6 x 2 x 2 = 24
    train_module.max_forward_location_queries = 1000
    assert train_module.num_forward_chunks(batch, 4, 1) == 2
    train_module.max_forward_spatial_tokens = 1000
    assert train_module.num_forward_chunks(batch, 2, 1) == 1  # 384 queries
    train_module.max_forward_location_queries = 100
    assert train_module.num_forward_chunks(batch, 2, 1) == 4  # queries: ceil(384 / 100)


def _train_batch_grads(limit: int | None, cast_once: bool) -> dict[str, torch.Tensor]:
    train_module = _train_module(limit, cast_once=cast_once)
    torch.manual_seed(3)
    train_module.train_batch((2, _batch(b=8), 1), dry_run=True)
    return {
        n: p.grad.clone()
        for n, p in train_module.model.named_parameters()
        if p.grad is not None
    }


def test_cast_once_chunked_matches_plain_autocast() -> None:
    """Under bf16 autocast, cast-once chunking gives plain autocast's chunked gradients.

    Each chunk's bf16 Linear weight gradients go onto the fp32 masters before the next
    chunk (``after_chunk_backward``), as plain autocast accumulates them, rather than
    being summed in bf16. (Chunked vs unchunked bf16 gradients differ by bf16 kernel
    rounding at the smaller batch, ~1e-3 relative here, against ~3e-2 between the bf16
    and fp32 gradients themselves.)
    """
    limit = 8 * 64 // 2  # 2 chunks
    assert _train_module(limit, cast_once=True).weight_caster is not None
    plain = _train_batch_grads(limit, cast_once=False)
    cast_once = _train_batch_grads(limit, cast_once=True)
    assert cast_once.keys() == plain.keys()
    for name, g in plain.items():
        torch.testing.assert_close(cast_once[name], g, rtol=0, atol=0, msg=name)
