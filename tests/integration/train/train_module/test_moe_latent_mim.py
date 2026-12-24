"""MoE encoder in the LatentMIM train module (upcycling, chunking, cast-once, metrics).

Arm M/O in miniature (the fixtures of ``test_chunked_forward.py``) with a 3-block
encoder whose last two blocks get the MoE MLP.
"""

import dataclasses
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from olmo_core.config import DType
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.nn.moe import MoEConfig, MoEMlp, upcycle_state_dict
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)

from .test_chunked_forward import MODALITIES, _batch, _model_config, _Trainer

MOE_LAYERS = [1, 2]


@pytest.fixture(autouse=True)
def _fp32_matmul_highest():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _config(
    moe: bool,
    open_set_dir: Path | None = None,
    aux: float = 0.01,
    z: float = 0.001,
) -> LatentMIMConfig:
    config = _model_config(open_set_dir)
    config.encoder_config = dataclasses.replace(
        config.encoder_config,
        depth=3,
        moe_config=(
            MoEConfig(
                num_experts=4,
                top_k=2,
                layers=MOE_LAYERS,
                aux_loss_weight=aux,
                z_loss_weight=z,
                router_init_std=0.3,
            )
            if moe
            else None
        ),
    )
    return config


def _train_module(
    model: torch.nn.Module,
    limit: int | None = None,
    cast_once: bool | None = None,
) -> LatentMIMTrainModule:
    config = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=4,
        loss_config=LossConfig(
            loss_config={
                "type": "modality_patch_discrimination_masked_negatives_vec",
                "tau": 0.1,
                "same_target_threshold": 0.999,
                "mask_negatives_for_modalities": MODALITIES[1:],
            }
        ),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in MODALITIES},
        pixel_targets=True,
        ema_decay=(1.0, 1.0),
        max_forward_location_queries=limit,
        autocast_precision=None if cast_once is None else DType.bfloat16,
        cast_linear_weights_once=bool(cast_once),
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    train_module.on_attach = MagicMock(return_value=None)  # type: ignore
    train_module._attach_trainer(_Trainer())
    return train_module


def _dense_and_upcycled(
    open_set_dir: Path | None = None, **moe_kwargs
) -> tuple[torch.nn.Module, torch.nn.Module]:
    torch.manual_seed(0)
    dense = _config(False, open_set_dir).build()
    torch.manual_seed(1)
    moe = _config(True, open_set_dir, **moe_kwargs).build()
    sd = upcycle_state_dict(dense.state_dict(), moe.state_dict())
    moe.load_state_dict(sd, strict=True)
    return dense, moe


def _loss_and_grads(
    train_module: LatentMIMTrainModule, patch_size: int = 2, lqps: int = 1
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    torch.manual_seed(2)  # the pixel-target draw
    loss, _, _, _, _ = train_module.model_forward(
        _batch(),
        patch_size,
        train_module.token_exit_cfg,
        location_query_patch_size=lqps,
    )
    loss.backward()
    grads = {
        n: p.grad.clone()
        for n, p in train_module.model.named_parameters()
        if p.grad is not None
    }
    return loss.detach(), grads


def test_moe_config_round_trip_and_build() -> None:
    """The MoE config survives config.json (as eval harnesses rebuild the encoder)."""
    config = _config(True)
    rebuilt = Config.from_dict(config.as_config_dict())
    assert rebuilt.encoder_config.moe_config == config.encoder_config.moe_config
    model = rebuilt.build()
    kinds = [type(b.mlp).__name__ for b in model.encoder.blocks]
    assert kinds == ["Mlp", "MoEMlp", "MoEMlp"]
    # The pooler and decoder stay dense.
    assert not any(
        isinstance(m, MoEMlp) for m in model.encoder.attention_pooler.modules()
    )
    assert not any(isinstance(m, MoEMlp) for m in model.decoder.modules())


@pytest.mark.parametrize("open_set", [False, True])
def test_upcycled_model_reproduces_dense_loss_and_shared_grads(
    tmp_path: Path, open_set: bool
) -> None:
    """Step 0: same loss as the dense model; non-MoE gradients equal the dense ones.

    The aux losses are off here (they add router-only gradients); the expert
    gradients sum to the dense MLP gradient.
    """
    open_set_dir = tmp_path if open_set else None
    dense, moe = _dense_and_upcycled(open_set_dir, aux=0.0, z=0.0)
    loss_d, grads_d = _loss_and_grads(_train_module(dense))
    loss_m, grads_m = _loss_and_grads(_train_module(moe))
    torch.testing.assert_close(loss_m, loss_d, rtol=1e-5, atol=1e-6)
    for name, g in grads_d.items():
        if ".mlp." in name and any(f"blocks.{i}." in name for i in MOE_LAYERS):
            if name.startswith("encoder.blocks."):
                prefix, param = name.split(".mlp.")
                summed = sum(
                    grads_m[f"{prefix}.mlp.experts.{e}.{param}"] for e in range(4)
                )
                err = (summed - g).norm() / g.norm()
                assert err < 1e-4, f"{name}: {err:.2e}"
                continue
        err = (grads_m[name] - g).norm() / g.norm().clamp(min=1e-12)
        assert err < 1e-4, f"{name}: relative gradient error {err:.2e}"
    # With identical experts the gates do not change the output: no router gradient.
    for i in MOE_LAYERS:
        assert grads_m[f"encoder.blocks.{i}.mlp.router"].abs().max() < 1e-6


def test_upcycled_encoder_eval_outputs_match_dense() -> None:
    """Eval (fast pass, no padding mask) location tokens and student match the dense."""
    dense, moe = _dense_and_upcycled()
    batch = _batch()
    outs = []
    for model in (dense, moe):
        model.eval()
        with torch.no_grad():
            out = model.encoder(
                batch.unmask(),
                patch_size=2,
                fast_pass=True,
                location_query_patch_size=1,
            )
        outs.append(out)
    for key in ("location_tokens", "student_location_tokens"):
        torch.testing.assert_close(outs[1][key], outs[0][key], rtol=1e-5, atol=1e-5)


def test_chunked_forward_with_moe() -> None:
    """Chunked == unchunked except the per-chunk aux losses (router gradients only)."""
    _, moe = _dense_and_upcycled(aux=0.0, z=0.0)
    # Make the experts distinct so routing matters.
    with torch.no_grad():
        for m in moe.modules():
            if isinstance(m, MoEMlp):
                for e in m.experts:
                    e.fc1.weight.mul_(1 + 0.1 * torch.randn_like(e.fc1.weight))
    state = {k: v.clone() for k, v in moe.state_dict().items()}
    loss, grads = _loss_and_grads(_train_module(moe))
    moe.load_state_dict(state)
    moe.zero_grad(set_to_none=True)
    batch = _batch()
    limit = -(-batch.batch_size * 64 // 3)  # 3 chunks at ps2 / lqps1
    tm = _train_module(moe, limit=limit)
    assert tm.num_forward_chunks(batch, 2, 1) == 3
    loss_c, grads_c = _loss_and_grads(tm)
    torch.testing.assert_close(loss_c, loss, rtol=1e-5, atol=1e-6)
    assert grads_c.keys() == grads.keys()
    for name, g in grads.items():
        err = (grads_c[name] - g).norm() / g.norm().clamp(min=1e-12)
        assert err < 1e-4, f"{name}: {err:.2e}"


def test_aux_loss_reaches_router_through_chunks_and_metrics() -> None:
    """The aux gradient reaches the router chunked too; train_batch logs moe metrics."""
    _, moe = _dense_and_upcycled()
    batch = _batch()
    limit = -(-batch.batch_size * 64 // 2)
    for lim in (None, limit):
        moe.zero_grad(set_to_none=True)
        tm = _train_module(moe, limit=lim)
        torch.manual_seed(3)
        tm.train_batch((2, batch, 1))
        for i in MOE_LAYERS:
            g = moe.encoder.blocks[i].mlp.router.grad
            assert g is not None and g.abs().sum() > 0
        metrics = tm.trainer.metrics
        assert "train/moe/lb_loss" in metrics and "train/moe/z_loss" in metrics
        loads = torch.stack([metrics[f"train/moe/L1/load_{e}"] for e in range(4)])
        torch.testing.assert_close(loads.sum(), torch.tensor(1.0))
        assert metrics["train/moe/lb_loss"] >= 1.0 - 1e-5


def test_cast_once_chunked_matches_plain_autocast_with_moe() -> None:
    """bf16 cast-once + chunking gives plain autocast's gradients with MoE layers."""
    results = []
    for cast in (False, True):
        _, moe = _dense_and_upcycled()
        limit = 6 * 64 // 2
        tm = _train_module(moe, limit=limit, cast_once=cast)
        torch.manual_seed(3)
        tm.train_batch((2, _batch(), 1), dry_run=True)
        results.append(
            {n: p.grad.clone() for n, p in moe.named_parameters() if p.grad is not None}
        )
    plain, cast_once = results
    assert cast_once.keys() == plain.keys()
    assert any(".experts." in n for n in plain)
    for name, g in plain.items():
        torch.testing.assert_close(cast_once[name], g, rtol=0, atol=0, msg=name)
