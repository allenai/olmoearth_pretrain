"""Arms HCI12 / HCI16: the HC encoder with interleaved A / B blocks (``HierarchicalClsConfig.schedule``).

Same mini model and batches as ``test_hcr_ps4_train.py`` (native fixed patch size 4 on a
16x16 image), without the capture reconstructor and with a block schedule. Checked: shapes
and a finite loss (T 1/3/12, S2 alone and S2 + S1 + Landsat), no leakage of hidden inputs,
the A -> B reshape and B -> A split (every block's input is exactly what the schedule
says), the all-A-then-all-B schedule equals arm HC with ``hc_cls_norm`` removed, gradients
reach every A and B block, a finite train_batch, config round trip and the strict FT encoder
load, fast_pass == masked pass, and the schedule validation.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig
from torch import nn

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.nn.flexi_vit import HierarchicalClsConfig
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)
from tests.integration.train.train_module import test_hcr_train as hcr

S2, S1, LS, WC = hcr.S2, hcr.S1, hcr.LS, hcr.WC
PS = 4
HW = 16
N = HW // PS
# mini versions of HCI12 (A B x 6) and HCI16 (A B B B x 4)
SCHEDULES = {"HCI12": "AB" * 3, "HCI16": "ABBB" * 2}


@pytest.fixture(autouse=True)
def _fp32_matmul_highest():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _model_config(schedule: str | None) -> LatentMIMConfig:
    cfg = hcr._model_config(False)
    cfg.hc_recon_config = None
    enc = cfg.encoder_config
    enc.min_patch_size = PS
    enc.max_patch_size = PS
    if schedule is not None:
        enc.depth = schedule.count("B")
        enc.hcls_config.stage_a_depth = schedule.count("A")
        enc.hcls_config.schedule = schedule
    return cfg


def _train_module(schedule: str | None) -> LatentMIMTrainModule:
    torch.manual_seed(0)
    model = _model_config(schedule).build()
    config = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=64,
        loss_config=LossConfig(
            loss_config={
                "type": "modality_patch_discrimination_masked_negatives_vec",
                "tau": 0.1,
                "same_target_threshold": 0.999,
                "mask_negatives_for_modalities": [WC],
            }
        ),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in hcr.MODALITIES},
        pixel_targets=True,
        ema_decay=(1.0, 1.0),
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    train_module.on_attach = MagicMock(return_value=None)  # type: ignore
    train_module._attach_trainer(hcr._Trainer())
    return train_module


def _batch(s2_only: bool = False, **kw):
    batch = hcr._batch(ps=PS, hw=HW, **kw)
    if s2_only:
        batch = batch._replace(
            sentinel1=None, sentinel1_mask=None, landsat=None, landsat_mask=None
        )
    return batch


def _enc(model, batch, **kw):
    return model.encoder(batch, patch_size=PS, input_res=10, **kw)


@pytest.mark.parametrize("arm", list(SCHEDULES))
@pytest.mark.parametrize("t", [1, 3, 12])
@pytest.mark.parametrize("s2_only", [False, True])
def test_shapes_and_finite_loss(arm: str, t: int, s2_only: bool) -> None:
    """Location-token grid at d16 (the B width); finite encoder and decoder outputs."""
    model = _train_module(SCHEDULES[arm]).model
    batch = _batch(t=t, s2_only=s2_only)
    out = _enc(model, batch)
    loc = out["location_tokens"]
    assert loc.shape[0] == 3 and loc.shape[-1] == 16
    assert loc.numel() == 3 * N * N * 16
    assert torch.isfinite(loc).all()
    decoded = hcr._forward(model, batch, ps=PS)[1]
    for name in decoded.modalities:
        value = getattr(decoded, name)
        if torch.is_tensor(value) and value.is_floating_point():
            assert torch.isfinite(value).all(), name


@pytest.mark.parametrize("arm", list(SCHEDULES))
def test_hidden_inputs_do_not_leak(arm: str) -> None:
    """+100 on every hidden pixel changes no encoder or decoder output."""
    model = _train_module(SCHEDULES[arm]).model
    batch = _batch()
    noisy = hcr._hidden_noise(batch, 100.0)
    a, b = _enc(model, batch), _enc(model, noisy)
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])
    fa, fb = hcr._forward(model, batch, ps=PS), hcr._forward(model, noisy, ps=PS)
    for name in fa[1].modalities:
        torch.testing.assert_close(getattr(fa[1], name), getattr(fb[1], name))


@pytest.mark.parametrize("arm", list(SCHEDULES))
def test_block_inputs_follow_schedule(arm: str) -> None:
    """A -> B feeds the reshaped CLS residuals; B -> A splits the B output back into the CLS slots.

    The capture tokens enter each A block exactly as the previous A block left them.
    """
    schedule = SCHEDULES[arm]
    model = _train_module(schedule).model
    model.eval()
    enc = model.encoder
    calls: list[tuple[str, torch.Tensor, torch.Tensor]] = []

    def hook(kind):
        def fn(module, args, kwargs, out):
            calls.append((kind, kwargs["x"].detach().clone(), out.detach().clone()))

        return fn

    handles = [b.register_forward_hook(hook("A"), with_kwargs=True) for b in enc.hc_blocks]
    handles += [b.register_forward_hook(hook("B"), with_kwargs=True) for b in enc.blocks]
    _enc(model, _batch())
    for h in handles:
        h.remove()
    assert "".join(k for k, _, _ in calls) == schedule
    num_cls, d = 2, 8
    cls_slots = N * N * num_cls
    last_a_out = None
    for i, (kind, x, out) in enumerate(calls):
        prev_kind, _, prev_out = calls[i - 1] if i else (None, None, None)
        if kind == "B":
            assert x.shape[1:] == (N * N, num_cls * d)
            if prev_kind == "A":
                expected = prev_out[:, -cls_slots:].reshape(x.shape)
                torch.testing.assert_close(x, expected, rtol=0, atol=0)
            else:
                torch.testing.assert_close(x, prev_out, rtol=0, atol=0)
        else:
            if prev_kind == "B":
                num_visible = x.shape[1] - cls_slots
                torch.testing.assert_close(
                    x[:, :num_visible], last_a_out[:, :num_visible], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    x[:, num_visible:],
                    prev_out.reshape(x.shape[0], cls_slots, d),
                    rtol=0,
                    atol=0,
                )
            elif prev_kind == "A":
                torch.testing.assert_close(x, prev_out, rtol=0, atol=0)
            last_a_out = out
        # the split and reshape are exact inverses
        if kind == "B":
            torch.testing.assert_close(
                out.reshape(out.shape[0], cls_slots, d).reshape(out.shape), out
            )


def test_stagewise_schedule_equals_hc_without_cls_norm() -> None:
    """Schedule A^k B^m equals arm HC (k A, m B blocks) with ``hc_cls_norm`` -> identity."""
    hc = _train_module(None).model
    staged = _train_module("A" * hcr.STAGE_A_DEPTH + "B" * hcr.DEPTH).model
    missing, unexpected = staged.load_state_dict(hc.state_dict(), strict=False)
    assert not missing and all(k.startswith("encoder.hc_cls_norm") for k in unexpected)
    hc.encoder.hc_cls_norm = nn.Identity()
    hc.eval()
    staged.eval()
    batch = _batch()
    torch.testing.assert_close(
        _enc(hc, batch)["location_tokens"], _enc(staged, batch)["location_tokens"]
    )


@pytest.mark.parametrize("arm", list(SCHEDULES))
def test_gradients_reach_every_block(arm: str) -> None:
    """The training loss trains every A and B block, the in-projection and the CLS init."""
    train_module = _train_module(SCHEDULES[arm])
    model = train_module.model
    out = _enc(model, _batch())
    out["location_tokens"].square().mean().backward()
    enc = model.encoder
    for kind, blocks in (("A", enc.hc_blocks), ("B", enc.blocks)):
        for i, blk in enumerate(blocks):
            for name, p in blk.named_parameters():
                assert p.grad is not None and p.grad.abs().sum() > 0, f"{kind}{i}.{name}"
    assert enc.hc_in_proj.weight.grad.abs().sum() > 0
    assert enc.hc_cls.grad.abs().sum() > 0


@pytest.mark.parametrize("arm", list(SCHEDULES))
def test_train_batch_runs(arm: str) -> None:
    """A full train_batch logs a finite total loss and finite supervision / student metrics; no recon metrics."""
    train_module = _train_module(SCHEDULES[arm])
    torch.manual_seed(3)
    train_module.train_batch((PS, _batch(), None))
    metrics = train_module.trainer.metrics
    assert "train/ModalityPatchDiscMaskedVec+supervision+student" in metrics, metrics.keys()
    assert not any("recon" in k for k in metrics), metrics.keys()
    for k, v in metrics.items():
        assert torch.isfinite(torch.as_tensor(v)).all(), k


@pytest.mark.parametrize("arm", list(SCHEDULES))
def test_round_trip_and_ft_load(arm: str) -> None:
    """Config dict round trip keeps the schedule; the encoder alone loads strictly."""
    cfg = _model_config(SCHEDULES[arm])
    restored = Config.from_dict(cfg.as_config_dict())
    assert restored.encoder_config.hcls_config.schedule == SCHEDULES[arm]
    a, b = cfg.build(), restored.build()
    b.load_state_dict(a.state_dict(), strict=True)
    enc = Config.from_dict(cfg.as_config_dict()).encoder_config.build()
    enc.load_state_dict(a.encoder.state_dict(), strict=True)
    assert not any("hc_cls_norm" in k for k in a.encoder.state_dict())
    assert len(a.encoder.hc_blocks) == SCHEDULES[arm].count("A")
    assert len(a.encoder.blocks) == SCHEDULES[arm].count("B")


@pytest.mark.parametrize("arm", list(SCHEDULES))
def test_fast_pass_matches_masked_pass(arm: str) -> None:
    """With everything visible and nothing missing, fast_pass gives the same tokens."""
    model = _train_module(SCHEDULES[arm]).model
    model.eval()
    batch = _batch(all_visible=True, no_missing=True)._replace(
        worldcover=None, worldcover_mask=None
    )
    a = _enc(model, batch)
    b = _enc(model, batch, fast_pass=True)
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])


@pytest.mark.parametrize(
    "schedule,depth,stage_a_depth,err",
    [
        ("ABXB", 2, 1, ValueError),
        ("BABA", 2, 2, ValueError),
        ("ABA", 1, 2, ValueError),
        ("ABAB", 2, 3, ValueError),
        ("ABAB", 3, 2, ValueError),
    ],
)
def test_schedule_validation(schedule, depth, stage_a_depth, err) -> None:
    """Bad letters, wrong start / end, A count != stage_a_depth, B count != depth."""
    cfg = _model_config(None)
    cfg.encoder_config.depth = depth
    cfg.encoder_config.hcls_config.stage_a_depth = stage_a_depth
    cfg.encoder_config.hcls_config.schedule = schedule
    with pytest.raises(err):
        cfg.build()


def test_schedule_rejects_local_stage_a() -> None:
    """Only the global stage A is supported with a schedule."""
    hc = HierarchicalClsConfig(
        stage_a_dim=8, stage_a_depth=1, stage_a_num_heads=2, schedule="AB", stage_a_local=True
    )
    with pytest.raises(NotImplementedError):
        hc.validate(
            embedding_size=16,
            position_encoding="rope_3d_mixed",
            attention_pooler_config=hcr._model_config(False).encoder_config.attention_pooler_config,
            use_flash_attn=False,
            num_register_tokens=0,
        )
