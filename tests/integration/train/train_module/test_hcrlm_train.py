"""Arm HCRLM: arm HCRL with separate stage-A weights per modality (and for the CLS tokens).

Same mini model and batches as ``test_hcr_train.py`` (local stage A) with
``stage_a_per_modality``. Checked: ``TypedBlock`` equals a plain ``Block`` when every type
holds the same weights; shapes / finite loss at patch sizes 1/2/4/8 and T 1/3; no leakage
of hidden inputs; patch and modality locality as in HCRL; each type's weights act only on
its own tokens; gradients reach every type's weights and every per-modality in-projection;
a finite train_batch; checkpoint round trip, the FT encoder-only load and the parameter
count; a visible modality without stage-A weights is an error; fast_pass == masked pass.
"""

import copy
from unittest.mock import MagicMock, patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.nn.attention import Block
from olmoearth_pretrain.nn.hc_recon import HC_RECON_KEY
from olmoearth_pretrain.nn.hc_typed import TypedBlock, TypeRouting
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)
from tests.integration.train.train_module import test_hcr_train as hcr

S2, S1, LS, WC = hcr.S2, hcr.S1, hcr.LS, hcr.WC
PS = hcr.PS
STAGE_A_DEPTH = hcr.STAGE_A_DEPTH
TYPES = [S2, S1, LS]  # then CLS


@pytest.fixture(autouse=True)
def _fp32_matmul_highest():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _model_config(type_modalities: list[str] | None = None) -> LatentMIMConfig:
    cfg = hcr._model_config(True)
    hc = cfg.encoder_config.hcls_config
    hc.stage_a_per_modality = True
    hc.stage_a_type_modalities = type_modalities
    return cfg


def _train_module(type_modalities: list[str] | None = None) -> LatentMIMTrainModule:
    torch.manual_seed(0)
    model = _model_config(type_modalities).build()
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
        hc_recon_loss_weight=1.0,
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    train_module.on_attach = MagicMock(return_value=None)  # type: ignore
    train_module._attach_trainer(hcr._Trainer())
    return train_module


def _block0_io(enc, batch_a, batch_b):
    """Inputs / outputs of stage-A block 0 for two batches, plus the CLS slot flags."""
    store: dict = {}

    def pre(mod, args, kwargs):
        store.setdefault("in", []).append(kwargs["x"].detach().clone())

    def post(mod, args, kwargs, out):
        store.setdefault("out", []).append(out.detach().clone())

    h1 = enc.hc_blocks[0].register_forward_pre_hook(pre, with_kwargs=True)
    h2 = enc.hc_blocks[0].register_forward_hook(post, with_kwargs=True)
    enc(batch_a, patch_size=PS, input_res=10)
    enc(batch_b, patch_size=PS, input_res=10)
    h1.remove()
    h2.remove()
    seq = store["in"][0].shape[1]
    is_cls = torch.zeros(seq, dtype=torch.bool)
    is_cls[-2:] = True
    return store, is_cls


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("pe", ["rope_3d_mixed", "rope"])
def test_typed_block_equals_block_with_shared_weights(pe: str, last: bool) -> None:
    """All types holding one Block's weights == that Block (routing, RoPE, mask).

    ``last``: the CLS rows (the last 2 slots, all of the CLS type) match the Block's and
    the other rows pass through unchanged.
    """
    torch.manual_seed(0)
    kw = dict(
        dim=16,
        num_heads=2,
        mlp_ratio=2.0,
        qkv_bias=True,
        norm_layer=torch.nn.LayerNorm,
        position_encoding=pe,
    )
    ref = Block(**kw)
    typed = TypedBlock(3, last=last, **kw)
    for blk in typed.types:
        sd = {k: v for k, v in ref.state_dict().items() if "rope_mixed_freqs" not in k}
        own = blk.state_dict().keys()
        blk.load_state_dict({k: v for k, v in sd.items() if k in own}, strict=True)
    if typed.rope_mixed_freqs is not None:
        typed.rope_mixed_freqs.data.copy_(ref.attn.rope_mixed_freqs.data)
    b, s = 4, 7
    x = torch.randn(b, s, 16)
    pos = torch.randn(b, s, 3 if "3d" in pe else 2) * 5
    mask = torch.rand(b, 1, s, s) < 0.7
    mask |= torch.eye(s, dtype=torch.bool)[None, None]
    types = torch.randint(0, 3, (b, s))
    types[:, -2:] = 2  # CLS type in the CLS slots
    out = typed(
        x,
        TypeRouting(types.flatten(), 3),
        attn_mask=mask,
        rope_positions=pos,
        num_cls=2,
    )
    expect = ref(x, attn_mask=mask, rope_positions=pos)
    if last:
        torch.testing.assert_close(out[:, -2:], expect[:, -2:])
        torch.testing.assert_close(out[:, :-2], x[:, :-2])
    else:
        torch.testing.assert_close(out, expect)


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
@pytest.mark.parametrize("t", [1, 3])
def test_shapes_and_finite_loss(ps: int, t: int) -> None:
    """CLS grid / reconstruction shapes and a finite loss through the full forward."""
    model = _train_module().model
    batch = hcr._batch(ps=ps, hw=16, t=t)
    out = model.encoder(batch, patch_size=ps, input_res=10, return_hc_cls=True)
    n = 16 // ps
    assert out["hc_cls_tokens"].shape == (3, n, n, 16)
    assert torch.isfinite(out["hc_cls_tokens"]).all()
    preds, _ = model.hc_recon(out["hc_cls_tokens"], batch, ps)
    loss, _ = model.hc_recon.loss(preds, batch)
    assert torch.isfinite(loss) and loss > 0
    res = hcr._forward(model, batch, ps=ps)
    assert HC_RECON_KEY in res[4]


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
def test_hidden_inputs_do_not_leak(ps: int) -> None:
    """+100 on every hidden pixel changes no encoder output or reconstruction."""
    model = _train_module().model
    batch = hcr._batch(ps=ps, hw=16)
    noisy = hcr._hidden_noise(batch, 100.0)
    a = model.encoder(batch, patch_size=ps, input_res=10, return_hc_cls=True)
    b = model.encoder(noisy, patch_size=ps, input_res=10, return_hc_cls=True)
    torch.testing.assert_close(a["hc_cls_tokens"], b["hc_cls_tokens"])
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])
    pa, _ = model.hc_recon(a["hc_cls_tokens"], batch, ps)
    pb, _ = model.hc_recon(b["hc_cls_tokens"], noisy, ps)
    for name in hcr.RECON:
        torch.testing.assert_close(pa[name], pb[name])
    fa, fb = hcr._forward(model, batch, ps=ps), hcr._forward(model, noisy, ps=ps)
    for name in fa[1].modalities:
        torch.testing.assert_close(getattr(fa[1], name), getattr(fb[1], name))


def test_cls_sees_only_its_patch() -> None:
    """Changing visible S2 pixels of one patch changes that patch's CLS only."""
    model = _train_module().model
    batch = hcr._batch(all_visible=True)
    x = batch.sentinel2_l2a.clone()
    x[0, :PS, :PS] += 5.0
    a = model.encoder(batch, patch_size=PS, input_res=10, return_hc_cls=True)
    b = model.encoder(
        batch._replace(sentinel2_l2a=x), patch_size=PS, input_res=10, return_hc_cls=True
    )
    diff = (a["hc_cls_tokens"] - b["hc_cls_tokens"]).abs().amax(-1) > 1e-6
    assert diff[0, 0, 0]
    diff[0, 0, 0] = False
    assert not diff.any()


def test_tokens_see_only_their_modality() -> None:
    """Block 0: perturbing S1 inputs changes only S1 token rows and CLS rows."""
    model = _train_module().model
    batch = hcr._batch(all_visible=True)
    store, is_cls = _block0_io(
        model.encoder, batch, batch._replace(sentinel1=batch.sentinel1 + 3.0)
    )
    in_changed = (store["in"][0] - store["in"][1]).abs().amax(-1) > 1e-6
    out_changed = (store["out"][0] - store["out"][1]).abs().amax(-1) > 1e-6
    assert in_changed.any() and not (in_changed & is_cls[None]).any()
    assert (out_changed & is_cls[None]).any()
    assert not (out_changed & ~in_changed & ~is_cls[None]).any()


@pytest.mark.parametrize(
    "type_index,param",
    [(1, "attn.v.weight"), (1, "mlp.fc2.weight"), (3, "mlp.fc1.weight")],
)
def test_type_weights_act_on_their_tokens_only(type_index: int, param: str) -> None:
    """Perturbing one type's weights in block 0 changes only the rows that type reaches.

    S1's value projection reaches S1 rows and (through attention) CLS rows; S1's MLP only
    S1 rows; the CLS type's MLP only CLS rows. S2 / Landsat rows never change.
    """
    model = _train_module().model
    enc = model.encoder
    batch = hcr._batch(all_visible=True)
    enc_b = copy.deepcopy(enc)
    w = enc_b.hc_blocks[0].types[type_index].get_parameter(param)
    with torch.no_grad():
        w.add_(torch.randn_like(w))
    store_a: dict = {}
    store_b: dict = {}
    for e, st in ((enc, store_a), (enc_b, store_b)):

        def post(mod, args, kwargs, out, st=st):
            st["out"] = out.detach().clone()

        def pre(mod, args, kwargs, st=st):
            st["routing"] = kwargs["routing"]

        h1 = e.hc_blocks[0].register_forward_hook(post, with_kwargs=True)
        h2 = e.hc_blocks[0].register_forward_pre_hook(pre, with_kwargs=True)
        e(batch, patch_size=PS, input_res=10)
        h1.remove()
        h2.remove()
    changed = ((store_a["out"] - store_b["out"]).abs().amax(-1) > 1e-6).flatten()
    routing = store_a["routing"]
    types = torch.empty_like(routing.perm)
    types[routing.perm] = torch.repeat_interleave(
        torch.arange(len(routing.counts)), torch.tensor(routing.counts)
    )
    assert changed.any()
    if param == "attn.v.weight":
        allowed = (types == type_index) | (types == 3)
    else:
        allowed = types == type_index
    assert not (changed & ~allowed).any()
    assert changed[types == type_index].any()


def test_gradients_reach_every_type_and_in_proj() -> None:
    """A train_batch, and the recon loss alone, reach every type's weights in every block."""
    for which in ("train_batch", "recon"):
        train_module = _train_module()
        model = train_module.model
        batch = hcr._batch()
        if which == "recon":
            hcr._forward(model, batch)[4][HC_RECON_KEY][0].backward()
        else:
            torch.manual_seed(3)
            train_module.train_batch((PS, batch, None))
        enc = model.encoder
        for i in range(STAGE_A_DEPTH):
            for t in range(len(TYPES) + 1):
                g = list(enc.hc_blocks[i].types[t].named_parameters())
                bad = [n for n, p in g if p.grad is None or p.grad.abs().sum() == 0]
                assert g and not bad, (which, i, t, bad)
            rf = enc.hc_blocks[i].rope_mixed_freqs
            assert rf is not None and rf.grad is not None and rf.grad.abs().sum() > 0
        for name in TYPES:
            w = enc.hc_in_proj[name].weight
            assert w.grad is not None and w.grad.abs().sum() > 0, (which, name)


def test_train_batch_runs() -> None:
    """A full train_batch logs finite metrics."""
    train_module = _train_module()
    torch.manual_seed(3)
    train_module.train_batch((PS, hcr._batch(), None))
    metrics = train_module.trainer.metrics
    assert any("hc_recon_loss" in k for k in metrics)
    for k, v in metrics.items():
        assert torch.isfinite(torch.as_tensor(v)).all(), k


def test_round_trip_ft_load_and_param_count() -> None:
    """Config round trip, strict FT encoder load, one shared RoPE table, parameter count."""
    cfg = _model_config()
    restored = Config.from_dict(cfg.as_config_dict())
    assert restored.encoder_config.hcls_config.stage_a_per_modality
    a, b = cfg.build(), restored.build()
    b.load_state_dict(a.state_dict(), strict=True)
    enc = Config.from_dict(cfg.as_config_dict()).encoder_config.build()
    enc.load_state_dict(a.encoder.state_dict(), strict=True)
    sd = a.encoder.state_dict()
    assert not any("types" in k and "rope_mixed_freqs" in k for k in sd)
    assert "hc_type_of_modality" not in sd
    plain = hcr._model_config(True).build().encoder

    def count(mod):
        return sum(p.numel() for p in mod.parameters())

    n_types = len(TYPES) + 1
    pb = plain.hc_blocks[0]
    rope = pb.attn.rope_mixed_freqs.numel()
    per_block = count(pb)
    typed_block = n_types * per_block - (n_types - 1) * rope
    for i in range(STAGE_A_DEPTH - 1):
        assert count(a.encoder.hc_blocks[i]) == typed_block
    # last block: the modality types keep norm1 / k / v only
    dead = count(pb.attn.q) + count(pb.attn.proj) + count(pb.norm2) + count(pb.mlp)
    assert count(a.encoder.hc_blocks[-1]) == typed_block - len(TYPES) * dead
    in_proj = count(plain.hc_in_proj)
    assert count(a.encoder.hc_in_proj) == (len(TYPES) + 1) * in_proj
    assert count(a.encoder.blocks) == count(plain.blocks)


def test_visible_untyped_modality_raises() -> None:
    """A visible modality without its own stage-A weights is an error."""
    model = _train_module(type_modalities=[S2, S1]).model
    batch = hcr._batch(all_visible=True)
    with pytest.raises(ValueError, match="no stage-A weights"):
        model.encoder(batch, patch_size=PS, input_res=10)


def test_fast_pass_matches_masked_pass() -> None:
    """With everything visible and nothing missing, fast_pass gives the same tokens."""
    model = _train_module().model
    model.eval()
    batch = hcr._batch(all_visible=True, no_missing=True)._replace(
        worldcover=None, worldcover_mask=None
    )
    a = model.encoder(batch, patch_size=PS, input_res=10)
    b = model.encoder(batch, patch_size=PS, input_res=10, fast_pass=True)
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])
