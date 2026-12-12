"""Arms HCR4 / HCRL4 / HCRLM4 / HCRLM4d: the HCR family at a native, fixed patch size 4.

Same mini model and batches as ``test_hcr_train.py`` with the encoder's min = max patch
size 4 (native 4x4 patch embedding, no kernel resize) and 4x4 recon heads, on a 16x16 image
(a 4x4 patch grid). HCRLM4 / HCRLM4d also have per-modality recon-decoder weights
(``HcReconConfig.per_modality``; HCRLM4d with a smaller decoder). Checked for every arm:
shapes and a finite loss at T 1/3, no leakage of hidden inputs, the recon loss only over
present captures, recon gradients reach stage A (never stage B / the MIM decoder), a finite
train_batch, config round trip and the strict FT encoder load, fast_pass == masked pass;
for the local arms patch and modality locality; for the per-modality arms that each stage-A
type's and each decoder modality's weights act only on their own rows (and on other rows
only through attention), that the typed decoder with shared weights equals the shared
decoder, that each modality's queries are projected by that modality's weights, gradients
to every type, and the parameter counts.
"""

import copy
from unittest.mock import MagicMock, patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.nn.hc_recon import HC_RECON_KEY, HcReconConfig
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)
from tests.integration.train.train_module import test_hcr_train as hcr

S2, S1, LS, WC = hcr.S2, hcr.S1, hcr.LS, hcr.WC
RECON = hcr.RECON
PS = 4
HW = 16
STAGE_A_DEPTH = hcr.STAGE_A_DEPTH
# arm -> (stage_a_local, stage_a_per_modality, recon_per_modality, recon dim / depth / heads)
ARMS = {
    "HCR4": (False, False, False, 8, 2, 2),
    "HCRL4": (True, False, False, 8, 2, 2),
    "HCRLM4": (True, True, True, 8, 2, 2),
    "HCRLM4d": (True, True, True, 6, 1, 2),
}
LOCAL_ARMS = [a for a, v in ARMS.items() if v[0]]
PERMOD_ARMS = [a for a, v in ARMS.items() if v[2]]


@pytest.fixture(autouse=True)
def _fp32_matmul_highest():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _model_config(arm: str) -> LatentMIMConfig:
    local, sa_pm, rc_pm, dim, depth, heads = ARMS[arm]
    cfg = hcr._model_config(local)
    enc = cfg.encoder_config
    enc.min_patch_size = PS
    enc.max_patch_size = PS
    enc.hcls_config.stage_a_per_modality = sa_pm
    rc = cfg.hc_recon_config
    rc.max_patch_size = PS
    rc.per_modality = rc_pm
    rc.dim, rc.depth, rc.num_heads = dim, depth, heads
    return cfg


def _train_module(arm: str) -> LatentMIMTrainModule:
    torch.manual_seed(0)
    model = _model_config(arm).build()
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


def _batch(**kw):
    return hcr._batch(ps=PS, hw=HW, **kw)


def _enc(model, batch, **kw):
    return model.encoder(batch, patch_size=PS, input_res=10, **kw)


def _count(mod) -> int:
    return sum(p.numel() for p in mod.parameters())


@pytest.mark.parametrize("arm", list(ARMS))
def test_native_ps4_config(arm: str) -> None:
    """Min = max patch size 4 everywhere; the patch kernels and recon heads are 4x4."""
    model = _train_module(arm).model
    enc = model.encoder
    assert enc.min_patch_size == enc.max_patch_size == PS
    for name in RECON:
        assert tuple(model.hc_recon.heads[name].max_patch_size) == (PS, PS)
    for n, p in enc.patch_embeddings.named_parameters():
        if p.dim() == 4:  # conv kernels
            assert tuple(p.shape[-2:]) == (PS, PS), n


@pytest.mark.parametrize("arm", list(ARMS))
@pytest.mark.parametrize("t", [1, 3])
def test_shapes_and_finite_loss(arm: str, t: int) -> None:
    """CLS grid, prediction and presence shapes; a finite positive loss with all metrics."""
    model = _train_module(arm).model
    batch = _batch(t=t)
    out = _enc(model, batch, return_hc_cls=True)
    n = HW // PS
    assert out["hc_cls_tokens"].shape == (3, n, n, 16)
    assert torch.isfinite(out["hc_cls_tokens"]).all()
    preds, present = model.hc_recon(out["hc_cls_tokens"], batch, PS)
    for name in RECON:
        assert preds[name].shape == getattr(batch, name).shape
        assert present[name].shape == (3, n, n, t)
        assert torch.isfinite(preds[name]).all()
    assert not present[S1][..., 0].any()
    loss, metrics = model.hc_recon.loss(preds, batch)
    assert torch.isfinite(loss) and loss > 0
    assert {f"{m}_l1_{p}" for m in RECON for p in ("seen", "held")} <= metrics.keys()
    res = hcr._forward(model, batch, ps=PS)
    assert HC_RECON_KEY in res[4]


@pytest.mark.parametrize("arm", list(ARMS))
def test_hidden_inputs_do_not_leak(arm: str) -> None:
    """+100 on every hidden pixel changes no encoder output, decoder output or reconstruction."""
    model = _train_module(arm).model
    batch = _batch()
    noisy = hcr._hidden_noise(batch, 100.0)
    a = _enc(model, batch, return_hc_cls=True)
    b = _enc(model, noisy, return_hc_cls=True)
    torch.testing.assert_close(a["hc_cls_tokens"], b["hc_cls_tokens"])
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])
    pa, _ = model.hc_recon(a["hc_cls_tokens"], batch, PS)
    pb, _ = model.hc_recon(b["hc_cls_tokens"], noisy, PS)
    for name in RECON:
        torch.testing.assert_close(pa[name], pb[name])
    fa, fb = hcr._forward(model, batch, ps=PS), hcr._forward(model, noisy, ps=PS)
    for name in fa[1].modalities:
        torch.testing.assert_close(getattr(fa[1], name), getattr(fb[1], name))


@pytest.mark.parametrize("arm", list(ARMS))
def test_recon_loss_only_on_present_captures(arm: str) -> None:
    """Garbage in MISSING pixels changes neither the present-capture predictions nor the loss."""
    model = _train_module(arm).model
    batch = _batch()
    changes = {}
    for name in RECON:
        x, m = getattr(batch, name), getattr(batch, f"{name}_mask")
        miss = torch.zeros_like(x, dtype=torch.bool)
        for s, bands in enumerate(hcr.Modality.get(name).bandsets_as_indices()):
            miss[..., bands] = (m[..., s : s + 1] == hcr.MISSING).expand(
                *m.shape[:-1], len(bands)
            )
        changes[name] = torch.where(miss, torch.full_like(x, 1e4), x)
    garbage = batch._replace(**changes)
    a = _enc(model, batch, return_hc_cls=True)
    b = _enc(model, garbage, return_hc_cls=True)
    pa, present = model.hc_recon(a["hc_cls_tokens"], batch, PS)
    pb, _ = model.hc_recon(b["hc_cls_tokens"], garbage, PS)
    for name in RECON:
        keep = present[name].repeat_interleave(PS, 1).repeat_interleave(PS, 2)
        torch.testing.assert_close(pa[name][keep], pb[name][keep])
    la, _ = model.hc_recon.loss(pa, batch)
    lb, _ = model.hc_recon.loss(pb, garbage)
    torch.testing.assert_close(la, lb)


@pytest.mark.parametrize("arm", list(ARMS))
def test_recon_gradients_reach_stage_a_only(arm: str) -> None:
    """The recon loss trains stage A, the patch embeddings and itself, never stage B / decoder."""
    model = _train_module(arm).model
    res = hcr._forward(model, _batch())
    res[4][HC_RECON_KEY][0].backward()
    enc = model.encoder
    for i in range(STAGE_A_DEPTH):
        g = [
            (n, p.grad)
            for n, p in enc.named_parameters()
            if n.startswith(f"hc_blocks.{i}.")
        ]
        assert g and all(x is not None and x.abs().sum() > 0 for _, x in g), (
            i,
            [n for n, x in g if x is None or x.abs().sum() == 0],
        )
    assert enc.hc_cls.grad is not None and enc.hc_cls.grad.abs().sum() > 0
    # per-modality in-projections: the three input modalities (not the unused "other")
    in_proj = [
        p.grad
        for n, p in enc.named_parameters()
        if n.startswith("hc_in_proj") and ".other." not in n
    ]
    assert in_proj and all(x is not None and x.abs().sum() > 0 for x in in_proj)
    pe = [p.grad for n, p in enc.named_parameters() if n.startswith("patch_embeddings")]
    assert any(x is not None and x.abs().sum() > 0 for x in pe)
    for n, p in enc.named_parameters():
        if n.startswith(("blocks.", "hc_cls_norm", "norm")):
            assert p.grad is None or p.grad.abs().sum() == 0, n
    for n, p in model.decoder.named_parameters():
        assert p.grad is None or p.grad.abs().sum() == 0, n
    for n, p in model.hc_recon.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, n


@pytest.mark.parametrize("arm", list(ARMS))
def test_train_batch_runs(arm: str) -> None:
    """A full train_batch logs finite recon, latent and per-modality metrics."""
    train_module = _train_module(arm)
    torch.manual_seed(3)
    train_module.train_batch((PS, _batch(), None))
    metrics = train_module.trainer.metrics
    assert any("hc_recon_loss" in k for k in metrics), metrics.keys()
    assert any("latent_loss" in k for k in metrics), metrics.keys()
    assert any("recon/sentinel1_l1_held" in k for k in metrics), metrics.keys()
    for k, v in metrics.items():
        assert torch.isfinite(torch.as_tensor(v)).all(), k


@pytest.mark.parametrize("arm", list(ARMS))
def test_round_trip_and_ft_load(arm: str) -> None:
    """Config dict round trip (incl. the recon options); the encoder alone loads strictly."""
    cfg = _model_config(arm)
    restored = Config.from_dict(cfg.as_config_dict())
    rc = restored.hc_recon_config
    assert isinstance(rc, HcReconConfig)
    assert (rc.per_modality, rc.dim, rc.depth, rc.max_patch_size) == (
        ARMS[arm][2],
        ARMS[arm][3],
        ARMS[arm][4],
        PS,
    )
    assert restored.encoder_config.max_patch_size == PS
    a, b = cfg.build(), restored.build()
    b.load_state_dict(a.state_dict(), strict=True)
    enc = Config.from_dict(cfg.as_config_dict()).encoder_config.build()
    enc.load_state_dict(a.encoder.state_dict(), strict=True)
    assert not any(k.startswith("hc_recon") for k in a.encoder.state_dict())


@pytest.mark.parametrize("arm", list(ARMS))
def test_fast_pass_matches_masked_pass(arm: str) -> None:
    """With everything visible and nothing missing, fast_pass gives the same tokens."""
    model = _train_module(arm).model
    model.eval()
    batch = _batch(all_visible=True, no_missing=True)._replace(
        worldcover=None, worldcover_mask=None
    )
    a = _enc(model, batch)
    b = _enc(model, batch, fast_pass=True)
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])


def test_cls_locality() -> None:
    """Local arms: changing one patch's visible S2 pixels changes that patch's CLS only.

    Under global stage A (HCR4) other patches change too.
    """
    for arm in ARMS:
        model = _train_module(arm).model
        batch = _batch(all_visible=True)
        x = batch.sentinel2_l2a.clone()
        x[0, :PS, :PS] += 5.0
        a = _enc(model, batch, return_hc_cls=True)
        b = _enc(model, batch._replace(sentinel2_l2a=x), return_hc_cls=True)
        diff = (a["hc_cls_tokens"] - b["hc_cls_tokens"]).abs().amax(-1) > 1e-6
        assert diff[0, 0, 0], arm
        diff[0, 0, 0] = False
        assert diff.any() != (arm in LOCAL_ARMS), arm


def _record_block0(enc, batch) -> dict:
    """Stage-A block 0's input / output rows in the packed ``[G, S]`` layout, and slot types.

    Typed stage A (``forward_sorted``): types from the layout. Untyped local stage A: the
    block's ``x`` in / out with the CLS slots last (type ``-1`` elsewhere).
    """
    blk = enc.hc_blocks[0]
    rec: dict = {}
    if hasattr(blk, "forward_sorted"):
        orig = blk.forward_sorted

        def wrapped(xs, layout, attn_mask, rope_positions):
            out = orig(xs, layout, attn_mask, rope_positions)
            rec["in"] = layout.to_layout(xs.detach().clone())
            rec["out"] = layout.to_layout(out.detach().clone())
            types = torch.repeat_interleave(
                torch.arange(len(layout.counts)), torch.tensor(layout.counts)
            )
            rec["types"] = layout.to_layout(types)
            return out

        blk.forward_sorted = wrapped
        try:
            enc(batch, patch_size=PS, input_res=10)
        finally:
            del blk.forward_sorted
        return rec

    def pre(mod, args, kwargs):
        rec["in"] = kwargs["x"].detach().clone()

    def post(mod, args, kwargs, out):
        rec["out"] = out.detach().clone()

    h1 = blk.register_forward_pre_hook(pre, with_kwargs=True)
    h2 = blk.register_forward_hook(post, with_kwargs=True)
    try:
        enc(batch, patch_size=PS, input_res=10)
    finally:
        h1.remove()
        h2.remove()
    return rec


@pytest.mark.parametrize("arm", LOCAL_ARMS)
def test_tokens_see_only_their_modality(arm: str) -> None:
    """Stage-A block 0: perturbing S1 inputs changes only S1 token rows and CLS rows."""
    model = _train_module(arm).model
    batch = _batch(all_visible=True)
    a = _record_block0(model.encoder, batch)
    b = _record_block0(
        model.encoder, batch._replace(sentinel1=batch.sentinel1 + 3.0)
    )
    in_changed = (a["in"] - b["in"]).abs().amax(-1) > 1e-6
    out_changed = (a["out"] - b["out"]).abs().amax(-1) > 1e-6
    if "types" in a:
        is_cls = a["types"] == len(RECON)
    else:
        is_cls = torch.zeros(in_changed.shape[1], dtype=torch.bool)
        is_cls[-2:] = True
        is_cls = is_cls[None].expand_as(in_changed)
    assert in_changed.any() and not (in_changed & is_cls).any()
    assert (out_changed & is_cls).any()
    assert not (out_changed & ~in_changed & ~is_cls).any()


@pytest.mark.parametrize("arm", [a for a, v in ARMS.items() if v[1]])
@pytest.mark.parametrize(
    "type_index,param",
    [(1, "attn.v.weight"), (1, "mlp.fc2.weight"), (3, "mlp.fc1.weight")],
)
def test_stage_a_type_weights_act_on_their_tokens_only(
    arm: str, type_index: int, param: str
) -> None:
    """Perturbing one stage-A type's weights in block 0 changes only the rows that type reaches."""
    model = _train_module(arm).model
    enc = model.encoder
    batch = _batch(all_visible=True)
    enc_b = copy.deepcopy(enc)
    w = enc_b.hc_blocks[0].types[type_index].get_parameter(param)
    with torch.no_grad():
        w.add_(torch.randn_like(w))
    ra, rb = _record_block0(enc, batch), _record_block0(enc_b, batch)
    changed = (ra["out"] - rb["out"]).abs().amax(-1) > 1e-6
    types = ra["types"]
    assert changed.any()
    if param == "attn.v.weight":
        allowed = (types == type_index) | (types == 3)
    else:
        allowed = types == type_index
    assert not (changed & ~allowed).any()
    assert changed[types == type_index].any()


# ---- per-modality recon decoder (HCRLM4 / HCRLM4d) ----


def _recon_inputs(arm: str, seed: int = 1):
    model = _train_module(arm).model
    batch = _batch(seed=seed)
    cls = _enc(model, batch, return_hc_cls=True)["hc_cls_tokens"].detach()
    return model, batch, cls


def _present_px(present: dict, name: str) -> torch.Tensor:
    return present[name].repeat_interleave(PS, 1).repeat_interleave(PS, 2)


@pytest.mark.parametrize("arm", PERMOD_ARMS)
def test_typed_decoder_with_shared_weights_equals_shared_decoder(arm: str) -> None:
    """Every modality holding one shared block's weights == the shared-weight decoder.

    Compared on the present captures (absent ones are padding in the typed decoder).
    """
    model, batch, cls = _recon_inputs(arm)
    typed = model.hc_recon
    shared_cfg = copy.deepcopy(_model_config(arm).hc_recon_config)
    shared_cfg.per_modality = False
    torch.manual_seed(7)
    shared = shared_cfg.build()
    # shared -> typed: non-block params as is; each block's weights into every type
    typed_sd = typed.state_dict()
    new_sd = {k: v for k, v in shared.state_dict().items() if not k.startswith("blocks.")}
    for i, blk in enumerate(shared.blocks):
        d = blk.proj.weight.shape[0]
        qw, kw, vw = blk.qkv.weight.split(d)
        qb, kb, vb = blk.qkv.bias.split(d)
        own = {
            "norm1.weight": blk.norm1.weight,
            "norm1.bias": blk.norm1.bias,
            "attn.q.weight": qw,
            "attn.q.bias": qb,
            "attn.k.weight": kw,
            "attn.k.bias": kb,
            "attn.v.weight": vw,
            "attn.v.bias": vb,
            "attn.proj.weight": blk.proj.weight,
            "attn.proj.bias": blk.proj.bias,
            "norm2.weight": blk.norm2.weight,
            "norm2.bias": blk.norm2.bias,
            "mlp.fc1.weight": blk.mlp[0].weight,
            "mlp.fc1.bias": blk.mlp[0].bias,
            "mlp.fc2.weight": blk.mlp[2].weight,
            "mlp.fc2.bias": blk.mlp[2].bias,
        }
        for t in range(len(RECON)):
            for k, v in own.items():
                new_sd[f"blocks.{i}.types.{t}.{k}"] = v
    assert set(new_sd) == set(typed_sd), set(new_sd) ^ set(typed_sd)
    typed.load_state_dict(new_sd, strict=True)
    pa, present = typed(cls, batch, PS)
    pb, _ = shared(cls, batch, PS)
    for name in RECON:
        keep = _present_px(present, name)
        assert keep.any()
        torch.testing.assert_close(pa[name][keep], pb[name][keep])


@pytest.mark.parametrize("arm", PERMOD_ARMS)
def test_decoder_queries_use_their_modality_weights(arm: str) -> None:
    """Each modality's q projection in each decoder block sees exactly its present captures."""
    model, batch, cls = _recon_inputs(arm)
    seen: dict = {}
    hooks = []
    for i, blk in enumerate(model.hc_recon.blocks):
        for t in range(len(RECON)):

            def hook(mod, args, out, key=(i, t)):
                seen[key] = seen.get(key, 0) + args[0].shape[0]

            hooks.append(blk.types[t].attn.q.register_forward_hook(hook))
    try:
        _, present = model.hc_recon(cls, batch, PS)
    finally:
        for h in hooks:
            h.remove()
    for i in range(len(model.hc_recon.blocks)):
        for t, name in enumerate(RECON):
            assert seen.get((i, t), 0) == int(present[name].sum()), (i, name)


@pytest.mark.parametrize("arm", PERMOD_ARMS)
@pytest.mark.parametrize(
    "param,through_attention",
    [
        ("norm1.weight", True),
        ("attn.k.weight", True),
        ("attn.v.weight", True),
        ("attn.q.weight", False),
        ("attn.proj.weight", False),
        ("norm2.weight", False),
        ("mlp.fc1.weight", False),
        ("mlp.fc2.weight", False),
    ],
)
def test_decoder_modality_weights_act_on_their_queries_only(
    arm: str, param: str, through_attention: bool
) -> None:
    """Perturbing S1's weights in the last decoder block (one block: no later mixing).

    S1's own outputs always change. Its q / out-proj / norm2 / MLP touch only S1 queries;
    its norm1 / k / v reach other modalities' queries only through attention, i.e. only
    at cells where an S1 capture is present. S2 / Landsat outputs at cells without an S1
    capture never change.
    """
    model, batch, cls = _recon_inputs(arm)
    rec = model.hc_recon
    rec_b = copy.deepcopy(rec)
    w = rec_b.blocks[-1].types[RECON.index(S1)].get_parameter(param)
    with torch.no_grad():
        w.add_(torch.randn_like(w))
    pa, present = rec(cls, batch, PS)
    pb, _ = rec_b(cls, batch, PS)
    s1_cell = present[S1].any(-1)  # [B, n, n]
    s1_px = s1_cell.repeat_interleave(PS, 1).repeat_interleave(PS, 2)
    keep_s1 = _present_px(present, S1)
    assert (pa[S1][keep_s1] - pb[S1][keep_s1]).abs().max() > 1e-6
    for name in (S2, LS):
        keep = _present_px(present, name)
        diff = (pa[name] - pb[name]).abs().amax(-1) > 1e-6  # [B, H, W, T]
        diff = diff & keep
        assert not (diff & ~s1_px[..., None]).any(), name
        if through_attention:
            assert diff.any(), name
        else:
            assert not diff.any(), name


@pytest.mark.parametrize("arm", PERMOD_ARMS)
def test_gradients_reach_every_type(arm: str) -> None:
    """A train_batch reaches every stage-A type, every in-projection and every decoder modality."""
    train_module = _train_module(arm)
    model = train_module.model
    torch.manual_seed(3)
    train_module.train_batch((PS, _batch(), None))
    enc = model.encoder
    for i in range(STAGE_A_DEPTH):
        for t in range(len(RECON) + 1):
            g = list(enc.hc_blocks[i].types[t].named_parameters())
            bad = [n for n, p in g if p.grad is None or p.grad.abs().sum() == 0]
            assert g and not bad, (i, t, bad)
    for name in RECON:
        w = enc.hc_in_proj[name].weight
        assert w.grad is not None and w.grad.abs().sum() > 0, name
    for i, blk in enumerate(model.hc_recon.blocks):
        for t in range(len(RECON)):
            g = list(blk.types[t].named_parameters())
            bad = [n for n, p in g if p.grad is None or p.grad.abs().sum() == 0]
            assert g and not bad, (i, t, bad)


@pytest.mark.parametrize("arm", PERMOD_ARMS)
def test_decoder_param_count(arm: str) -> None:
    """Typed decoder blocks hold exactly one shared block's parameters per modality."""
    rc = _model_config(arm).hc_recon_config
    typed = rc.build()
    shared_cfg = copy.deepcopy(rc)
    shared_cfg.per_modality = False
    shared = shared_cfg.build()
    for tb, sb in zip(typed.blocks, shared.blocks, strict=True):
        assert _count(tb) == len(RECON) * _count(sb)
    rest = _count(typed) - _count(typed.blocks)
    assert rest == _count(shared) - _count(shared.blocks)
