"""Arms HCR / HCRL: the HC encoder with the per-patch capture reconstructor (and local stage A).

Mini model as in ``test_hcls_train.py`` with Sentinel-1 and Landsat added and an
``HcReconConfig``. Checked for both stage-A modes (global = HCR, local = HCRL): shapes at
patch sizes 1/2/4/8 and T 1/3, no leakage of hidden inputs into the encoder outputs, the
decoder or the reconstructions, the loss only over present captures, gradient routing
(recon -> stage A and patch embeddings, never stage B), a finite train_batch, checkpoint
round trip and the FT load without the reconstructor; for HCRL also patch locality,
per-modality token isolation in stage A and fast_pass == masked pass.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    HierarchicalClsConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.hc_recon import HC_RECON_KEY, HcReconConfig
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

S2, S1, LS, WC, LATLON = (
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
    Modality.WORLDCOVER.name,
    Modality.LATLON.name,
)
MODALITIES = [S2, S1, LS, WC, LATLON]
RECON = [S2, S1, LS]
WC_VALUES = [0.1, 0.2, 0.3]
DEPTH = 3
STAGE_A_DEPTH = 2
PS = 2
HW = 8
ONLINE = MaskValue.ONLINE_ENCODER.value
DECODER = MaskValue.DECODER.value
MISSING = MaskValue.MISSING.value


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


def _model_config(local: bool) -> LatentMIMConfig:
    common = dict(
        supported_modality_names=MODALITIES,
        num_heads=2,
        mlp_ratio=1.0,
        max_sequence_length=12,
        drop_path=0.0,
    )
    return LatentMIMConfig(
        encoder_config=EncoderConfig(
            embedding_size=16,
            depth=DEPTH,
            max_patch_size=8,
            min_patch_size=1,
            position_encoding="rope_3d_mixed",
            rope_temporal_coordinate_scale=1 / 30,
            attention_pooler_config=AttentionPoolerConfig(
                pooler_dim=16, mean_pool=True, student_dims=[8, 4]
            ),
            hcls_config=HierarchicalClsConfig(
                stage_a_dim=8,
                stage_a_depth=STAGE_A_DEPTH,
                stage_a_num_heads=2,
                num_cls=2,
                stage_a_local=local,
            ),
            **common,
        ),
        decoder_config=PredictorConfig(
            encoder_embedding_size=16,
            decoder_embedding_size=16,
            depth=1,
            use_attention_pooler=True,
            pooler_dim=16,
            position_encoding="rope",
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
            }
        ),
        location_token_distillation_head_config=LocationTokenDistillationHeadConfig(
            back_projection_hidden=8, gram_max_tokens=10_000
        ),
        projection_only_target=True,
        hc_recon_config=HcReconConfig(
            cls_dim=16, z_dim=16, dim=8, depth=2, num_heads=2, mlp_ratio=2.0
        ),
    )


def _train_module(local: bool) -> LatentMIMTrainModule:
    torch.manual_seed(0)
    model = _model_config(local).build()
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
        token_exit_cfg={m: 0 for m in MODALITIES},
        pixel_targets=True,
        ema_decay=(1.0, 1.0),
        hc_recon_loss_weight=1.0,
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    train_module.on_attach = MagicMock(return_value=None)  # type: ignore
    train_module._attach_trainer(_Trainer())
    return train_module


def _cell_mask(g, b, n, t, s, fill=None):
    if fill is not None:
        return torch.full((b, n, n, t, s), fill)
    return torch.where(torch.rand(b, n, n, t, s, generator=g) < 0.5, ONLINE, DECODER)


def _batch(
    b: int = 3,
    t: int = 3,
    seed: int = 1,
    ps: int = PS,
    hw: int = HW,
    all_visible: bool = False,
    no_missing: bool = False,
) -> MaskedOlmoEarthSample:
    """Patch-consistent random masks for S2 / S1 / Landsat.

    S1 is missing at timestep 0 of every sample and Landsat at the last timestep; sample
    0 has its first patch row hidden in every modality.
    """
    g = torch.Generator().manual_seed(seed)
    n = hw // ps
    fill = ONLINE if all_visible else None
    out: dict = {}
    for name in RECON:
        spec = Modality.get(name)
        nb, ns = spec.num_bands, len(spec.band_sets)
        cm = _cell_mask(g, b, n, t, ns, fill)
        if not all_visible:
            cm[0, 0] = DECODER
        if name == S1 and not no_missing:
            cm[:, :, :, 0] = MISSING
        if name == LS and t > 1 and not no_missing:
            cm[:, :, :, -1] = MISSING
        out[name] = torch.randn(b, hw, hw, t, nb, generator=g)
        out[f"{name}_mask"] = (
            cm.repeat_interleave(ps, 1).repeat_interleave(ps, 2).float()
        )
    decode = torch.full((b, hw, hw, 1, 1), DECODER, dtype=torch.float32)
    days = torch.randint(1, 25, (b, t, 1), generator=g)
    months = torch.randint(0, 12, (b, t, 1), generator=g)
    return MaskedOlmoEarthSample(
        timestamps=torch.cat([days, months, torch.full((b, t, 1), 2021)], -1),
        worldcover=torch.tensor(WC_VALUES)[
            torch.randint(0, 3, (b, hw, hw, 1, 1), generator=g)
        ],
        worldcover_mask=decode,
        latlon=torch.randn(b, 2, generator=g),
        latlon_mask=torch.full((b, 1), ONLINE, dtype=torch.float32),
        **out,
    )


def _hidden_noise(batch: MaskedOlmoEarthSample, value: float) -> MaskedOlmoEarthSample:
    """Add ``value`` to every band of every pixel the online encoder does not see."""
    changes = {}
    for name in RECON:
        x, m = getattr(batch, name), getattr(batch, f"{name}_mask")
        noise = torch.zeros_like(x)
        for s, bands in enumerate(Modality.get(name).bandsets_as_indices()):
            noise[..., bands] = value * (m[..., s : s + 1] != ONLINE)
        changes[name] = x + noise
    return batch._replace(**changes)


def _forward(model, batch, ps=PS, seed=5):
    torch.manual_seed(seed)  # pixel-target draw
    return model.forward(batch, patch_size=ps)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("ps", [1, 2, 4, 8])
@pytest.mark.parametrize("t", [1, 3])
def test_shapes_and_finite_loss(local: bool, ps: int, t: int) -> None:
    """CLS grid, prediction and presence shapes; a finite positive loss with all metrics."""
    model = _train_module(local).model
    batch = _batch(ps=ps, hw=16, t=t)
    out = model.encoder(batch, patch_size=ps, input_res=10, return_hc_cls=True)
    n = 16 // ps
    assert out["hc_cls_tokens"].shape == (3, n, n, 16)
    preds, present = model.hc_recon(out["hc_cls_tokens"], batch, ps)
    for name in RECON:
        assert preds[name].shape == getattr(batch, name).shape
        assert present[name].shape == (3, n, n, t)
    assert not present[S1][..., 0].any()  # missing everywhere at t=0
    loss, metrics = model.hc_recon.loss(preds, batch)
    assert torch.isfinite(loss) and loss > 0
    assert {f"{m}_l1_{p}" for m in RECON for p in ("seen", "held")} <= metrics.keys()
    res = _forward(model, batch, ps=ps)
    assert HC_RECON_KEY in res[4]


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("ps", [1, 2, 4, 8])
def test_hidden_inputs_do_not_leak(local: bool, ps: int) -> None:
    """+100 on every hidden pixel changes no encoder output or reconstruction.

    Covers location tokens, per-token outputs, the CLS grid, the decoder and the
    reconstructions; only the recon loss may change (through its targets).
    """
    model = _train_module(local).model
    batch = _batch(ps=ps, hw=16)
    noisy = _hidden_noise(batch, 100.0)
    a = model.encoder(batch, patch_size=ps, input_res=10, return_hc_cls=True)
    b = model.encoder(noisy, patch_size=ps, input_res=10, return_hc_cls=True)
    torch.testing.assert_close(a["hc_cls_tokens"], b["hc_cls_tokens"])
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])
    for name in RECON:
        torch.testing.assert_close(
            getattr(a["tokens_and_masks"], name), getattr(b["tokens_and_masks"], name)
        )
    pa, _ = model.hc_recon(a["hc_cls_tokens"], batch, ps)
    pb, _ = model.hc_recon(b["hc_cls_tokens"], noisy, ps)
    for name in RECON:
        torch.testing.assert_close(pa[name], pb[name])
    fa, fb = _forward(model, batch, ps=ps), _forward(model, noisy, ps=ps)
    for name in fa[1].modalities:
        torch.testing.assert_close(getattr(fa[1], name), getattr(fb[1], name))


@pytest.mark.parametrize("local", [False, True])
def test_loss_ignores_missing_pixels(local: bool) -> None:
    """Garbage in MISSING pixels changes neither the predictions nor the loss."""
    model = _train_module(local).model
    batch = _batch()
    changes = {}
    for name in RECON:
        x, m = getattr(batch, name), getattr(batch, f"{name}_mask")
        miss = torch.zeros_like(x, dtype=torch.bool)
        for s, bands in enumerate(Modality.get(name).bandsets_as_indices()):
            miss[..., bands] = (m[..., s : s + 1] == MISSING).expand(
                *m.shape[:-1], len(bands)
            )
        changes[name] = torch.where(miss, torch.full_like(x, 1e4), x)
    garbage = batch._replace(**changes)
    a = model.encoder(batch, patch_size=PS, input_res=10, return_hc_cls=True)
    b = model.encoder(garbage, patch_size=PS, input_res=10, return_hc_cls=True)
    la, _ = model.hc_recon.loss(model.hc_recon(a["hc_cls_tokens"], batch, PS)[0], batch)
    lb, _ = model.hc_recon.loss(
        model.hc_recon(b["hc_cls_tokens"], garbage, PS)[0], garbage
    )
    torch.testing.assert_close(la, lb)


@pytest.mark.parametrize("local", [False, True])
def test_recon_gradients_reach_stage_a_only(local: bool) -> None:
    """The recon loss trains stage A, the patch embeddings and itself, never stage B / decoder."""
    model = _train_module(local).model
    batch = _batch()
    res = _forward(model, batch)
    loss, _ = res[4][HC_RECON_KEY]
    loss.backward()
    enc = model.encoder
    for i in range(STAGE_A_DEPTH):
        g = [
            p.grad for n, p in enc.named_parameters() if n.startswith(f"hc_blocks.{i}.")
        ]
        assert g and all(x is not None and x.abs().sum() > 0 for x in g), i
    for p in (enc.hc_cls, enc.hc_in_proj.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0
    pe = [p.grad for n, p in enc.named_parameters() if n.startswith("patch_embeddings")]
    assert any(x is not None and x.abs().sum() > 0 for x in pe)
    for n, p in enc.named_parameters():
        if (
            n.startswith("blocks.")
            or n.startswith("hc_cls_norm")
            or n.startswith("norm")
        ):
            assert p.grad is None or p.grad.abs().sum() == 0, n
    for n, p in model.decoder.named_parameters():
        assert p.grad is None or p.grad.abs().sum() == 0, n
    for n, p in model.hc_recon.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n


@pytest.mark.parametrize("local", [False, True])
def test_train_batch_runs(local: bool) -> None:
    """A full train_batch logs finite recon, latent and per-modality metrics."""
    train_module = _train_module(local)
    torch.manual_seed(3)
    train_module.train_batch((PS, _batch(), None))
    metrics = train_module.trainer.metrics
    assert any("hc_recon_loss" in k for k in metrics), metrics.keys()
    assert any("latent_loss" in k for k in metrics), metrics.keys()
    assert any("recon/sentinel1_l1_held" in k for k in metrics), metrics.keys()
    for k, v in metrics.items():
        assert torch.isfinite(torch.as_tensor(v)).all(), k


@pytest.mark.parametrize("local", [False, True])
def test_config_round_trip_and_ft_load(local: bool) -> None:
    """Config dict round trip; the encoder alone loads strictly (FT path)."""
    cfg = _model_config(local)
    restored = Config.from_dict(cfg.as_config_dict())
    assert isinstance(restored.hc_recon_config, HcReconConfig)
    assert restored.encoder_config.hcls_config.stage_a_local == local
    a, b = cfg.build(), restored.build()
    b.load_state_dict(a.state_dict(), strict=True)
    # FT: the encoder alone (no reconstructor) loads the encoder weights strictly
    enc_cfg = Config.from_dict(cfg.as_config_dict()).encoder_config
    enc = enc_cfg.build()
    enc.load_state_dict(a.encoder.state_dict(), strict=True)
    assert not any(k.startswith("hc_recon") for k in a.encoder.state_dict())


def test_local_cls_sees_only_its_patch() -> None:
    """HCRL: changing visible S2 pixels of one patch changes that patch's CLS only.

    Under global stage A (HCR) other patches change too.
    """
    for local in (True, False):
        model = _train_module(local).model
        batch = _batch(all_visible=True)
        x = batch.sentinel2_l2a.clone()
        x[0, :PS, :PS] += 5.0  # sample 0, cell (0, 0)
        a = model.encoder(batch, patch_size=PS, input_res=10, return_hc_cls=True)
        b = model.encoder(
            batch._replace(sentinel2_l2a=x),
            patch_size=PS,
            input_res=10,
            return_hc_cls=True,
        )
        diff = (a["hc_cls_tokens"] - b["hc_cls_tokens"]).abs().amax(-1) > 1e-6
        assert diff[0, 0, 0]
        others = diff.clone()
        others[0, 0, 0] = False
        if local:
            assert not others.any()
        else:
            assert others.any()


def test_local_tokens_see_only_their_modality() -> None:
    """HCRL stage-A block 0: perturbing S1 never changes S2 / Landsat token rows.

    Only S1 token rows and CLS rows change: tokens attend within their own patch and
    modality, plus the CLS tokens.
    """
    model = _train_module(True).model
    enc = model.encoder
    batch = _batch(all_visible=True)
    store: dict = {}

    def pre(mod, args, kwargs):
        store.setdefault("in", []).append(kwargs["x"].detach().clone())

    def post(mod, args, kwargs, out):
        store.setdefault("out", []).append(out.detach().clone())

    h1 = enc.hc_blocks[0].register_forward_pre_hook(pre, with_kwargs=True)
    h2 = enc.hc_blocks[0].register_forward_hook(post, with_kwargs=True)
    enc(batch, patch_size=PS, input_res=10)
    enc(batch._replace(sentinel1=batch.sentinel1 + 3.0), patch_size=PS, input_res=10)
    h1.remove()
    h2.remove()
    in_changed = (store["in"][0] - store["in"][1]).abs().amax(-1) > 1e-6
    out_changed = (store["out"][0] - store["out"][1]).abs().amax(-1) > 1e-6
    seq = in_changed.shape[1]
    is_cls = torch.zeros(seq, dtype=torch.bool)
    is_cls[-2:] = True
    assert in_changed.any()
    assert not (in_changed & is_cls[None]).any()
    assert (out_changed & is_cls[None]).any()
    assert not (out_changed & ~in_changed & ~is_cls[None]).any()


@pytest.mark.parametrize("local", [False, True])
def test_fast_pass_matches_masked_pass(local: bool) -> None:
    """With everything visible and nothing missing, fast_pass gives the same tokens."""
    model = _train_module(local).model
    model.eval()
    # the global (HC) fast pass attends every token incl. missing ones, as before; FT
    # inputs have none
    batch = _batch(all_visible=True, no_missing=True)._replace(
        worldcover=None, worldcover_mask=None
    )
    a = model.encoder(batch, patch_size=PS, input_res=10)
    b = model.encoder(batch, patch_size=PS, input_res=10, fast_pass=True)
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])
